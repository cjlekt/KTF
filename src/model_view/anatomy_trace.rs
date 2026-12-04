use std::{
    cell::RefCell,
    collections::HashSet,
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use glam::{Quat, Vec3};
use serde::Serialize;

use super::{anatomy_project::MarkedSurfacePoint, egui, Model};

pub(super) const WINDOW_TITLE: &str = "KTF — Непрерывная запись CCD · 52c815f";
const MAX_TIME: Duration = Duration::from_secs(15 * 60);
const WARN_BYTES: u64 = 384 * 1024 * 1024;
const STOP_BYTES: u64 = 512 * 1024 * 1024;
const HARD_BYTES: u64 = 576 * 1024 * 1024;
const FOOTER_RESERVE: u64 = 4096;
const MAX_VERTICES: usize = 1600;
const PATCH_RADIUS_M: f32 = 0.095;
const QUEUE_SIZE: usize = 4;
const STAGE_NAMES: &[&str] = &[
    "skinning",
    "bone_contact",
    "gravity",
    "pressure",
    "after_adaptive_and_drivers",
    "ccd",
    "final",
];

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

#[derive(Default)]
struct State {
    session: Option<Session>,
    writer: Option<WriterStatus>,
    notice: String,
}

struct Session {
    tx: mpsc::SyncSender<Pose>,
    end: Arc<Mutex<End>>,
    start: Instant,
    ids: Vec<usize>,
    pose: Option<Pose>,
    attempted: usize,
    dropped: usize,
    progress: Arc<IoProgress>,
    previous: Option<PoseReference>,
    last_delta: Delta,
    mm_per_model_unit: f32,
}

#[derive(Default)]
struct IoProgress {
    bytes: AtomicU64,
    queued: AtomicUsize,
    attempted: AtomicUsize,
    written: AtomicUsize,
    disk_limit: AtomicBool,
}

#[derive(Clone, Copy, Default, Serialize)]
struct Delta {
    dt_us: u128,
    requested_deg: f32,
    requested_translation_mm: f32,
    evaluated_deg: f32,
    evaluated_translation_mm: f32,
    target_mesh_mm: Option<f32>,
    final_mesh_mm: Option<f32>,
}

struct PoseReference {
    t_us: u128,
    input: Vec<JointInput>,
    evaluated: Vec<JointOutput>,
    before_ccd: Option<Vec<[f32; 3]>>,
    final_mesh: Option<Vec<[f32; 3]>>,
}

struct WriterStatus {
    path: PathBuf,
    result: mpsc::Receiver<Result<End, String>>,
    progress: Arc<IoProgress>,
}

#[derive(Serialize)]
struct Anchor {
    id: u32,
    display_triangle: usize,
    face: usize,
    corners: [usize; 2],
    barycentric: [f32; 3],
    bind_position: [f32; 3],
}

#[derive(Serialize)]
struct Face {
    id: usize,
    vertices: Vec<usize>,
}

#[derive(Serialize)]
struct Header {
    format_version: u32,
    base_commit: &'static str,
    build_commit: Option<&'static str>,
    unix_start_ms: u128,
    mesh_coordinate_system: &'static str,
    meters_per_model_unit: f32,
    patch_radius_m: f32,
    omitted_faces_at_limit: usize,
    anchors: Vec<Anchor>,
    vertex_ids: Vec<usize>,
    bind_vertices: Vec<[f32; 3]>,
    faces: Vec<Face>,
    joints: Vec<(usize, String)>,
    stage_order: &'static [&'static str],
    source_patch_faces: usize,
    added_ring_faces: Vec<usize>,
    soft_limit_bytes: u64,
    hard_limit_bytes: u64,
    max_seconds: u64,
}

#[derive(Serialize)]
struct Pose {
    step: usize,
    t_us: u128,
    finished_us: u128,
    input_joints: Vec<JointInput>,
    evaluated_joints: Vec<JointOutput>,
    stages: Vec<Stage>,
    missing_stages: Vec<&'static str>,
    contact: Option<Contact>,
    skipped: Option<&'static str>,
    delta: Option<Delta>,
    sweep: Option<SweepData>,
}

#[derive(Clone, Serialize)]
struct JointInput {
    id: usize,
    rotation_deg: [f32; 3],
    translation_mm: [f32; 3],
}

#[derive(Clone, Serialize)]
struct JointOutput {
    id: usize,
    translation_parent_m: [f32; 3],
    orientation_parent_xyzw: [f32; 4],
}

#[derive(Serialize)]
struct Stage {
    name: &'static str,
    t_us: u128,
    vertices: Vec<[f32; 3]>,
}

#[derive(Serialize)]
pub(super) struct Contact {
    pub enabled_for_pose: bool,
    pub previous_surface_valid: bool,
    pub final_surface_valid: bool,
    pub ccd_attempted: bool,
    pub ccd_contact_count: usize,
    pub recovery_iterations: usize,
    pub final_crossings: usize,
    pub signed_depth_model: f32,
    pub surface_gap_model: Option<f32>,
    pub pressure: f32,
    pub repulsion: f32,
    pub adaptive: bool,
    pub local_search_faces: Option<usize>,
    pub forearm_stop: Option<Forearm>,
}

#[derive(Serialize)]
pub(super) struct Forearm {
    pub before_model: f32,
    pub after_model: f32,
    pub corrected: bool,
}

#[derive(Clone, Serialize)]
struct End {
    reason: &'static str,
    attempted: usize,
    written: usize,
    dropped: usize,
    first_unwritten_step: Option<usize>,
}

#[derive(Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
enum Record<'a> {
    Header(&'a Header),
    Pose(&'a Pose),
    End(&'a End),
}

fn patch(model: &Model, marks: &[MarkedSurfacePoint]) -> Result<Header, String> {
    let scale = model.rig.world_units_per_ktf_unit;
    if !scale.is_finite() || scale <= 0.0 {
        return Err("Не удалось определить масштаб модели.".into());
    }
    let rest = &model.surface.rest;
    let faces: Vec<_> = model.surface.faces().collect();
    let mut anchors = Vec::new();
    for id in [31, 41] {
        let mark = marks
            .iter()
            .find(|mark| mark.id == id)
            .ok_or_else(|| format!("В проекте отсутствует точка № {id}."))?;
        let mut offset = 0;
        for (face_id, face) in faces.iter().enumerate() {
            let end = offset + face.len();
            if mark.attachment.triangle < end {
                let edge = mark.attachment.triangle - offset;
                let corners = [face[edge], face[(edge + 1) % face.len()]];
                let center = face.iter().map(|&i| rest[i]).sum::<Vec3>() / face.len() as f32;
                let bind_position =
                    mark.attachment
                        .position([rest[corners[0]], rest[corners[1]], center]);
                anchors.push(Anchor {
                    id,
                    display_triangle: mark.attachment.triangle,
                    face: face_id,
                    corners,
                    barycentric: mark.attachment.barycentric,
                    bind_position: bind_position.to_array(),
                });
                break;
            }
            offset = end;
        }
    }
    if anchors.len() != 2 {
        return Err("Привязки точек 31 и 41 не совпадают с сеткой.".into());
    }
    let reach = (PATCH_RADIUS_M / scale).powi(2);
    let origins: Vec<_> = anchors
        .iter()
        .map(|p| Vec3::from_array(p.bind_position))
        .collect();
    let mut candidates: Vec<_> = faces
        .iter()
        .enumerate()
        .filter_map(|(id, face)| {
            let mut distance = f32::INFINITY;
            for origin in &origins {
                for &i in *face {
                    distance = distance.min(rest[i].distance_squared(*origin));
                }
            }
            if anchors.iter().any(|a| a.face == id) {
                distance = 0.0;
            }
            (distance <= reach).then_some((id, distance))
        })
        .collect();
    candidates.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let mut used = vec![false; rest.len()];
    let mut n = 0;
    let mut region = Vec::new();
    let mut omitted = 0;
    for (id, _) in candidates {
        let face = faces[id];
        let count = face.iter().filter(|&&i| !used[i]).count();
        if n + count > MAX_VERTICES {
            omitted += 1;
            continue;
        }
        for &i in face {
            used[i] = true;
        }
        n += count;
        region.push(Face {
            id,
            vertices: face.to_vec(),
        });
    }
    // KTF-DESIGN: keep the original selection, then add all adjacent faces
    // sharing an edge with it. Record the added ring explicitly.
    let source_patch_faces = region.len();
    let mut selected: HashSet<_> = region.iter().map(|face| face.id).collect();
    let edges: HashSet<_> = region
        .iter()
        .flat_map(|face| face_edges(&face.vertices))
        .collect();
    let mut added_ring_faces = Vec::new();
    for (id, face) in faces.iter().enumerate() {
        if selected.contains(&id) || !face_edges(face).any(|e| edges.contains(&e)) {
            continue;
        }
        let count = face.iter().filter(|&&i| !used[i]).count();
        if n + count > MAX_VERTICES {
            return Err("Полный соседний ряд не помещается в область диагностики.".into());
        }
        n += count;
        for &i in *face {
            used[i] = true;
        }
        selected.insert(id);
        added_ring_faces.push(id);
        region.push(Face {
            id,
            vertices: face.to_vec(),
        });
    }
    region.sort_unstable_by_key(|face| face.id);
    let vertex_ids: Vec<_> = used
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.then_some(i))
        .collect();
    let bind_vertices = vertex_ids.iter().map(|&i| rest[i].to_array()).collect();
    let joints = model
        .rig
        .joint_ids
        .iter()
        .map(|&id| (id, model.rig.joint_label(id)))
        .collect();
    Ok(Header {
        format_version: 2, base_commit: "52c815f", build_commit: option_env!("KTF_EDITOR_BUILD_COMMIT"),
        unix_start_ms: SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis(),
        mesh_coordinate_system: "right-handed glTF XYZ, Y up, centered on bind bounds; local positions scaled by meters_per_model_unit",
        meters_per_model_unit: scale, patch_radius_m: PATCH_RADIUS_M,
        omitted_faces_at_limit: omitted, anchors, vertex_ids, bind_vertices, faces: region,
        joints, stage_order: STAGE_NAMES, source_patch_faces, added_ring_faces,
        soft_limit_bytes: STOP_BYTES, hard_limit_bytes: HARD_BYTES, max_seconds: MAX_TIME.as_secs(),
    })
}

fn face_edges(face: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    face.iter()
        .copied()
        .zip(face.iter().copied().cycle().skip(1))
        .map(|(a, b)| (a.min(b), a.max(b)))
}

fn as_line(buf: &mut Vec<u8>, record: Record<'_>) -> std::io::Result<()> {
    buf.clear();
    serde_json::to_writer(&mut *buf, &record)?;
    buf.push(b'\n');
    Ok(())
}

fn write_trace(
    path: &Path,
    header: &Header,
    rx: mpsc::Receiver<Pose>,
    end: Arc<Mutex<End>>,
    progress: Arc<IoProgress>,
) -> std::io::Result<End> {
    let mut file = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    let mut buf = Vec::new();
    as_line(&mut buf, Record::Header(header))?;
    file.write_all(&buf)?;
    file.flush()?;
    let mut bytes = buf.len() as u64;
    let mut written = 0;
    let mut hard_limit = None;
    for pose in rx {
        if hard_limit.is_none() {
            as_line(&mut buf, Record::Pose(&pose))?;
            if bytes + buf.len() as u64 + FOOTER_RESERVE <= HARD_BYTES {
                file.write_all(&buf)?;
                file.flush()?;
                bytes += buf.len() as u64;
                written += 1;
                progress.written.store(written, Ordering::Release);
            } else {
                hard_limit = Some(pose.step);
            }
        }
        progress.bytes.store(bytes, Ordering::Relaxed);
        if bytes >= STOP_BYTES || hard_limit.is_some() {
            progress.disk_limit.store(true, Ordering::Release);
        }
        progress.queued.fetch_sub(1, Ordering::Release);
    }
    let mut complete = end.lock().expect("trace footer").clone();
    complete.written = written;
    if let Some(step) = hard_limit {
        complete.reason = "disk_limit";
        complete.first_unwritten_step = Some(step);
        complete.dropped += complete
            .attempted
            .saturating_sub(written + complete.dropped);
    }
    as_line(&mut buf, Record::End(&complete))?;
    file.write_all(&buf)?;
    file.flush()?;
    Ok(complete)
}

fn delta(f: &Pose, prev: &PoseReference, scale: f32) -> Delta {
    let mut d = Delta {
        dt_us: f.t_us.saturating_sub(prev.t_us),
        ..Delta::default()
    };
    for (a, b) in f.input_joints.iter().zip(&prev.input) {
        d.requested_deg = d.requested_deg.max(
            (Vec3::from_array(a.rotation_deg) - Vec3::from_array(b.rotation_deg))
                .abs()
                .max_element(),
        );
        d.requested_translation_mm = d
            .requested_translation_mm
            .max(Vec3::from_array(a.translation_mm).distance(Vec3::from_array(b.translation_mm)));
    }
    for (a, b) in f.evaluated_joints.iter().zip(&prev.evaluated) {
        let q = Quat::from_array(a.orientation_parent_xyzw);
        let p = Quat::from_array(b.orientation_parent_xyzw);
        let relative = q * p.conjugate();
        let imag = Vec3::new(relative.x, relative.y, relative.z).length();
        d.evaluated_deg = d
            .evaluated_deg
            .max((2. * imag.atan2(relative.w.abs())).to_degrees());
        d.evaluated_translation_mm = d.evaluated_translation_mm.max(
            1000.
                * Vec3::from_array(a.translation_parent_m)
                    .distance(Vec3::from_array(b.translation_parent_m)),
        );
    }
    let measure = |stage, before: &Option<Vec<[f32; 3]>>| {
        let after = f.stages.iter().find(|row| row.name == stage)?;
        let before = before.as_ref()?;
        Some(
            after
                .vertices
                .iter()
                .zip(before)
                .map(|(a, b)| Vec3::from_array(*a).distance(Vec3::from_array(*b)) * scale)
                .fold(0., f32::max),
        )
    };
    d.target_mesh_mm = measure("after_adaptive_and_drivers", &prev.before_ccd);
    d.final_mesh_mm = measure("final", &prev.final_mesh);
    d
}

impl State {
    fn start(
        &mut self,
        model: &Model,
        marks: &[MarkedSurfacePoint],
        folder: &Path,
    ) -> Result<(), String> {
        if crate::ipc_contact::enabled() {
            return Err("Запись этой сборки доступна в обычном режиме контакта, без IPC.".into());
        }
        let header = patch(model, marks)?;
        let ids = header.vertex_ids.clone();
        let mm_per_model_unit = header.meters_per_model_unit * 1000.;
        let progress = Arc::new(IoProgress::default());
        let background = progress.clone();
        let path = folder.join(format!("trace-{}.jsonl", header.unix_start_ms));
        let path_on_worker = path.clone();
        let (tx, rx) = mpsc::sync_channel(QUEUE_SIZE);
        let (result, worker) = mpsc::channel();
        let end = Arc::new(Mutex::new(End {
            reason: "window_closed",
            attempted: 0,
            written: 0,
            dropped: 0,
            first_unwritten_step: None,
        }));
        let footer = end.clone();
        std::thread::Builder::new()
            .name("kaf-local-trace".into())
            .spawn(move || {
                let status = write_trace(&path_on_worker, &header, rx, footer, background)
                    .map_err(|why| why.to_string());
                let _ = result.send(status);
            })
            .map_err(|why| format!("Не удалось открыть журнал: {why}"))?;
        self.notice.clear();
        self.writer = Some(WriterStatus {
            path,
            result: worker,
            progress: progress.clone(),
        });
        self.session = Some(Session {
            tx,
            end,
            ids,
            start: Instant::now(),
            pose: None,
            attempted: 0,
            dropped: 0,
            progress,
            previous: None,
            last_delta: Delta::default(),
            mm_per_model_unit,
        });
        Ok(())
    }

    fn stop(&mut self, reason: &'static str) {
        if let Some(session) = self.session.take() {
            let mut end = session.end.lock().expect("trace footer");
            end.reason = reason;
            end.attempted = session.attempted;
            end.dropped = session.dropped;
            if session.dropped > 0 {
                end.first_unwritten_step = Some(session.attempted);
            }
            self.notice = match reason {
                "disk_limit" => "Стоп по лимиту файла. Записанные кадры сохраняются.".into(),
                "time_limit" => "Стоп по лимиту 15 минут. Записанные кадры сохраняются.".into(),
                "writer_backlog" => "Диск отстаёт. Запись остановлена перед новым кадром.".into(),
                _ => String::new(),
            };
        }
    }

    fn update(&mut self) {
        if self
            .session
            .as_ref()
            .is_some_and(|s| s.start.elapsed() >= MAX_TIME)
        {
            self.stop("time_limit");
        }
        if self
            .session
            .as_ref()
            .is_some_and(|s| s.progress.disk_limit.load(Ordering::Acquire))
        {
            self.stop("disk_limit");
        }
        if let Some(writer) = &self.writer {
            let result = match writer.result.try_recv() {
                Ok(value) => value,
                Err(mpsc::TryRecvError::Disconnected) => Err("поток записи завершился".into()),
                Err(mpsc::TryRecvError::Empty) => return,
            };
            self.notice = match result {
                Ok(end) => format!(
                    "{} · {} кадров · {} пропусков · {}",
                    match end.reason {
                        "time_limit" => "Стоп по времени",
                        "disk_limit" => "Стоп по размеру",
                        "writer_backlog" => "Стоп по очереди",
                        _ => "Сохранено",
                    },
                    end.written,
                    end.dropped,
                    writer
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy(),
                ),
                Err(error) => {
                    let written = writer.progress.written.load(Ordering::Acquire);
                    let attempted = writer.progress.attempted.load(Ordering::Relaxed);
                    format!(
                        "Ошибка записи: {error} · сохранено {written}, пропущено {}",
                        attempted.saturating_sub(written)
                    )
                }
            };
            self.writer = None;
            self.stop("writer_closed");
        }
    }
}

pub(super) fn controls(ui: &mut egui::Ui, model: Option<&Model>, marks: &[MarkedSurfacePoint]) {
    let hotkey = ui.input(|input| {
        input.focused
            && input.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::F9,
                        pressed: true,
                        repeat: false,
                        ..
                    }
                )
            })
    });
    STATE.with_borrow_mut(|state| {
        state.update();
        if let Some(s) = &state.session {
            ui.label(
                egui::RichText::new(format!("● ЗАПИСЬ {} · {:.1}° / {:.1} мм · пропуски {}", s.attempted,
                    s.last_delta.requested_deg, s.last_delta.final_mesh_mm.unwrap_or(0.), s.dropped))
                    .strong()
                    .color(egui::Color32::from_rgb(255, 101, 105)),
            );
            let bytes = s.progress.bytes.load(Ordering::Relaxed);
            let elapsed = s.start.elapsed();
            if bytes >= WARN_BYTES || elapsed >= MAX_TIME - Duration::from_secs(60) {
                ui.colored_label(egui::Color32::GOLD, format!("Скоро лимит: {} МБ · {} с",
                    bytes / (1024*1024), MAX_TIME.saturating_sub(elapsed).as_secs()));
            }
            if ui.button("Стоп · F9").clicked() || hotkey {
                state.stop("user");
            }
        } else if state.writer.is_some() {
            ui.weak(if state.notice.is_empty() { "Сохранение записи…" } else { &state.notice });
        } else {
            let clicked = ui
                .add_enabled(model.is_some(), egui::Button::new("Запись CCD · F9"))
                .on_hover_text(
                    "Каждая рассчитанная поза, до 15 минут или 512 МБ. Остановка и предупреждение видны в окне.",
                )
                .clicked();
            if let Some(model) = model.filter(|_| clicked || hotkey) {
                let outcome = std::env::var_os("KAF_TRACE_FOLDER")
                    .ok_or("Папка записи не задана.".into())
                    .and_then(|path| state.start(model, marks, Path::new(&path)));
                if let Err(why) = outcome {
                    state.notice = why;
                }
            }
            if !state.notice.is_empty() {
                ui.weak(&state.notice);
            }
        }
        if state.session.is_some() || state.writer.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
    });
}

pub(super) fn stop(reason: &'static str) {
    STATE.with_borrow_mut(|state| state.stop(reason));
}

pub(super) fn begin(model: &Model) {
    STATE.with_borrow_mut(|state| {
        let Some(s) = &mut state.session else {
            return;
        };
        if s.start.elapsed() >= MAX_TIME {
            state.stop("time_limit");
            return;
        }
        if s.progress.disk_limit.load(Ordering::Acquire) {
            state.stop("disk_limit");
            return;
        }
        // KTF-INVARIANT: reserve a queue slot before observing the real pose.
        // On overload finish the stream explicitly instead of dropping samples.
        if s.progress.queued.load(Ordering::Acquire) >= QUEUE_SIZE {
            state.stop("writer_backlog");
            return;
        }
        s.attempted += 1;
        s.progress.attempted.store(s.attempted, Ordering::Relaxed);
        s.pose = Some(Pose {
            step: s.attempted,
            t_us: s.start.elapsed().as_micros(),
            finished_us: 0,
            input_joints: model
                .rig
                .joint_ids
                .iter()
                .map(|&id| JointInput {
                    id,
                    rotation_deg: model.offsets[id].to_array(),
                    translation_mm: model
                        .rig
                        .manual_translation_mm
                        .get(id)
                        .copied()
                        .unwrap_or_default()
                        .to_array(),
                })
                .collect(),
            evaluated_joints: Vec::new(),
            stages: Vec::new(),
            missing_stages: Vec::new(),
            contact: None,
            skipped: None,
            delta: None,
            sweep: None,
        });
    });
}

pub(super) fn stage(name: &'static str, points: &[Vec3]) {
    STATE.with_borrow_mut(|state| {
        let Some(s) = &mut state.session else {
            return;
        };
        let Some(frame) = &mut s.pose else {
            return;
        };
        let Some(vertices): Option<Vec<_>> = s
            .ids
            .iter()
            .map(|&id| points.get(id).map(|p| p.to_array()))
            .collect()
        else {
            frame.skipped = Some("mesh_topology_changed");
            return;
        };
        frame.stages.push(Stage {
            name,
            t_us: s.start.elapsed().as_micros(),
            vertices,
        });
    });
}

pub(super) fn finish(model: &Model, points: &[Vec3], contact: impl FnOnce() -> Option<Contact>) {
    stage("final", points);
    STATE.with_borrow_mut(|state| {
        let Some(s) = &mut state.session else {
            return;
        };
        let Some(mut frame) = s.pose.take() else {
            return;
        };
        frame.finished_us = s.start.elapsed().as_micros();
        frame.missing_stages = STAGE_NAMES
            .iter()
            .copied()
            .filter(|&name| !frame.stages.iter().any(|stage| stage.name == name))
            .collect();
        frame.contact = contact();
        if frame.contact.is_none() {
            frame.skipped = Some("contact_disabled");
        }
        frame.evaluated_joints = model
            .rig
            .joint_ids
            .iter()
            .map(|&id| {
                let (translation_parent_m, orientation_parent_xyzw) = model.rig.anatomy_local(id);
                JointOutput {
                    id,
                    translation_parent_m,
                    orientation_parent_xyzw,
                }
            })
            .collect();
        frame.delta = s
            .previous
            .as_ref()
            .map(|prev| delta(&frame, prev, s.mm_per_model_unit));
        s.last_delta = frame.delta.unwrap_or_default();
        let vertices = |stage| {
            frame
                .stages
                .iter()
                .find(|row| row.name == stage)
                .map(|row| row.vertices.clone())
        };
        s.previous = Some(PoseReference {
            t_us: frame.t_us,
            input: frame.input_joints.clone(),
            evaluated: frame.evaluated_joints.clone(),
            before_ccd: vertices("after_adaptive_and_drivers"),
            final_mesh: vertices("final"),
        });
        s.progress.queued.fetch_add(1, Ordering::Relaxed);
        if s.tx.try_send(frame).is_err() {
            s.progress.queued.fetch_sub(1, Ordering::Relaxed);
            s.dropped += 1;
            state.stop("writer_closed");
        }
    });
}

#[derive(Serialize)]
struct SweepData {
    previous_vertices: Vec<[f32; 3]>,
    requested_vertices: Vec<[f32; 3]>,
    // Index in this array is the exact projection order in every iteration.
    ordered_pairs: Vec<SweepPair>,
    iterations: Vec<SweepIteration>,
}

#[derive(Serialize)]
struct SweepPair {
    node_ids: [usize; 4],
    toi_fraction: f32,
    weights: [f32; 4],
    normal: [f32; 3],
    touches_patch: bool,
}

#[derive(Serialize)]
struct SweepIteration {
    iteration: usize,
    after_edge_lengths_t_us: u128,
    after_edge_lengths: Vec<[f32; 3]>,
    local_projections: Vec<PairChange>,
    after_pairs_t_us: u128,
    after_pairs: Vec<[f32; 3]>,
}

#[derive(Serialize)]
struct PairChange {
    order: usize,
    t_us: u128,
    delta_model: [[f32; 3]; 4],
    lambda_after: f32,
}

/// KTF-DESIGN: this object owns observations for one real sweep only.
/// It reads the live input and results. The solver neither consumes diagnostic
/// values nor calls the solver again. Time is on the pose's monotonic clock.
pub(crate) struct SweepObserver {
    ids: Vec<usize>,
    start: Instant,
    data: SweepData,
}

impl SweepObserver {
    pub(crate) fn begin(previous: &[Vec3], requested: &[Vec3]) -> Option<Self> {
        STATE.with_borrow(|state| {
            let session = state.session.as_ref()?;
            session.pose.as_ref()?;
            let sample = |p: &[Vec3]| session.ids.iter().map(|&id| p[id].to_array()).collect();
            Some(Self {
                ids: session.ids.clone(),
                start: session.start,
                data: SweepData {
                    previous_vertices: sample(previous),
                    requested_vertices: sample(requested),
                    ordered_pairs: Vec::new(),
                    iterations: Vec::new(),
                },
            })
        })
    }

    pub(crate) fn selected(&mut self, time: f32, ids: [usize; 4], weights: [f32; 4], normal: Vec3) {
        self.data.ordered_pairs.push(SweepPair {
            node_ids: ids,
            toi_fraction: time,
            weights,
            normal: normal.to_array(),
            touches_patch: ids.iter().any(|id| self.ids.binary_search(id).is_ok()),
        });
    }

    pub(crate) fn after_lengths(&mut self, iteration: usize, points: &[Vec3]) {
        self.data.iterations.push(SweepIteration {
            iteration,
            after_edge_lengths_t_us: self.start.elapsed().as_micros(),
            after_edge_lengths: self.ids.iter().map(|&id| points[id].to_array()).collect(),
            local_projections: Vec::new(),
            after_pairs_t_us: 0,
            after_pairs: Vec::new(),
        });
    }

    pub(crate) fn before_pair(&self, order: usize, points: &[Vec3]) -> Option<[Vec3; 4]> {
        let pair = &self.data.ordered_pairs[order];
        pair.touches_patch
            .then(|| pair.node_ids.map(|id| points[id]))
    }

    pub(crate) fn after_pair(
        &mut self,
        order: usize,
        before: [Vec3; 4],
        points: &[Vec3],
        lambda_after: f32,
    ) {
        let ids = self.data.ordered_pairs[order].node_ids;
        let delta_model: [[f32; 3]; 4] =
            std::array::from_fn(|i| (points[ids[i]] - before[i]).to_array());
        if delta_model.iter().flatten().any(|&v| v != 0.) {
            self.data
                .iterations
                .last_mut()
                .expect("CCD iteration")
                .local_projections
                .push(PairChange {
                    order,
                    t_us: self.start.elapsed().as_micros(),
                    delta_model,
                    lambda_after,
                });
        }
    }

    pub(crate) fn after_iteration(&mut self, points: &[Vec3]) {
        let iteration = self.data.iterations.last_mut().expect("CCD iteration");
        iteration.after_pairs_t_us = self.start.elapsed().as_micros();
        iteration.after_pairs = self.ids.iter().map(|&id| points[id].to_array()).collect();
    }

    pub(crate) fn finish(self) {
        STATE.with_borrow_mut(|state| {
            if let Some(frame) = state
                .session
                .as_mut()
                .and_then(|session| session.pose.as_mut())
            {
                frame.sweep = Some(self.data);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_view::{
        anatomy_project::Project, arm_joints, BodyContact, BodyMesh, ChestGravity, ImportedRig,
        PosePaint,
    };

    #[test]
    #[ignore = "requires a private copy of the marked project"]
    fn trace_has_consecutive_pose_stages_without_changing_geometry() {
        let path = PathBuf::from(std::env::var_os("KAF_TRACE_CONTROL_PROJECT").unwrap());
        let folder = PathBuf::from(std::env::var_os("KAF_TRACE_FOLDER").unwrap());
        let project = Project::open(&path).unwrap();
        assert_eq!(project.anatomy.surface_points.len(), 271);
        let make_model = || {
            let (mut rig, surface) = ImportedRig::load(&project.resource.path).unwrap();
            let tag_file = Path::new(env!("CARGO_MANIFEST_DIR"))
                .ancestors()
                .map(|dir| dir.join("work/quad-levels/level0.glb"))
                .find(|asset| asset.is_file())
                .unwrap();
            let (tags, other) = ImportedRig::load(&tag_file).unwrap();
            let key = |p: Vec3| p.to_array().map(f32::to_bits);
            let vertex: std::collections::HashMap<_, _> = surface
                .rest
                .iter()
                .enumerate()
                .map(|(i, &p)| (key(p), i))
                .collect();
            for face in tags.appearance.author_faces {
                let mapped = face
                    .iter()
                    .map(|&i| vertex[&key(other.rest[i])])
                    .collect::<Vec<_>>();
                rig.appearance.author_faces.push(mapped.into_boxed_slice());
            }
            assert!(!rig.appearance.author_faces.is_empty());
            project.validate_rig(&rig, surface.rest.len()).unwrap();
            rig.bone_profiles = project.geometric_profiles.clone();
            rig.rebuild_functional_girdle(&surface).unwrap();
            let mask = vec![0.0; surface.rest.len()];
            let mut model = Model {
                paint: PosePaint::default(),
                forearm_stop: None,
                adaptive: true,
                bindings: rig.tissue_bindings(rig.breast_joints()),
                breasts: rig.breast_joints(),
                gravity: ChestGravity::new(&rig, &surface),
                leg_contact: BodyContact::new(&rig, &surface),
                arms: arm_joints(&rig),
                contact: None,
                skin: None,
                joint: None,
                offsets: vec![Vec3::ZERO; rig.node_count()],
                mesh: BodyMesh::new(&surface, &mask),
                mask,
                rig,
                surface,
            };
            model.paint.bind(&model.rig, &model.surface);
            let saved = Project::open(&path).unwrap().geometry_layers;
            for (layer, snapshot) in model.paint.layers.iter_mut().zip(saved) {
                layer.validate_edit(&snapshot).unwrap();
                layer.apply_project_edit(snapshot);
            }
            model.apply_anatomy_configuration(
                project.anatomy.current(),
                &project.anatomy.surface_points,
            );
            model
        };
        let mut reference = make_model();
        let mut recorded = make_model();

        let upper = recorded.arms[0].unwrap();
        let commands = PathBuf::from(std::env::var_os("KAF_TRACE_CONTROL_INPUT").unwrap());
        let angles: Vec<[f32; 3]> =
            serde_json::from_slice(&std::fs::read(commands).unwrap()).unwrap();
        assert!(angles.len() > 96);
        let baseline = Instant::now();
        let expected: Vec<_> = angles
            .iter()
            .map(|&angle| {
                reference.offsets[upper] = Vec3::from_array(angle);
                reference.resolve_pose()
            })
            .collect();

        let baseline_time = baseline.elapsed();
        let recording = Instant::now();
        STATE.with_borrow_mut(|state| {
            state
                .start(&recorded, &project.anatomy.surface_points, &folder)
                .unwrap()
        });
        for (&angle, want) in angles.iter().zip(&expected) {
            recorded.offsets[upper] = Vec3::from_array(angle);
            let have = recorded.resolve_pose();
            assert_eq!(want.len(), have.len());
            assert!(want
                .iter()
                .zip(&have)
                .all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)));
        }
        let recording_time = recording.elapsed();
        stop("user");
        let done = STATE.with_borrow_mut(|state| state.writer.take().unwrap());
        let stats = done
            .result
            .recv_timeout(Duration::from_secs(8))
            .unwrap()
            .unwrap();
        assert_eq!(stats.reason, "user");
        assert_eq!(stats.dropped, 0);
        let content = std::fs::read_to_string(done.path).unwrap();
        let parsed: Vec<serde_json::Value> = content
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert_eq!(parsed.len(), angles.len() + 2);
        let header = &parsed[0]["data"];
        assert_eq!(header["anchors"][0]["id"], 31);
        assert_eq!(header["anchors"][1]["id"], 41);
        assert_eq!(header["source_patch_faces"], 573);
        let ring_count = header["added_ring_faces"].as_array().unwrap().len();
        assert!(ring_count >= 50);
        let ids = header["vertex_ids"].as_array().unwrap();
        let mut sweeps = 0;
        let mut local_changes = 0;
        for (i, row) in parsed[1..=angles.len()].iter().enumerate() {
            let pose = &row["data"];
            assert_eq!(pose["step"], i + 1);
            let stages = pose["stages"].as_array().unwrap();
            assert_eq!(
                stages.len() + pose["missing_stages"].as_array().unwrap().len(),
                STAGE_NAMES.len()
            );
            assert_eq!(pose["delta"].is_null(), i == 0);
            let final_stage = stages
                .iter()
                .find(|entry| entry["name"] == "final")
                .unwrap();
            for (id, value) in ids.iter().zip(final_stage["vertices"].as_array().unwrap()) {
                let pos: [f32; 3] = serde_json::from_value(value.clone()).unwrap();
                assert_eq!(pos, expected[i][id.as_u64().unwrap() as usize].to_array());
            }
            if let Some(sweep) = pose["sweep"].as_object() {
                let pairs = sweep["ordered_pairs"].as_array().unwrap();
                let iterations = sweep["iterations"].as_array().unwrap();
                if pairs.is_empty() {
                    continue;
                }
                sweeps += 1;
                assert_eq!(iterations.len(), 6);
                for (n, iteration) in iterations.iter().enumerate() {
                    assert_eq!(iteration["iteration"], n + 1);
                    let changes = iteration["local_projections"].as_array().unwrap();
                    let mut last = None;
                    let mut positions: Vec<[f32; 3]> =
                        serde_json::from_value(iteration["after_edge_lengths"].clone()).unwrap();
                    for change in changes {
                        let order = change["order"].as_u64().unwrap() as usize;
                        assert!(order < pairs.len() && last.is_none_or(|old| order > old));
                        last = Some(order);
                        let delta: [[f32; 3]; 4] =
                            serde_json::from_value(change["delta_model"].clone()).unwrap();
                        let nodes: [u64; 4] =
                            serde_json::from_value(pairs[order]["node_ids"].clone()).unwrap();
                        for (&id, d) in nodes.iter().zip(delta) {
                            if let Ok(index) =
                                ids.binary_search_by_key(&id, |value| value.as_u64().unwrap())
                            {
                                for (p, step) in positions[index].iter_mut().zip(d) {
                                    *p += step;
                                }
                            }
                        }
                    }
                    let after: Vec<[f32; 3]> =
                        serde_json::from_value(iteration["after_pairs"].clone()).unwrap();
                    assert!(
                        positions
                            .iter()
                            .zip(after)
                            .all(|(p, q)| Vec3::from_array(*p).distance(Vec3::from_array(q))
                                < 0.00002)
                    );
                    local_changes += changes.len();
                }
                let ccd = stages.iter().find(|row| row["name"] == "ccd").unwrap();
                assert_eq!(ccd["vertices"], iterations[5]["after_pairs"]);
            }
        }
        assert!(sweeps > 0 && local_changes > 0);
        eprintln!("{} poses, {} vertices, {ring_count} added faces; {sweeps} sweeps, {local_changes} local projections; whole meshes bit-identical; CPU {:?} / {:?}",
            angles.len(), ids.len(), baseline_time, recording_time);
    }
}
