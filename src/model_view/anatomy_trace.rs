use std::{
    cell::RefCell,
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use glam::Vec3;
use serde::Serialize;

use super::{anatomy_project::MarkedSurfacePoint, egui, Model};

pub(super) const WINDOW_TITLE: &str = "KTF — Диагностика залома · 52c815f";
const MAX_POSES: usize = 96;
const MAX_TIME: Duration = Duration::from_secs(45);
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
}

struct WriterStatus {
    path: PathBuf,
    result: mpsc::Receiver<Result<(), String>>,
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
    max_poses: usize,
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
}

#[derive(Serialize)]
struct JointInput {
    id: usize,
    rotation_deg: [f32; 3],
    translation_mm: [f32; 3],
}

#[derive(Serialize)]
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

#[derive(Serialize)]
struct End {
    reason: &'static str,
    attempted: usize,
    written: usize,
    dropped: usize,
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
        format_version: 1, base_commit: "52c815f", build_commit: option_env!("KTF_EDITOR_BUILD_COMMIT"),
        unix_start_ms: SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis(),
        mesh_coordinate_system: "right-handed glTF XYZ, Y up, centered on bind bounds; local positions scaled by meters_per_model_unit",
        meters_per_model_unit: scale, patch_radius_m: PATCH_RADIUS_M,
        omitted_faces_at_limit: omitted, anchors, vertex_ids, bind_vertices, faces: region,
        joints, stage_order: STAGE_NAMES, max_poses: MAX_POSES, max_seconds: MAX_TIME.as_secs(),
    })
}

fn line(file: &mut BufWriter<std::fs::File>, record: Record<'_>) -> std::io::Result<()> {
    serde_json::to_writer(&mut *file, &record)?;
    file.write_all(b"\n")?;
    file.flush()
}

fn write_trace(
    path: &Path,
    header: &Header,
    rx: mpsc::Receiver<Pose>,
    end: Arc<Mutex<End>>,
) -> std::io::Result<()> {
    let mut file = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    line(&mut file, Record::Header(header))?;
    let mut written = 0;
    for pose in rx {
        line(&mut file, Record::Pose(&pose))?;
        written += 1;
    }
    let mut end = end.lock().expect("trace footer");
    end.written = written;
    line(&mut file, Record::End(&end))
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
        let path = folder.join(format!("trace-{}.jsonl", header.unix_start_ms));
        let path_on_worker = path.clone();
        let (tx, rx) = mpsc::sync_channel(QUEUE_SIZE);
        let (result, worker) = mpsc::channel();
        let end = Arc::new(Mutex::new(End {
            reason: "window_closed",
            attempted: 0,
            written: 0,
            dropped: 0,
        }));
        let footer = end.clone();
        std::thread::Builder::new()
            .name("kaf-local-trace".into())
            .spawn(move || {
                let status = write_trace(&path_on_worker, &header, rx, footer)
                    .map_err(|why| why.to_string());
                let _ = result.send(status);
            })
            .map_err(|why| format!("Не удалось открыть журнал: {why}"))?;
        self.notice.clear();
        self.writer = Some(WriterStatus {
            path,
            result: worker,
        });
        self.session = Some(Session {
            tx,
            end,
            ids,
            start: Instant::now(),
            pose: None,
            attempted: 0,
            dropped: 0,
        });
        Ok(())
    }

    fn stop(&mut self, reason: &'static str) {
        if let Some(session) = self.session.take() {
            let mut end = session.end.lock().expect("trace footer");
            end.reason = reason;
            end.attempted = session.attempted;
            end.dropped = session.dropped;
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
        if let Some(writer) = &self.writer {
            let result = match writer.result.try_recv() {
                Ok(value) => value,
                Err(mpsc::TryRecvError::Disconnected) => Err("поток записи завершился".into()),
                Err(mpsc::TryRecvError::Empty) => return,
            };
            self.notice = match result {
                Ok(()) => format!(
                    "Сохранено {}",
                    writer
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                ),
                Err(error) => format!("Ошибка записи: {error}"),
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
                egui::RichText::new(format!("● ЗАПИСЬ {}/{}", s.attempted, MAX_POSES))
                    .strong()
                    .color(egui::Color32::from_rgb(255, 101, 105)),
            );
            if ui.button("Стоп · F9").clicked() || hotkey {
                state.stop("user");
            }
        } else if state.writer.is_some() {
            ui.weak("Сохранение записи…");
        } else {
            let clicked = ui
                .add_enabled(model.is_some(), egui::Button::new("Запись залома · F9"))
                .on_hover_text(
                    "Локальная трасса вычисления возле точек 31 и 41. До 45 секунд или 96 поз.",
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
        s.attempted += 1;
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
        if s.tx.try_send(frame).is_err() {
            s.dropped += 1;
        }
        if s.attempted >= MAX_POSES {
            state.stop("pose_limit");
        }
    });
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
        let lower = recorded.arms[1].unwrap();
        let angles = [0.0, 0.30, 0.55, 0.72, 0.75];
        let request = |m: &mut Model, f| {
            m.offsets[upper] = f * Vec3::new(25.376892, -37.40985, -82.35675);
            m.offsets[lower] = f * Vec3::new(103.254814, 0.0, -54.445595);
        };
        let expected: Vec<_> = angles
            .iter()
            .map(|&f| {
                request(&mut reference, f);
                reference.resolve_pose()
            })
            .collect();

        STATE.with_borrow_mut(|state| {
            state
                .start(&recorded, &project.anatomy.surface_points, &folder)
                .unwrap()
        });
        for (&f, want) in angles.iter().zip(&expected) {
            request(&mut recorded, f);
            let have = recorded.resolve_pose();
            assert!(want
                .iter()
                .zip(&have)
                .all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)));
            assert_eq!(want.len(), have.len());
        }
        stop("user");
        let done = STATE.with_borrow_mut(|state| state.writer.take().unwrap());
        done.result
            .recv_timeout(Duration::from_secs(8))
            .unwrap()
            .unwrap();
        let content = std::fs::read_to_string(done.path).unwrap();
        let parsed: Vec<serde_json::Value> = content
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        assert_eq!(parsed.len(), angles.len() + 2);
        let header = &parsed[0]["data"];
        assert_eq!(header["anchors"][0]["id"], 31);
        assert_eq!(header["anchors"][1]["id"], 41);
        assert!(header["faces"].as_array().unwrap().len() > 5);
        let ids = header["vertex_ids"].as_array().unwrap();
        for (i, row) in parsed[1..=angles.len()].iter().enumerate() {
            let pose = &row["data"];
            assert_eq!(pose["step"], i + 1);
            let stages = pose["stages"].as_array().unwrap();
            assert_eq!(
                stages.len() + pose["missing_stages"].as_array().unwrap().len(),
                STAGE_NAMES.len()
            );
            assert!(stages.iter().any(|entry| entry["name"] == "skinning"));
            assert!(stages.iter().any(|entry| entry["name"] == "bone_contact"));
            assert!(stages.iter().any(|entry| entry["name"] == "pressure"));
            assert!(pose["contact"].is_object());
            let final_stage = stages
                .iter()
                .find(|entry| entry["name"] == "final")
                .unwrap();
            for (id, value) in ids.iter().zip(final_stage["vertices"].as_array().unwrap()) {
                let pos: [f32; 3] = serde_json::from_value(value.clone()).unwrap();
                assert_eq!(pos, expected[i][id.as_u64().unwrap() as usize].to_array());
            }
        }
        assert_eq!(parsed.last().unwrap()["data"]["dropped"], 0);
        eprintln!(
            "{} poses, {} vertices, {} faces; whole meshes bit-identical",
            angles.len(),
            ids.len(),
            header["faces"].as_array().unwrap().len()
        );
    }
}
