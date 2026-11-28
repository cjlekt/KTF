use eframe::egui::{self, Color32, Rect, Stroke, Vec2};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Frame {
    index: u32,
    pts: i64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
enum Visibility {
    #[default]
    Visible,
    Occluded,
    Uncertain,
    NotVisible,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
enum FoldEvent {
    #[default]
    None,
    Emergence,
    StrongerAppearance,
    Approach,
    Separate,
    Split,
    Merge,
    Recovery,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Trace {
    line: Vec<[f32; 2]>,
    width: Vec<[f32; 2]>,
    anchors: Vec<[f32; 2]>,
    #[serde(default)]
    background: Vec<[f32; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Observation {
    frame: u32,
    track: String,
    visibility: Visibility,
    #[serde(default)]
    event: FoldEvent,
    confidence: f32,
    video: Trace,
    simulation: Trace,
    notes: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Study {
    source: PathBuf,
    stream: String,
    time_base: [i64; 2],
    frames: Vec<Frame>,
    body_region: String,
    motion: String,
    conditions: String,
    findings: String,
    observations: Vec<Observation>,
    comparisons: Vec<Comparison>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Comparison {
    pub frame: u32,
    pub simulation_frame: Option<u32>,
    pub model: String,
    pub motion: String,
    pub camera_position: [f32; 3],
    pub camera_target: [f32; 3],
}

pub struct Capture {
    pub frame: u32,
    pub rect: Rect,
    pub pixels_per_point: f32,
    pub meta: Comparison,
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Line,
    Width,
    Anchors,
    Background,
}

pub struct VideoStudy {
    pub open: bool,
    pub capture: bool,
    source: String,
    first: u32,
    last: u32,
    case_path: String,
    study: Option<Study>,
    folder: PathBuf,
    pending: Option<Receiver<Result<(PathBuf, Study)>>>,
    frame: usize,
    image: Option<egui::TextureHandle>,
    simulation: Option<egui::TextureHandle>,
    loaded: Option<usize>,
    track: String,
    simulation_edit: bool,
    zoom: f32,
    center: Vec2,
    tool: Tool,
    status: String,
    speed: f64,
    playback: Option<(Instant, f64)>,
    dirty: bool,
}

impl Default for VideoStudy {
    fn default() -> Self {
        Self {
            open: false,
            capture: false,
            source: String::new(),
            first: 0,
            last: 149,
            case_path: String::new(),
            study: None,
            folder: PathBuf::new(),
            pending: None,
            frame: 0,
            image: None,
            simulation: None,
            loaded: None,
            track: "fold-1".into(),
            simulation_edit: false,
            zoom: 1.0,
            center: Vec2::splat(0.5),
            tool: Tool::Line,
            status: String::new(),
            speed: 0.25,
            playback: None,
            dirty: false,
        }
    }
}

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn decoder() -> PathBuf {
    std::env::var_os("KTF_FFMPEG").map_or_else(
        || {
            project_root()
                .join("work/beta/decoder/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe")
        },
        PathBuf::from,
    )
}

fn prepare(source: PathBuf, first: u32, last: u32) -> Result<(PathBuf, Study)> {
    if last < first || last - first >= 300 {
        return Err("Select an inclusive range of up to 300 source frames.".into());
    }
    let source = source.canonicalize().map_err(|e| e.to_string())?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let root = project_root().join("reference/video-studies");
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let folder = root.join(format!("study-{stamp}"));
    fs::create_dir(&folder).map_err(|e| e.to_string())?;
    let filter = format!(r"select=between(n\,{first}\,{last}),showinfo");
    let mut command = Command::new(decoder());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let output = command
        .args(["-nostdin", "-hide_banner", "-copyts", "-i"])
        .arg(&source)
        .args(["-map", "0:v:0", "-an", "-vf"])
        .arg(filter)
        .args([
            "-fps_mode",
            "passthrough",
            "-frames:v",
            &(last - first + 1).to_string(),
            "-start_number",
            "0",
            "-threads",
            "1",
            "video-%06d.png",
        ])
        .current_dir(&folder)
        .output()
        .map_err(|e| format!("Cannot start FFmpeg (KTF_FFMPEG): {e}"))?;
    let log = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(log.lines().rev().take(4).collect::<Vec<_>>().join("\n"));
    }
    let time_base = log
        .lines()
        .find_map(|line| {
            let (_, value) = line.split_once("config in time_base: ")?;
            let (num, den) = value.split_once(',')?.0.split_once('/')?;
            Some([num.parse().ok()?, den.parse().ok()?])
        })
        .filter(|[n, d]| *n > 0 && *d > 0)
        .ok_or("Missing source time base")?;
    let frames: Vec<_> = log
        .lines()
        .filter_map(|line| {
            if !line.contains("Parsed_showinfo") {
                return None;
            }
            let ordinal: u32 = line
                .split_once(" n:")?
                .1
                .split_whitespace()
                .next()?
                .parse()
                .ok()?;
            let pts: i64 = line
                .split_once(" pts:")?
                .1
                .split_whitespace()
                .next()?
                .parse()
                .ok()?;
            Some(Frame {
                index: first.checked_add(ordinal)?,
                pts,
            })
        })
        .collect();
    if frames.is_empty()
        || frames
            .iter()
            .enumerate()
            .any(|(i, f)| f.index != first + i as u32 || !video_path(&folder, i).is_file())
        || frames.windows(2).any(|pair| pair[1].pts < pair[0].pts)
    {
        return Err("Decoded frames could not be matched to source timestamps.".into());
    }
    let stream = log
        .lines()
        .find(|line| line.contains("Stream #0:") && line.contains("Video:"))
        .unwrap_or("")
        .trim()
        .to_owned();
    let study = Study {
        source,
        stream,
        time_base,
        frames,
        body_region: String::new(),
        motion: String::new(),
        conditions: String::new(),
        findings: String::new(),
        observations: Vec::new(),
        comparisons: Vec::new(),
    };
    save(&folder, &study)?;
    Ok((folder, study))
}

pub fn prepare_cli(source: &Path, first: u32, last: u32) -> Result<PathBuf> {
    prepare(source.to_owned(), first, last).map(|(folder, _)| folder.join("study.json"))
}

fn save(folder: &Path, study: &Study) -> Result<()> {
    let json = serde_json::to_vec_pretty(study).map_err(|e| e.to_string())?;
    let pending = folder.join("study.json.tmp");
    fs::write(&pending, json).map_err(|e| e.to_string())?;
    fs::rename(pending, folder.join("study.json")).map_err(|e| e.to_string())
}

fn video_path(folder: &Path, frame: usize) -> PathBuf {
    folder.join(format!("video-{frame:06}.png"))
}

fn simulation_path(folder: &Path, frame: u32) -> PathBuf {
    folder.join(format!("ktf-{frame:06}.png"))
}

fn texture(ctx: &egui::Context, path: &Path) -> Result<egui::TextureHandle> {
    let png = image::open(path).map_err(|e| e.to_string())?.into_rgba8();
    let size = [png.width() as usize, png.height() as usize];
    Ok(ctx.load_texture(
        path.to_string_lossy(),
        egui::ColorImage::from_rgba_unmultiplied(size, &png),
        egui::TextureOptions::LINEAR,
    ))
}

fn seconds(base: [i64; 2], pts: i64) -> f64 {
    pts as f64 * base[0] as f64 / base[1] as f64
}

fn length(points: &[[f32; 2]]) -> f32 {
    points
        .windows(2)
        .map(|pair| (Vec2::from(pair[1]) - Vec2::from(pair[0])).length())
        .sum()
}

fn turn(points: &[[f32; 2]]) -> f32 {
    points
        .windows(3)
        .map(|p| {
            let a = Vec2::from(p[1]) - Vec2::from(p[0]);
            let b = Vec2::from(p[2]) - Vec2::from(p[1]);
            (a.x * b.y - a.y * b.x).abs().atan2(a.dot(b)).to_degrees()
        })
        .sum()
}

fn angle(points: &[[f32; 2]]) -> Option<f32> {
    let d = Vec2::from(*points.last()?) - Vec2::from(*points.first()?);
    (d.length_sq() > 0.0).then(|| d.y.atan2(d.x).to_degrees().rem_euclid(180.0))
}

fn register(from: &[[f32; 2]], to: &[[f32; 2]], point: [f32; 2]) -> Option<[f32; 2]> {
    let [a, b] = from else {
        return None;
    };
    let [c, d] = to else {
        return None;
    };
    let span = Vec2::from(*b) - Vec2::from(*a);
    let target = Vec2::from(*d) - Vec2::from(*c);
    if span.length_sq() < 16.0 || target.length_sq() < 16.0 {
        return None;
    }
    let q = (Vec2::from(point) - Vec2::from(*a)) / span.length_sq();
    let x = span.dot(q);
    let y = Vec2::new(-span.y, span.x).dot(q);
    Some((Vec2::from(*c) + x * target + y * Vec2::new(-target.y, target.x)).into())
}

fn track_patch(
    from: &image::GrayImage,
    to: &image::GrayImage,
    point: [f32; 2],
) -> Option<([f32; 2], f32)> {
    let start = [point[0].round() as i32, point[1].round() as i32];
    let (forward, score) = find_patch(from, to, start)?;
    let (backward, reverse_score) = find_patch(to, from, forward)?;
    if (start[0] - backward[0]).abs() > 2 || (start[1] - backward[1]).abs() > 2 {
        return None;
    }
    Some((
        [forward[0] as f32, forward[1] as f32],
        score.min(reverse_score),
    ))
}

fn find_patch(
    from: &image::GrayImage,
    to: &image::GrayImage,
    point: [i32; 2],
) -> Option<([i32; 2], f32)> {
    const PATCH: i32 = 5;
    const SEARCH: i32 = 18;
    let sample = |frame: &image::GrayImage, [x, y]: [i32; 2], out: &mut [f32; 121]| {
        if x < PATCH
            || y < PATCH
            || x + PATCH >= frame.width() as i32
            || y + PATCH >= frame.height() as i32
        {
            return None;
        }
        let pixels = (y - PATCH..=y + PATCH)
            .flat_map(|row| (x - PATCH..=x + PATCH).map(move |col| (col, row)));
        for (slot, (col, row)) in out.iter_mut().zip(pixels) {
            *slot = f32::from(frame.get_pixel(col as u32, row as u32).0[0]);
        }
        let mean = out.iter().sum::<f32>() / out.len() as f32;
        for value in out.iter_mut() {
            *value -= mean;
        }
        let variation = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        if variation < 28.0 {
            return None;
        }
        for value in out.iter_mut() {
            *value /= variation;
        }
        Some(())
    };
    let mut source = [0.0; 121];
    sample(from, point, &mut source)?;
    let mut target = [0.0; 121];
    let mut peaks = Vec::new();
    for y in point[1] - SEARCH..=point[1] + SEARCH {
        for x in point[0] - SEARCH..=point[0] + SEARCH {
            let position = [x, y];
            if sample(to, position, &mut target).is_some() {
                let score: f32 = source.iter().zip(target).map(|(a, b)| a * b).sum();
                peaks.push((position, score));
            }
        }
    }
    let &(best, score) = peaks.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let alternative = peaks
        .iter()
        .filter(|(p, _)| (p[0] - best[0]).abs() > 2 || (p[1] - best[1]).abs() > 2)
        .map(|(_, score)| *score)
        .fold(-1.0, f32::max);
    (score >= 0.82 && score - alternative >= 0.045).then_some((best, score))
}

fn point_gap(first: &[[f32; 2]], second: &[[f32; 2]]) -> f32 {
    first
        .iter()
        .flat_map(|&a| {
            second
                .iter()
                .map(move |&b| (Vec2::from(a) - Vec2::from(b)).length())
        })
        .fold(f32::INFINITY, f32::min)
}

fn draw(ui: &mut egui::Ui, rect: Rect, visible: Rect, points: &[[f32; 2]], color: Color32) {
    let screen = |p: [f32; 2]| {
        rect.min + (Vec2::from(p) - visible.min.to_vec2()) / visible.size() * rect.size()
    };
    let painter = ui.painter().with_clip_rect(rect);
    for pair in points.windows(2) {
        painter.line_segment(
            [screen(pair[0]), screen(pair[1])],
            Stroke::new(2.0_f32, color),
        );
    }
    for &p in points {
        painter.circle_filled(screen(p), 2.6, color);
    }
}

impl VideoStudy {
    pub fn open_case(&mut self, file: &Path) {
        let loaded = fs::read(file)
            .map_err(|e| e.to_string())
            .and_then(|bytes| serde_json::from_slice::<Study>(&bytes).map_err(|e| e.to_string()));
        match loaded {
            Ok(study)
                if !study.frames.is_empty()
                    && study.time_base.iter().all(|&v| v > 0)
                    && study.frames.windows(2).all(|p| p[1].pts >= p[0].pts) =>
            {
                self.adopt(file.parent().unwrap_or(Path::new(".")).to_owned(), study)
            }
            Ok(_) => self.status = "Invalid frame index in study.".into(),
            Err(error) => self.status = error,
        }
        self.open = true;
    }

    fn adopt(&mut self, folder: PathBuf, study: Study) {
        self.case_path = folder.join("study.json").display().to_string();
        self.study = Some(study);
        self.folder = folder;
        self.frame = 0;
        self.loaded = None;
        self.dirty = false;
        self.playback = None;
        self.status.clear();
    }

    pub fn capture_frame(&self) -> Option<u32> {
        Some(self.study.as_ref()?.frames.get(self.frame)?.index)
    }

    pub fn receive_capture(&mut self, capture: &Capture, image: &egui::ColorImage) {
        let origin = capture.rect.min * capture.pixels_per_point;
        let end = capture.rect.max * capture.pixels_per_point;
        let x0 = (origin.x.round() as usize).min(image.width());
        let y0 = (origin.y.round() as usize).min(image.height());
        let x1 = (end.x.round() as usize).min(image.width());
        let y1 = (end.y.round() as usize).min(image.height());
        if x1 <= x0 || y1 <= y0 {
            self.status = "KTF screenshot has no viewport pixels.".into();
        } else {
            let pixels: Vec<_> = (y0..y1)
                .flat_map(|y| {
                    image.pixels[y * image.width() + x0..y * image.width() + x1]
                        .iter()
                        .flat_map(|c| [c.r(), c.g(), c.b()])
                })
                .collect();
            match image::save_buffer(
                simulation_path(&self.folder, capture.frame),
                &pixels,
                (x1 - x0) as u32,
                (y1 - y0) as u32,
                image::ColorType::Rgb8,
            ) {
                Ok(()) => {
                    if let Some(study) = &mut self.study {
                        study.comparisons.push(capture.meta.clone());
                        self.dirty = true;
                    }
                    self.loaded = None;
                    self.status.clear();
                }
                Err(error) => self.status = error.to_string(),
            }
        }
        self.open = true;
    }

    pub fn show(&mut self, ctx: &egui::Context) {
        if let Some(result) = self.pending.as_ref().and_then(|rx| match rx.try_recv() {
            Ok(result) => Some(result),
            Err(mpsc::TryRecvError::Disconnected) => Some(Err("Video decoder stopped.".into())),
            Err(mpsc::TryRecvError::Empty) => None,
        }) {
            self.pending = None;
            match result {
                Ok((folder, study)) => self.adopt(folder, study),
                Err(error) => self.status = error,
            }
        }
        if !self.open {
            return;
        }
        let mut open = self.open;
        egui::Window::new("Video study")
            .open(&mut open)
            .default_width(780.0)
            .vscroll(true)
            .show(ctx, |ui| self.panel(ui));
        self.open = open;
    }

    fn panel(&mut self, ui: &mut egui::Ui) {
        ui.collapsing("Import or reopen", |ui| {
            ui.label("Source video path");
            ui.text_edit_singleline(&mut self.source);
            ui.horizontal(|ui| {
                ui.label("Source frames, zero-based");
                ui.add(egui::DragValue::new(&mut self.first));
                ui.add(egui::DragValue::new(&mut self.last));
                if ui
                    .add_enabled(
                        self.pending.is_none() && !self.dirty,
                        egui::Button::new("Decode range"),
                    )
                    .clicked()
                {
                    let (tx, rx) = mpsc::channel();
                    let source = PathBuf::from(self.source.trim().trim_matches('"'));
                    let (first, last) = (self.first, self.last);
                    std::thread::spawn(move || {
                        let _ = tx.send(prepare(source, first, last));
                    });
                    self.pending = Some(rx);
                    self.status = "Decoding original frames…".into();
                }
            });
            ui.horizontal(|ui| {
                ui.text_edit_singleline(&mut self.case_path)
                    .on_hover_text("Path to study.json");
                if ui
                    .add_enabled(
                        self.pending.is_none() && !self.dirty,
                        egui::Button::new("Open study"),
                    )
                    .clicked()
                {
                    let file = PathBuf::from(self.case_path.trim().trim_matches('"'));
                    self.open_case(&file);
                }
            });
        });
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
        let Some(study) = &mut self.study else {
            return;
        };
        ui.collapsing("Study metadata", |ui| {
            for (label, value) in [
                ("Body region", &mut study.body_region),
                ("Motion", &mut study.motion),
                ("Camera and light", &mut study.conditions),
                ("Findings", &mut study.findings),
            ] {
                ui.label(label);
                self.dirty |= ui.text_edit_multiline(value).changed();
            }
            ui.label(study.source.display().to_string());
            ui.label(&study.stream);
        });
        if let Some((start, time)) = self.playback {
            let t = time + start.elapsed().as_secs_f64() * self.speed;
            self.frame = study
                .frames
                .partition_point(|f| seconds(study.time_base, f.pts) <= t)
                .saturating_sub(1);
            if self.frame + 1 == study.frames.len() {
                self.playback = None;
            }
            ui.ctx().request_repaint_after(Duration::from_millis(15));
        }
        ui.horizontal(|ui| {
            if ui.button("−1").clicked() {
                self.playback = None;
                self.frame = self.frame.saturating_sub(1);
            }
            if ui.button("+1").clicked() {
                self.playback = None;
                self.frame = (self.frame + 1).min(study.frames.len() - 1);
            }
            if ui
                .button(if self.playback.is_some() {
                    "Pause"
                } else {
                    "Play"
                })
                .clicked()
            {
                self.playback = if self.playback.is_some() {
                    None
                } else {
                    if self.frame + 1 == study.frames.len() {
                        self.frame = 0;
                    }
                    Some((
                        Instant::now(),
                        seconds(study.time_base, study.frames[self.frame].pts),
                    ))
                };
            }
            ui.add_enabled(
                self.playback.is_none(),
                egui::DragValue::new(&mut self.speed)
                    .range(0.05..=1.0)
                    .speed(0.05)
                    .suffix("×"),
            );
            if ui
                .add(
                    egui::Slider::new(&mut self.frame, 0..=study.frames.len() - 1)
                        .show_value(false),
                )
                .changed()
            {
                self.playback = None;
            }
        });
        let f = study.frames[self.frame];
        let timestamp = seconds(study.time_base, f.pts);
        if let Some(comparison) = study.comparisons.iter().rev().find(|c| c.frame == f.index) {
            let pose = comparison.simulation_frame.map_or_else(
                || "manual pose".into(),
                |frame| format!("{} · KTF frame {frame}", comparison.motion),
            );
            ui.small(format!("Paired KTF view: {} · {pose}", comparison.model));
        }
        ui.label(format!(
            "Source frame {} · {:.6} s · PTS {}",
            f.index, timestamp, f.pts
        ));
        if self.loaded != Some(self.frame) {
            self.image = match texture(ui.ctx(), &video_path(&self.folder, self.frame)) {
                Ok(image) => Some(image),
                Err(error) => {
                    self.status = error;
                    None
                }
            };
            let path = simulation_path(&self.folder, f.index);
            self.simulation = path
                .is_file()
                .then(|| texture(ui.ctx(), &path).ok())
                .flatten();
            self.loaded = Some(self.frame);
        }
        ui.horizontal(|ui| {
            ui.label("Fold ID");
            ui.add(egui::TextEdit::singleline(&mut self.track).desired_width(95.0));
            egui::ComboBox::from_id_salt("study-tracks")
                .selected_text("Existing IDs")
                .show_ui(ui, |ui| {
                    let ids: std::collections::BTreeSet<_> =
                        study.observations.iter().map(|o| &o.track).collect();
                    for id in ids {
                        ui.selectable_value(&mut self.track, id.clone(), id);
                    }
                });
            if ui
                .add_enabled(
                    self.playback.is_none() && self.simulation.is_none(),
                    egui::Button::new("Capture KTF viewport"),
                )
                .clicked()
            {
                self.capture = true;
            }
            if ui
                .add_enabled(self.dirty, egui::Button::new("Save study"))
                .clicked()
            {
                match save(&self.folder, study) {
                    Ok(()) => {
                        self.dirty = false;
                        self.status = "Study saved.".into();
                    }
                    Err(error) => self.status = error,
                }
            }
        });
        let track = self.track.trim();
        let existing = study
            .observations
            .iter()
            .position(|o| o.frame == f.index && o.track == track);
        if !track.is_empty()
            && existing.is_none()
            && self.playback.is_none()
            && ui.button("Add observation").clicked()
        {
            study.observations.push(Observation {
                frame: f.index,
                track: track.to_owned(),
                visibility: Visibility::Uncertain,
                event: FoldEvent::None,
                confidence: 0.0,
                video: Trace::default(),
                simulation: Trace::default(),
                notes: String::new(),
            });
            self.dirty = true;
        }
        let existing = study
            .observations
            .iter()
            .position(|o| o.frame == f.index && o.track == track);
        let previous = study
            .observations
            .iter()
            .filter(|o| {
                o.frame < f.index && o.track == track && o.visibility == Visibility::Visible
            })
            .max_by_key(|o| o.frame)
            .cloned();
        let mut visible_times = study
            .observations
            .iter()
            .filter(|o| o.track == track && o.visibility == Visibility::Visible)
            .filter_map(|o| study.frames.iter().find(|f| f.index == o.frame))
            .map(|f| seconds(study.time_base, f.pts));
        if let Some(first) = visible_times.next() {
            let (earliest, latest) =
                visible_times.fold((first, first), |(lo, hi), t| (lo.min(t), hi.max(t)));
            ui.small(format!(
                "Recorded visible observations: {earliest:.3}–{latest:.3} s"
            ));
        }
        let preceding = self.frame.checked_sub(1).and_then(|index| {
            let frame = study.frames[index].index;
            study
                .observations
                .iter()
                .find(|o| {
                    o.track == track && o.frame == frame && o.visibility != Visibility::Occluded
                })
                .map(|o| (index, o.video.clone()))
        });
        let neighbor_lines: Vec<_> = study
            .observations
            .iter()
            .filter(|o| {
                o.frame == f.index && o.track != track && o.visibility == Visibility::Visible
            })
            .map(|o| o.video.line.clone())
            .filter(|p| p.len() > 1)
            .collect();
        let mut observation = existing.map(|i| &mut study.observations[i]);
        if self.playback.is_none() {
            if let Some(o) = observation.as_deref_mut() {
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("visibility")
                        .selected_text(format!("{:?}", o.visibility))
                        .show_ui(ui, |ui| {
                            for value in [
                                Visibility::Visible,
                                Visibility::Occluded,
                                Visibility::Uncertain,
                                Visibility::NotVisible,
                            ] {
                                self.dirty |= ui
                                    .selectable_value(
                                        &mut o.visibility,
                                        value,
                                        format!("{value:?}"),
                                    )
                                    .changed();
                            }
                        });
                    self.dirty |= ui
                        .add(egui::Slider::new(&mut o.confidence, 0.0..=1.0).text("confidence"))
                        .changed();
                    ui.selectable_value(&mut self.tool, Tool::Line, "Trace");
                    ui.selectable_value(&mut self.tool, Tool::Width, "Width");
                    ui.selectable_value(&mut self.tool, Tool::Anchors, "2 body points");
                    if !self.simulation_edit {
                        ui.selectable_value(
                            &mut self.tool,
                            Tool::Background,
                            "2 background points",
                        );
                    }
                    ui.selectable_value(&mut self.simulation_edit, false, "Video");
                    if self.simulation.is_some() {
                        ui.selectable_value(&mut self.simulation_edit, true, "KTF");
                    } else {
                        self.simulation_edit = false;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Observed change");
                    egui::ComboBox::from_id_salt("fold-event")
                        .selected_text(format!("{:?}", o.event))
                        .show_ui(ui, |ui| {
                            for event in [
                                FoldEvent::None,
                                FoldEvent::Emergence,
                                FoldEvent::StrongerAppearance,
                                FoldEvent::Approach,
                                FoldEvent::Separate,
                                FoldEvent::Split,
                                FoldEvent::Merge,
                                FoldEvent::Recovery,
                            ] {
                                self.dirty |= ui
                                    .selectable_value(&mut o.event, event, format!("{event:?}"))
                                    .changed();
                            }
                        });
                });
                self.dirty |= ui
                    .add(egui::TextEdit::singleline(&mut o.notes).hint_text(
                        "Note / emergence, split, merge, recovery, pose or light change",
                    ))
                    .changed();
                let trace = if self.simulation_edit {
                    &mut o.simulation
                } else {
                    &mut o.video
                };
                if !self.simulation_edit && o.visibility != Visibility::Occluded {
                    if let Some((index, prior)) = &preceding {
                        let (before, after) = if self.tool == Tool::Background {
                            (&prior.background, &mut trace.background)
                        } else {
                            (&prior.anchors, &mut trace.anchors)
                        };
                        if before.len() == 2
                            && after.is_empty()
                            && ui.button("Suggest points from previous frame").clicked()
                        {
                            let suggestions = image::open(video_path(&self.folder, *index))
                                .and_then(|a| {
                                    image::open(video_path(&self.folder, self.frame))
                                        .map(|b| (a.into_luma8(), b.into_luma8()))
                                })
                                .ok()
                                .and_then(|(a, b)| {
                                    before
                                        .iter()
                                        .map(|&p| track_patch(&a, &b, p))
                                        .collect::<Option<Vec<_>>>()
                                });
                            if let Some(points) = suggestions {
                                let score = points.iter().map(|p| p.1).fold(1.0, f32::min);
                                after.extend(points.into_iter().map(|p| p.0));
                                self.dirty = true;
                                self.status = format!(
                                    "Patch match {score:.2}. Verify both suggested points."
                                );
                            } else {
                                self.status = "No unambiguous match. Place body or background points by hand.".into();
                            }
                        }
                    }
                }
                if ui.button("Undo point").clicked() {
                    let points = match self.tool {
                        Tool::Line => &mut trace.line,
                        Tool::Width => &mut trace.width,
                        Tool::Anchors => &mut trace.anchors,
                        Tool::Background => &mut trace.background,
                    };
                    self.dirty |= points.pop().is_some();
                }
            }
        }
        ui.horizontal(|ui| {
            ui.add(egui::Slider::new(&mut self.zoom, 1.0..=6.0).text("Video zoom"));
            if self.zoom > 1.0 {
                let half = 0.5 / self.zoom;
                ui.add(egui::Slider::new(&mut self.center.x, half..=1.0 - half).text("X"));
                ui.add(egui::Slider::new(&mut self.center.y, half..=1.0 - half).text("Y"));
            }
        });
        let editable = self.playback.is_none();
        let width = (ui.available_width() - if self.simulation.is_some() { 12.0 } else { 0.0 })
            / if self.simulation.is_some() { 2.0 } else { 1.0 };
        let show_image = |ui: &mut egui::Ui, image: &egui::TextureHandle, is_sim| {
            let size = image.size_vec2();
            let scale = (width / size.x).min(410.0 / size.y);
            let half = Vec2::splat(if is_sim { 0.5 } else { 0.5 / self.zoom });
            let center = self.center.clamp(half, Vec2::splat(1.0) - half);
            let uv = Rect::from_min_max((center - half).to_pos2(), (center + half).to_pos2());
            let visible = Rect::from_min_max(
                (uv.min.to_vec2() * size).to_pos2(),
                (uv.max.to_vec2() * size).to_pos2(),
            );
            let response = ui.add(
                egui::Image::new((image.id(), size * scale))
                    .uv(uv)
                    .sense(egui::Sense::click()),
            );
            (response, visible)
        };
        let mut clicked = None;
        ui.horizontal_top(|ui| {
            for (is_sim, image) in [(false, &self.image), (true, &self.simulation)] {
                let Some(image) = image else {
                    continue;
                };
                let (r, visible) = show_image(ui, image, is_sim);
                if let Some(o) = observation.as_deref() {
                    let trace = if is_sim { &o.simulation } else { &o.video };
                    if o.visibility == Visibility::Visible || is_sim {
                        draw(ui, r.rect, visible, &trace.line, Color32::YELLOW);
                        draw(ui, r.rect, visible, &trace.width, Color32::LIGHT_GREEN);
                    }
                    draw(ui, r.rect, visible, &trace.anchors, Color32::LIGHT_BLUE);
                    draw(
                        ui,
                        r.rect,
                        visible,
                        &trace.background,
                        Color32::from_rgb(215, 165, 250),
                    );
                    if !is_sim && o.visibility == Visibility::Visible {
                        let mapped: Vec<_> = o
                            .simulation
                            .line
                            .iter()
                            .filter_map(|&point| {
                                register(&o.simulation.anchors, &o.video.anchors, point)
                            })
                            .collect();
                        draw(ui, r.rect, visible, &mapped, Color32::LIGHT_RED);
                        if o.video.line.is_empty() {
                            if let Some(prev) = &previous {
                                let hint: Vec<_> = prev
                                    .video
                                    .line
                                    .iter()
                                    .filter_map(|&point| {
                                        register(&prev.video.anchors, &o.video.anchors, point)
                                    })
                                    .collect();
                                draw(ui, r.rect, visible, &hint, Color32::GRAY);
                            }
                        }
                    }
                }
                if editable && is_sim == self.simulation_edit && r.clicked() {
                    if let Some(p) = r.interact_pointer_pos() {
                        clicked = Some(
                            (visible.min.to_vec2()
                                + (p - r.rect.min) / r.rect.size() * visible.size())
                            .into(),
                        );
                    }
                }
            }
        });
        if let Some(o) = observation {
            if let Some(point) = clicked {
                let trace = if self.simulation_edit {
                    &mut o.simulation
                } else {
                    &mut o.video
                };
                let points = match self.tool {
                    Tool::Line => &mut trace.line,
                    Tool::Width => &mut trace.width,
                    Tool::Anchors => &mut trace.anchors,
                    Tool::Background => &mut trace.background,
                };
                if self.tool == Tool::Line || points.len() < 2 {
                    points.push(point);
                    self.dirty = true;
                }
            }
            if o.visibility == Visibility::Visible && o.video.line.len() > 1 {
                let len = length(&o.video.line);
                let orientation = angle(&o.video.line).unwrap_or(0.0);
                if let Some(gap) = neighbor_lines
                    .iter()
                    .map(|line| point_gap(&o.video.line, line))
                    .reduce(f32::min)
                {
                    ui.label(format!(
                        "Closest traced fold: {gap:.1} px between sampled points"
                    ));
                }
                ui.label(format!("Video projection: length {len:.1} px · direction {orientation:.1}° · total turn {:.1}°",
                    turn(&o.video.line)));
                if o.video.width.len() == 2 {
                    ui.label(format!("Visible width {:.1} px", length(&o.video.width)));
                }
                if let Some(prev) = previous.filter(|p| p.video.line.len() > 1) {
                    if let Some(before) = study.frames.iter().find(|p| p.index == prev.frame) {
                        let dt = timestamp - seconds(study.time_base, before.pts);
                        if dt > 0.0 {
                            let p = prev.video.line[0];
                            let q = Vec2::from(o.video.line[0]);
                            for (before, after, label) in [
                                (
                                    &prev.video.background,
                                    &o.video.background,
                                    "Background-relative",
                                ),
                                (&prev.video.anchors, &o.video.anchors, "Body-relative"),
                            ] {
                                if let Some(aligned) = register(before, after, p) {
                                    ui.label(format!(
                                        "{label} start-point displacement: {:.1} px",
                                        (q - Vec2::from(aligned)).length()
                                    ));
                                }
                            }
                            ui.label(format!(
                                "Length change since prior visible trace {:+.1} px/s",
                                (len - length(&prev.video.line)) as f64 / dt
                            ));
                        }
                    }
                }
                let mapped: Vec<_> = o
                    .simulation
                    .line
                    .iter()
                    .filter_map(|&point| register(&o.simulation.anchors, &o.video.anchors, point))
                    .collect();
                if mapped.len() > 1 {
                    let angle_error = angle(&mapped).map(|a| {
                        let difference = (a - orientation).abs();
                        difference.min(180.0 - difference)
                    });
                    ui.label(format!("KTF overlay (red): length difference {:+.1} px, direction difference {:.1}°",
                        length(&mapped) - len, angle_error.unwrap_or(0.0)));
                }
            }
        }
        ui.small("Blue body points and purple background points estimate in-plane motion separately. Gray is the prior trace reprojected from body points. Mark visibility by hand.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_tracker_finds_translation_and_declines_textureless_matches() {
        let mut first = image::GrayImage::new(80, 80);
        let mut second = image::GrayImage::new(80, 80);
        for y in 24..=35 {
            for x in 24..=35 {
                let value = ((x * 13 + y * 31 + x * y * 3) % 251) as u8;
                first.put_pixel(x, y, image::Luma([value]));
                second.put_pixel(x + 5, y - 3, image::Luma([value]));
            }
        }
        assert_eq!(
            track_patch(&first, &second, [30.0, 30.0]).unwrap().0,
            [35.0, 27.0]
        );
        assert!(track_patch(&first, &second, [55.0, 55.0]).is_none());
    }

    #[test]
    fn body_and_background_registration_handles_translation_scale_and_rotation() {
        let source = [[10.0, 10.0], [30.0, 10.0]];
        let destination = [[50.0, 90.0], [50.0, 130.0]];
        let point = register(&source, &destination, [20.0, 15.0]).unwrap();
        assert!((Vec2::from(point) - Vec2::new(40.0, 110.0)).length() < 0.001);
        assert!(register(&source, &[[20.0, 20.0]; 2], [20.0, 15.0]).is_none());
    }
}
