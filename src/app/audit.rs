use super::*;
use std::{
    fs,
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const SCENES: [(u32, bool); 6] = [
    (0, true),
    (2, true),
    (5, true),
    (5, false),
    (8, false),
    (2, true),
];

struct Audit {
    editor: Editor,
    folder: PathBuf,
    log: fs::File,
    outcome: Arc<Mutex<Option<String>>>,
    index: usize,
    starting: bool,
    pending: bool,
    before_toggle: Vec<Vec3>,
    started: Instant,
}

impl Audit {
    fn update_audit(
        &mut self,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
    ) -> Result<(), String> {
        if self.started.elapsed() > Duration::from_secs(120) {
            return Err(format!("Editor audit timed out at case {}", self.index));
        }
        if self.pending {
            for event in ctx.input(|i| i.events.clone()) {
                if let egui::Event::Screenshot {
                    image, user_data, ..
                } = event
                {
                    if user_data
                        .data
                        .as_ref()
                        .and_then(|value| value.downcast_ref::<usize>())
                        == Some(&self.index)
                    {
                        let path = self.folder.join(format!("{:03}-editor.png", self.index));
                        image::save_buffer(
                            path,
                            image.as_raw(),
                            image.width() as u32,
                            image.height() as u32,
                            image::ColorType::Rgba8,
                        )
                        .map_err(|e| e.to_string())?;
                        self.index += 1;
                        self.starting = true;
                        self.pending = false;
                    }
                }
            }
        }
        let Some(&(target, dsn)) = SCENES.get(self.index) else {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return Ok(());
        };
        if self.starting {
            let test = &mut self
                .editor
                .imported
                .as_mut()
                .ok_or("Editor model unavailable")?
                .test;
            test.enabled = true;
            test.seek(target);
            test.layers.dsn = dsn;
            self.editor.dirty = true;
            self.starting = false;
            self.started = Instant::now();
        }
        eframe::App::update(&mut self.editor, ctx, frame);
        if let Some(error) = &self.editor.import_error {
            return Err(error.clone());
        }
        if !self.pending && !self.editor.simulation.is_empty() {
            let test = &self
                .editor
                .imported
                .as_ref()
                .ok_or("Editor model unavailable")?
                .test;
            if test.frame == Some(target) {
                let preserved = match self.index {
                    2 => {
                        self.before_toggle
                            .clone_from(&self.editor.simulation.positions);
                        None
                    }
                    3 => Some(self.before_toggle == self.editor.simulation.positions),
                    _ => None,
                };
                if preserved == Some(false) {
                    return Err("DSN display toggle moved physical vertices".into());
                }
                let metrics = serde_json::json!({
                    "case": self.index, "frame": target, "dsn": dsn, "same_positions_as_previous": preserved,
                    "elapsed_ms": self.started.elapsed().as_secs_f64()*1000.0,
                    "solver_component_ms": test.cpu_ms, "vertices": self.editor.simulation.positions.len(),
                });
                writeln!(self.log, "{metrics}").map_err(|e| e.to_string())?;
                self.pending = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(
                    self.index,
                )));
            }
        }
        ctx.request_repaint_after(Duration::from_millis(16));
        Ok(())
    }
}

impl eframe::App for Audit {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Err(error) = self.update_audit(ctx, frame) {
            *self.outcome.lock().unwrap() = Some(error);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

pub(crate) fn run(model: PathBuf, folder: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir(&folder)?;
    let log = fs::File::create(folder.join("metrics.jsonl"))?;
    let outcome = Arc::new(Mutex::new(None));
    let shared = outcome.clone();
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: render::DEPTH_BITS,
        viewport: egui::ViewportBuilder::default().with_inner_size([1200., 800.]),
        ..Default::default()
    };
    eframe::run_native(
        "KTF · Editor audit",
        options,
        Box::new(move |cc| {
            let mut editor = Editor::new(cc);
            editor.open_startup_model(&model)?;
            Ok(Box::new(Audit {
                editor,
                folder,
                log,
                outcome: shared,
                index: 0,
                starting: true,
                pending: false,
                before_toggle: Vec::new(),
                started: Instant::now(),
            }))
        }),
    )?;
    let failure = outcome.lock().unwrap().take();
    failure.map_or(Ok(()), |error| Err(error.into()))
}
