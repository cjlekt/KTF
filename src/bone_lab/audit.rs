use super::library::{ADAPTIVE, LEVEL_COUNT};
use super::*;
use std::time::Duration;

struct Capture {
    template: Option<usize>,
    yaw: f32,
    pitch: f32,
    grid: bool,
    name: String,
    overlay: bool,
    deviations: bool,
    diagnostics: u8,
}

pub(super) struct Audit {
    output: PathBuf,
    shots: std::collections::VecDeque<Capture>,
    capture: Option<(String, Instant)>,
    orbit: Option<Instant>,
    frames: Vec<f64>,
    finished: bool,
    zonal: bool,
}

impl Audit {
    pub fn new(output: PathBuf, templates: &[Template], zonal: bool) -> Self {
        let mut shots = std::collections::VecDeque::new();
        if zonal {
            for kind in [Kind::Humerus, Kind::Rib] {
                for (lod, label, diagnostics) in [
                    (AFR, "v1-wire", 0),
                    (AFR_V2, "v2-wire", 0),
                    (AFR_V3, "v3-wire", 0),
                    (AFR_V3, "v3-zones", 1),
                    (AFR_V3, "v3-guides", 2),
                ] {
                    let index = templates
                        .iter()
                        .position(|t| t.kind == kind && t.lod == lod)
                        .unwrap();
                    shots.push_back(Capture {
                        template: Some(index),
                        yaw: 0.23,
                        pitch: 0.07,
                        grid: true,
                        name: format!("{}-{label}", kind.id()),
                        overlay: false,
                        deviations: false,
                        diagnostics,
                    });
                }
            }
            return Self {
                output,
                shots,
                capture: None,
                orbit: None,
                frames: Vec::new(),
                finished: false,
                zonal,
            };
        }
        for (index, name) in ["humerus", "scapula", "clavicle", "rib-cage"]
            .into_iter()
            .enumerate()
        {
            for lod in 0..LEVEL_COUNT {
                for (view, grid) in [("solid", false), ("wire", true)] {
                    shots.push_back(Capture {
                        template: Some(index * LEVEL_COUNT + lod),
                        yaw: 0.23,
                        pitch: 0.07,
                        grid,
                        name: format!("{name}-lod{lod}-{view}"),
                        overlay: false,
                        deviations: false,
                        diagnostics: 0,
                    });
                }
            }
            for (view, overlay, deviations) in
                [("overlay", true, false), ("deviation", false, true)]
            {
                shots.push_back(Capture {
                    template: Some(index * LEVEL_COUNT + ADAPTIVE as usize),
                    yaw: 0.23,
                    pitch: 0.07,
                    grid: false,
                    name: format!("{name}-{view}"),
                    overlay,
                    deviations,
                    diagnostics: 0,
                });
            }
        }
        for (name, yaw, pitch, grid) in [
            ("assembly-front", 0., 0., false),
            ("assembly-rear", std::f32::consts::PI, 0., false),
            ("assembly-wire", 0.46, 0.16, true),
        ] {
            shots.push_back(Capture {
                template: None,
                yaw,
                pitch,
                grid,
                name: name.into(),
                overlay: false,
                deviations: false,
                diagnostics: 0,
            });
        }
        Self {
            output,
            shots,
            capture: None,
            orbit: None,
            frames: Vec::new(),
            finished: false,
            zonal,
        }
    }

    pub fn cpu_frame(&mut self, took: Duration) {
        if self.orbit.is_some() && !self.finished {
            self.frames.push(took.as_secs_f64() * 1000.0);
        }
    }

    pub fn advance(
        &mut self,
        lab: &mut Lab,
        ctx: &egui::Context,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.finished {
            return Ok(());
        }
        if let Some((name, start)) = &self.capture {
            let image = ctx.input(|i| {
                i.events.iter().find_map(|event| match event {
                    egui::Event::Screenshot {
                        image, user_data, ..
                    } if user_data
                        .data
                        .as_ref()
                        .and_then(|d| d.downcast_ref::<String>())
                        == Some(name) =>
                    {
                        Some(image.clone())
                    }
                    _ => None,
                })
            });
            if let Some(image) = image {
                if image.pixels.iter().all(|p| *p == image.pixels[0]) {
                    return Err(format!("Пустой кадр {name}").into());
                }
                let bytes: Vec<_> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
                image::save_buffer(
                    self.output.join(format!("{name}.png")),
                    &bytes,
                    image.width() as u32,
                    image.height() as u32,
                    image::ColorType::Rgba8,
                )?;
                self.capture = None;
            } else {
                if start.elapsed() > Duration::from_secs(10) {
                    return Err(format!("Тайм-аут кадра {name}").into());
                }
                ctx.request_repaint_after(Duration::from_millis(25));
                return Ok(());
            }
        }
        if let Some(shot) = self.shots.pop_front() {
            lab.scene = if let Some(index) = shot.template {
                let mut scene = Scene::default();
                scene.add(&lab.templates[index])?;
                scene
            } else {
                Scene::assembly(&lab.templates, ADAPTIVE)
            };
            lab.selected = Some(1);
            lab.isolated = false;
            lab.grid = shot.grid;
            lab.overlay = shot.overlay;
            lab.deviations = shot.deviations;
            lab.axes = false;
            lab.joints = false;
            lab.quad_layers.zones = shot.diagnostics == 1;
            lab.quad_layers.faces = shot.diagnostics == 1;
            lab.afr_closed_curve = shot.diagnostics == 2;
            lab.afr_longitudinal = shot.diagnostics == 2;
            lab.afr_transverse = shot.diagnostics == 2;
            lab.afr_poles = shot.diagnostics == 2;
            lab.dirty = true;
            lab.view(shot.yaw, shot.pitch, false);
            lab.frame_scene();
            if let Some(index) = shot.template {
                // All comparisons use the LOD 0 bounds, also used to center its
                // descendants. Decimation must not alter viewport framing.
                let source = lab
                    .templates
                    .iter()
                    .find(|t| t.lod == 0 && t.kind == lab.templates[index].kind)
                    .unwrap();
                let lo = source.points.iter().copied().reduce(Vec3::min).unwrap();
                let hi = source.points.iter().copied().reduce(Vec3::max).unwrap();
                lab.camera
                    .frame((lo + hi) * 0.5, (hi - lo).max_element() * 0.49);
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(
                shot.name.clone(),
            )));
            self.capture = Some((shot.name, Instant::now()));
            ctx.request_repaint();
        } else if self.zonal {
            self.finished = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else if let Some(start) = self.orbit {
            let seconds = start.elapsed().as_secs_f64();
            if seconds >= 8.0 {
                self.frames.sort_by(f64::total_cmp);
                let n = self.frames.len();
                let result = serde_json::json!({"frames": n,"seconds":seconds,"hz":n as f64/seconds,
                    "ui_update_cpu_median_ms": self.frames[n/2],
                    "ui_update_cpu_p95_ms": self.frames[((n-1)*95)/100],
                    "ui_update_cpu_max_ms": self.frames[n-1],
                    "scene_vertices": lab.scene.bones.iter().map(|b|lab.template(b).points.len()).sum::<usize>(),
                    "draw_vertices":lab.mesh.vertices.len()});
                std::fs::write(
                    self.output.join("orbit.json"),
                    serde_json::to_vec_pretty(&result)?,
                )?;
                self.finished = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                lab.view((seconds * 0.68) as f32, 0.18, false);
                ctx.request_repaint_after(Duration::from_millis(16));
            }
        } else {
            // The camera is the only changing input in the steady-state measurement.
            self.orbit = Some(Instant::now());
            std::fs::write(
                self.output.join("orbit.started"),
                b"8-second assembled scene orbit",
            )?;
            ctx.request_repaint();
        }
        Ok(())
    }
}
