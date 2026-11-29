use super::*;
use serde_json::json;
use std::{
    fs,
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

struct Audit {
    viewer: Viewer,
    output: PathBuf,
    log: fs::File,
    views: fs::File,
    poses: Vec<(String, Vec3)>,
    pose_index: usize,
    shots: Vec<&'static str>,
    pending: Option<(String, Instant, bool)>,
    error: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

fn poses() -> Vec<(String, Vec3)> {
    let mut frames = vec![("исходная".into(), Vec3::ZERO)];
    frames.extend((1..=8).map(|i| ("подъём".into(), Vec3::new(0., -10. * i as f32, 0.))));
    let approach: Vec<f32> = (1..=12)
        .map(|i| -5. * i as f32)
        .chain([-61., -62., -63., -64., -65.])
        .chain((14..=24).map(|i| -5. * i as f32))
        .collect();
    let at = |z| Vec3::new(0., -80., z);
    for cycle in 0..2 {
        frames.extend(
            approach
                .iter()
                .map(|&z| (format!("сближение {}", cycle + 1), at(z))),
        );
        frames.extend((0..4).map(|_| ("удержание".into(), at(-120.))));
        frames.extend(
            approach
                .iter()
                .rev()
                .skip(1)
                .map(|&z| ("снятие нагрузки".into(), at(z))),
        );
        frames.push(("восстановление".into(), at(0.)));
    }
    frames.push(("резкое движение".into(), at(-120.)));
    frames.push(("резкое снятие".into(), at(0.)));
    frames.extend(
        (0..=8)
            .rev()
            .map(|i| ("возврат".into(), Vec3::new(0., -10. * i as f32, 0.))),
    );
    frames.extend((0..4).map(|_| ("покой".into(), Vec3::ZERO)));
    frames
}

fn edges(body: &BodyContact, surface: &Surface, points: &[Vec3]) -> [f32; 3] {
    let mut values = Vec::new();
    for &[a, b] in &body.contact_edges {
        let length = surface.rest[a].distance(surface.rest[b]);
        if length > 0.008 {
            values.push(points[a].distance(points[b]) / length);
        }
    }
    values.sort_unstable_by(f32::total_cmp);
    if values.is_empty() {
        return [1.; 3];
    }
    [
        values[0],
        values[values.len() * 95 / 100],
        values[values.len() - 1],
    ]
}

impl Audit {
    fn next_pose(&mut self) -> Result<(), String> {
        let (stage, pose) = &self.poses[self.pose_index];
        let model = self
            .viewer
            .model
            .as_mut()
            .ok_or_else(|| self.viewer.error.clone())?;
        let shoulder = model.arms[0].ok_or("Left shoulder missing")?;
        model.joint = Some(shoulder);
        model.offsets[shoulder] = *pose;
        let support = model.surface_with_drivers();
        let clock = Instant::now();
        model.pose();
        let ms = clock.elapsed().as_secs_f64() * 1000.0;
        let worker = model.leg_contact.ipc.borrow();
        let worker = worker.as_ref().ok_or("IPC unavailable")?;
        let status = model.leg_contact.ipc_status.borrow();
        if !status.contains("RMS") {
            return Err(status.clone());
        }
        let input =
            model
                .leg_contact
                .contact_quality(&model.surface, &model.surface.rest, &support);
        let output =
            model
                .leg_contact
                .contact_quality(&model.surface, &model.surface.rest, &worker.last);
        let metrics = json!({
            "frame": self.pose_index, "stage": stage, "pose": pose.to_array(), "ms": ms,
            "vertices": model.surface.rest.len(), "triangles": model.surface.body_faces.len(), "bones":model.rig.joint_ids.len(),
            "input": {"crossings": input.crossings, "depth": input.signed_depth, "edge": edges(&model.leg_contact,&model.surface,&support)},
            "output": {"crossings": output.crossings, "depth": output.signed_depth, "edge": edges(&model.leg_contact,&model.surface,&worker.last)},
            "solver": worker.audit_metrics(),
        });
        writeln!(self.log, "{metrics}").map_err(|e| e.to_string())?;
        self.shots = if self.pose_index == 25 || self.pose_index == 36 {
            vec![
                "front", "rear", "side", "angle45", "contact", "fold", "grid",
            ]
        } else {
            vec!["front"]
        };
        self.shots.reverse();
        Ok(())
    }

    fn update_audit(
        &mut self,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
    ) -> Result<(), String> {
        if let Some((name, start, requested)) = &mut self.pending {
            let image = ctx.input(|i| {
                i.events.iter().find_map(|e| {
                    if let egui::Event::Screenshot {
                        image, user_data, ..
                    } = e
                    {
                        if user_data.data.as_ref()?.downcast_ref::<String>()? == name {
                            return Some(image.clone());
                        }
                    }
                    None
                })
            });
            if let Some(image) = image {
                if image.pixels.iter().all(|p| *p == image.pixels[0]) {
                    return Err(format!("Empty WGPU capture: {name}"));
                }
                let bytes: Vec<u8> = image.pixels.iter().flat_map(|p| p.to_array()).collect();
                image::save_buffer(
                    self.output.join(format!("{name}.png")),
                    &bytes,
                    image.width() as u32,
                    image.height() as u32,
                    image::ColorType::Rgba8,
                )
                .map_err(|e| e.to_string())?;
                self.pending = None;
                if self.shots.is_empty() {
                    self.pose_index += 1;
                }
            } else {
                if start.elapsed() > Duration::from_secs(20) {
                    return Err(format!("Screenshot timeout: {name}"));
                }
                eframe::App::update(&mut self.viewer, ctx, frame);
                if !*requested {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(
                        name.clone(),
                    )));
                    *requested = true;
                }
                ctx.request_repaint();
                return Ok(());
            }
        }
        if self.pose_index == self.poses.len() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return Ok(());
        }
        if self.shots.is_empty() {
            self.next_pose()?;
        }
        let shot = self.shots.pop().unwrap();
        let model = self.viewer.model.as_ref().unwrap();
        let mut camera = Camera::for_body();
        camera.target.y = 0.65;
        camera.zoom(320.);
        let (yaw, pitch) = match shot {
            "rear" => (std::f32::consts::PI, 0.05),
            "side" => (std::f32::consts::FRAC_PI_2, 0.05),
            "angle45" => (std::f32::consts::FRAC_PI_4, 0.05),
            "contact" | "fold" | "grid" => {
                let shoulder = model.arms[0].unwrap();
                let pivot = model
                    .rig
                    .joint_ids
                    .iter()
                    .zip(model.rig.bones())
                    .find(|(&joint, _)| joint == shoulder)
                    .unwrap()
                    .1[1];
                camera.target = pivot + Vec3::new(-0.10 * pivot.x.signum(), -0.34, 0.09);
                camera.zoom(445.);
                (if shot == "fold" { 0.96 } else { 0.50 }, -0.18)
            }
            _ => (0.0, 0.05),
        };
        camera.orbit(Vec2::new((0.12 - yaw) / 0.009, (pitch - 0.05) / 0.009));
        let info = json!({"frame":self.pose_index,"view":shot,"yaw_radians":yaw,
            "pitch_radians":pitch,"target":camera.target.to_array(),
            "distance":camera.position().distance(camera.target),"window_points":[1200,800]});
        writeln!(self.views, "{info}").map_err(|e| e.to_string())?;
        self.viewer.camera = camera;
        self.viewer.show_polygon_strain = shot == "grid";
        self.viewer.polygon_layout = None;
        render::init(
            &self.viewer.renderer,
            &model.mesh.vertices,
            &model.mesh.indices,
        );
        render::set_imported_materials(&self.viewer.renderer, &model.rig.appearance);
        eframe::App::update(&mut self.viewer, ctx, frame);
        let name = format!("{:03}-{shot}", self.pose_index);
        self.pending = Some((name, Instant::now(), false));
        ctx.request_repaint();
        Ok(())
    }
}

impl eframe::App for Audit {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Err(error) = self.update_audit(ctx, frame) {
            *self.error.lock().unwrap() = Some(error);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

pub(crate) fn run(model: PathBuf, output: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    if !crate::ipc_contact::enabled() {
        return Err("KTF_IPC_PYTHON missing".into());
    }
    fs::create_dir(&output)?;
    let log = fs::File::create(output.join("metrics.jsonl"))?;
    let views = fs::File::create(output.join("views.jsonl"))?;
    let error = std::sync::Arc::new(std::sync::Mutex::new(None));
    let shared_error = error.clone();
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: render::DEPTH_BITS,
        viewport: egui::ViewportBuilder::default().with_inner_size([1200., 800.]),
        ..Default::default()
    };
    eframe::run_native(
        "KTF · IPC audit",
        options,
        Box::new(move |cc| {
            Ok(Box::new(Audit {
                viewer: Viewer::new(cc, &model),
                output,
                log,
                views,
                poses: poses(),
                pose_index: 0,
                shots: Vec::new(),
                pending: None,
                error: shared_error,
            }))
        }),
    )?;
    let outcome = error.lock().unwrap().take();
    outcome.map_or(Ok(()), |e| Err(e.into()))
}
