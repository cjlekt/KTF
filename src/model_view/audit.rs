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
    coordinates: Option<fs::File>,
    activity: Option<fs::File>,
    stages: Option<StageCapture>,
    right_arm_pose: Option<Vec3>,
    bimanual: bool,
    axis_sweep: bool,
    skinned: Vec<Vec3>,
    diagnostics: Option<(crate::skeleton_diagnostics::SurfaceDiagnostics, std::io::BufWriter<fs::File>)>,
    close_during: Option<usize>,
    poses: Vec<(String, Vec3)>,
    pose_index: usize,
    warm_done: bool,
    waiting: bool,
    last_pending_update: Option<Instant>,
    pending_updates: Vec<f64>,
    shots: Vec<&'static str>,
    pending: Option<(String, Instant, bool)>,
    error: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

struct StageCapture {
    skinning: fs::File,
    visible: fs::File,
    points: Vec<Vec3>,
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

fn axis_poses() -> Vec<(String, Vec3)> {
    let angles = [
        0., 15., 30., 45., 60., 90., 120., 179., 180., 181., 240., 300., 360.,
    ];
    let mut poses = Vec::new();
    for (axis, name) in [(Vec3::X, "X"), (Vec3::Y, "Y"), (Vec3::Z, "Z")] {
        for direction in [1., -1.] {
            poses.extend(
                angles
                    .iter()
                    .map(|angle| (name.into(), axis * (*angle * direction))),
            );
        }
    }
    poses.extend([
        ("KTF-001".into(), Vec3::new(0., -80., -60.)),
        ("KTF-001".into(), Vec3::new(0., -80., -65.)),
        ("KTF-001".into(), Vec3::new(0., -80., -120.)),
        ("Возврат".into(), Vec3::ZERO),
    ]);
    poses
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
    fn next_pose(&mut self) -> Result<bool, String> {
        let asynchronous = self.viewer.core.is_some();
        // Match the original Viewer constructor's neutral solve before frame 0.
        if asynchronous && !self.warm_done {
            if !self.waiting {
                self.viewer.submit_pose()?;
                self.waiting = true;
            }
            if let Some(frame) = self.viewer.core.as_mut().and_then(|c| c.poll()) {
                self.viewer.publish_pose(frame?);
                self.warm_done = true;
                self.waiting = false;
            }
            return Ok(false);
        }

        let (stage, pose) = self.poses[self.pose_index].clone();
        let model = self
            .viewer
            .model
            .as_mut()
            .ok_or_else(|| self.viewer.error.clone())?;
        let shoulder = model.arms[0].ok_or("Left shoulder missing")?;
        model.joint = Some(shoulder);
        model.offsets[shoulder] = pose;
        if self.bimanual {
            let right = model.arms[2].ok_or("Right shoulder missing")?;
            let right_pose = Vec3::new(0., -0.5 * pose.y, -0.45 * pose.z);
            model.offsets[right] = right_pose;
            self.right_arm_pose = Some(right_pose);
        }
        if self.viewer.skinning_audit {
            let clock = Instant::now();
            model.skinning_only(!self.axis_sweep, &mut self.skinned);
            let ms = clock.elapsed().as_secs_f64() * 1000.;
            let axes = model.rig.joint_axes(shoulder).map(|p| p.to_array());
            if let Some((probe, stream)) = &mut self.diagnostics {
                let started = Instant::now();
                let surface = probe.measure(self.pose_index, &self.skinned);
                let rig = model.rig.posed_joint_diagnostics();
                let supports: Vec<_> = self.viewer.geometric_bones.iter().filter_map(|bone| {
                    let started = Instant::now();
                    let (origin, rotation) = model.rig.mesh_bone_frame(bone);
                    let side = if bone.name.ends_with(".L") { 0 } else { 2 };
                    let shoulder = model.rig.joint_axes(model.arms[side]?)[0];
                    let closest = bone.closest(rotation.conjugate() * (shoulder - origin))?;
                    Some(json!({"bone": bone.name, "anchor": bone.anchor, "origin": origin.to_array(),
                        "rotation": rotation.to_array(), "closest_local_to_joint": closest,
                        "elapsed_ms": started.elapsed().as_secs_f64() * 1000.}))
                }).collect();
                let record = json!({"schema": 1, "frame": self.pose_index, "pose": pose.to_array(),
                    "surface": surface, "rig": rig, "mesh_bones": supports,
                    "girdle": model.rig.girdle_metrics(),
                    "analysis_ms": started.elapsed().as_secs_f64() * 1000.});
                writeln!(stream, "{record}").map_err(|e| e.to_string())?;
                stream.flush().map_err(|e| e.to_string())?;
            }
            model.update_pose_mesh(&self.skinned, false);
            if let Some(file) = &mut self.coordinates {
                file.write_all(bytemuck::cast_slice(&self.skinned))
                    .map_err(|e| e.to_string())?;
            }
            let upload = render::upload(&self.viewer.renderer, &model.mesh.vertices, false);
            self.write_pose(
                &stage,
                pose,
                ms,
                json!({"axes": axes}),
                serde_json::Value::Null,
                serde_json::Value::Null,
                Some(upload),
            )?;
            return Ok(true);
        }

        let frame = if asynchronous {
            if !self.waiting {
                self.viewer.submit_pose()?;
                self.waiting = true;
                self.last_pending_update = None;
                self.pending_updates.clear();
            }
            let Some(result) = self.viewer.core.as_mut().and_then(|c| c.poll()) else {
                let now = Instant::now();
                if let Some(previous) = self.last_pending_update.replace(now) {
                    self.pending_updates
                        .push(now.duration_since(previous).as_secs_f64() * 1000.0);
                }
                return Ok(false);
            };
            self.waiting = false;
            Some(result?)
        } else {
            None
        };

        let model = self.viewer.model.as_mut().unwrap();
        let clock = frame.as_ref().map_or_else(Instant::now, |f| f.submitted);
        let (support, positions, solver, revision) = if let Some(f) = &frame {
            (
                &f.target[..],
                &f.positions[..],
                f.metrics.clone(),
                json!([f.revision.scene, f.revision.step]),
            )
        } else {
            // Keep the synchronous audit route for control measurements.
            let support = model.surface_with_drivers();
            model.pose();
            let ms = clock.elapsed().as_secs_f64() * 1000.0;
            let (solver, values) = {
                let worker = model.leg_contact.ipc.borrow();
                let worker = worker.as_ref().ok_or("IPC unavailable")?;
                let status = model.leg_contact.ipc_status.borrow();
                if !status.contains("RMS") {
                    return Err(status.clone());
                }
                (
                    worker.audit_metrics().clone(),
                    Self::pose_metrics(model, &support, &worker.last),
                )
            };
            let upload = render::upload(&self.viewer.renderer, &model.mesh.vertices, false);
            if let Some(file) = &mut self.coordinates {
                let state = model.leg_contact.ipc.borrow();
                let positions = &state.as_ref().ok_or("IPC unavailable")?.last;
                file.write_all(bytemuck::cast_slice(positions))
                    .map_err(|e| e.to_string())?;
            }
            if let Some(file) = &mut self.activity {
                file.write_all(bytemuck::cast_slice(&support))
                    .map_err(|e| e.to_string())?;
            }
            self.write_pose(
                &stage,
                pose,
                ms,
                values,
                solver,
                serde_json::Value::Null,
                Some(upload),
            )?;
            return Ok(true);
        };
        let elapsed_before_diagnostics = clock.elapsed();
        // Compute diagnostic values before moving the accepted and target buffers back to the viewer.
        let values = Self::pose_metrics(model, support, positions);
        if let Some(file) = &mut self.coordinates {
            file.write_all(bytemuck::cast_slice(positions))
                .map_err(|e| e.to_string())?;
        }
        if let Some(file) = &mut self.activity {
            file.write_all(bytemuck::cast_slice(support))
                .map_err(|e| e.to_string())?;
        }
        if let Some(stages) = &mut self.stages {
            let girdle = model
                .rig
                .shoulder_girdle_offsets(model.arms, &model.offsets);
            model.rig.evaluate_pose_into(
                girdle.as_deref().unwrap_or(&model.offsets),
                &mut stages.points,
            );
            stages
                .skinning
                .write_all(bytemuck::cast_slice(&stages.points))
                .map_err(|e| e.to_string())?;
        }
        let publishing = Instant::now();
        self.viewer.publish_pose(frame.unwrap());
        let ms = (elapsed_before_diagnostics + publishing.elapsed()).as_secs_f64() * 1000.0;
        let model = self.viewer.model.as_ref().unwrap();
        if let Some(stages) = &mut self.stages {
            stages.points.resize(model.surface.rest.len(), Vec3::ZERO);
            let mut offset = 0;
            for face in model.surface.faces() {
                for (corner, &vertex) in face.iter().enumerate() {
                    stages.points[vertex] =
                        Vec3::from_array(model.mesh.vertices[offset + corner].position);
                }
                offset += face.len() + 1;
            }
            stages
                .visible
                .write_all(bytemuck::cast_slice(&stages.points))
                .map_err(|e| e.to_string())?;
        }
        let upload = render::upload(&self.viewer.renderer, &model.mesh.vertices, true);
        self.write_pose(&stage, pose, ms, values, solver, revision, Some(upload))?;
        Ok(true)
    }

    fn pose_metrics(model: &Model, support: &[Vec3], positions: &[Vec3]) -> serde_json::Value {
        let input = model
            .leg_contact
            .contact_quality(&model.surface, &model.surface.rest, support);
        let output =
            model
                .leg_contact
                .contact_quality(&model.surface, &model.surface.rest, positions);
        json!({
            "vertices": model.surface.rest.len(), "triangles": model.surface.body_faces.len(), "bones":model.rig.joint_ids.len(),
            "input": {"crossings": input.crossings, "depth": input.signed_depth, "edge": edges(&model.leg_contact,&model.surface,support)},
            "output": {"crossings": output.crossings, "depth": output.signed_depth, "edge": edges(&model.leg_contact,&model.surface,positions)},
        })
    }

    fn write_pose(
        &mut self,
        stage: &str,
        pose: Vec3,
        ms: f64,
        mut metrics: serde_json::Value,
        solver: serde_json::Value,
        revision: serde_json::Value,
        upload: Option<render::Upload>,
    ) -> Result<(), String> {
        metrics["frame"] = json!(self.pose_index);
        metrics["stage"] = json!(stage);
        metrics["pose"] = json!(pose.to_array());
        if let Some(right_pose) = self.right_arm_pose {
            metrics["right_pose"] = json!(right_pose.to_array());
        }
        metrics["ms"] = json!(ms);
        metrics["solver"] = solver;
        metrics["revision"] = revision;
        metrics["ui_pending_tick_ms"] = json!(self.pending_updates);
        metrics["upload"] = json!(upload);
        writeln!(self.log, "{metrics}").map_err(|e| e.to_string())?;
        self.shots = if self.pose_index == 25
            || self.pose_index == 36
            || (self.axis_sweep && stage == "KTF-001")
        {
            vec![
                "front", "rear", "side", "angle45", "contact", "fold", "grid",
            ]
        } else {
            vec!["front"]
        };
        if self.viewer.skinning_audit && (self.pose_index == 0 || stage == "KTF-001") {
            self.shots.push("weights");
            self.shots.push("axes");
        }
        if !self.viewer.geometric_bones.is_empty() && matches!(self.pose_index, 0 | 34 | 80) {
            self.shots.push("support-rear");
            self.shots.push("support-front");
        }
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
        if self.shots.is_empty() && !self.next_pose()? {
            if self.close_during == Some(self.pose_index)
                && self.waiting
                && !self.pending_updates.is_empty()
            {
                fs::write(
                    self.output.join("shutdown.json"),
                    json!({
                        "pending_pose": self.pose_index,
                        "wait_ticks_ms": self.pending_updates,
                    })
                    .to_string(),
                )
                .map_err(|e| e.to_string())?;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                return Ok(());
            }
            eframe::App::update(&mut self.viewer, ctx, frame);
            ctx.request_repaint_after(Duration::from_millis(16));
            return Ok(());
        }
        let shot = self.shots.pop().unwrap();
        let model = self.viewer.model.as_ref().unwrap();
        let mut camera = Camera::for_body();
        camera.target.y = 0.65;
        camera.zoom(320.);
        let (yaw, pitch) = match shot {
            "rear" => (std::f32::consts::PI, 0.05),
            "support-rear" | "support-front" => {
                camera.target.y = 1.1;
                camera.zoom(240.);
                (if shot == "support-rear" { std::f32::consts::PI } else { 0. }, 0.05)
            }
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
        self.viewer.show_joint_weights = shot == "weights";
        let supports = matches!(shot, "support-rear" | "support-front");
        self.viewer.skeleton.axes = shot == "axes";
        self.viewer.skeleton.ordinary = self.viewer.skeleton.axes || supports;
        self.viewer.skeleton.polygonal = supports;
        self.viewer.skeleton.isolate = self.viewer.skeleton.axes;
        self.viewer.polygon_layout = None;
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

pub(crate) fn run(
    model: PathBuf,
    output: PathBuf,
    skinning_only: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if !skinning_only && !crate::ipc_contact::enabled() {
        return Err("Set KTF_IPC_NATIVE or KTF_IPC_PYTHON for the IPC audit".into());
    }
    fs::create_dir(&output)?;
    let log = fs::File::create(output.join("metrics.jsonl"))?;
    let views = fs::File::create(output.join("views.jsonl"))?;
    let capture_stages = !skinning_only && std::env::var_os("KTF_AUDIT_SHELL_STAGES").is_some();
    let activity = capture_stages || std::env::var_os("KTF_AUDIT_ACTIVITY").is_some();
    let bimanual = std::env::var_os("KTF_AUDIT_BIMANUAL").is_some();
    let axis_sweep = skinning_only && std::env::var_os("KTF_AUDIT_AXIS_SWEEP").is_some();
    let diagnostic_capture = skinning_only && std::env::var_os("KAF_SKELETON_DIAGNOSTICS").is_some();
    let wrapped_arc = skinning_only && std::env::var_os("KAF_AUDIT_WRAPPED_ARC").is_some();
    let mut audit_poses = if wrapped_arc {
        [0., 90., 150., 175., 179., 180., -179., -175., -150., -90., 0.]
            .into_iter().map(|angle| ("wrap Y".into(), Vec3::Y * angle)).collect()
    } else if axis_sweep { axis_poses() } else { poses() };
    if let Ok(value) = std::env::var("KTF_AUDIT_SINGLE_POSE") {
        let index = value.parse::<usize>()?;
        let selected = audit_poses
            .get(index)
            .ok_or("Invalid single audit pose")?
            .clone();
        audit_poses = vec![selected];
    }
    let close_during = std::env::var("KTF_AUDIT_CLOSE_DURING")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?;
    if close_during.is_some_and(|index| index >= audit_poses.len()) {
        return Err("Invalid audit pose for shutdown".into());
    }
    let coordinates = if skinning_only || activity || std::env::var_os("KTF_AUDIT_COORDS").is_some()
    {
        Some(fs::File::create(output.join("positions.f32"))?)
    } else {
        None
    };
    let error = std::sync::Arc::new(std::sync::Mutex::new(None));
    let shared_error = error.clone();
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: render::DEPTH_BITS,
        viewport: egui::ViewportBuilder::default().with_inner_size([1200., 800.]),
        ..Default::default()
    };
    eframe::run_native(
        if skinning_only {
            "KTF · Skinning audit"
        } else {
            "KTF · IPC audit"
        },
        options,
        Box::new(move |cc| {
            let mut viewer = Viewer::new_with_skinning_audit(cc, &model, skinning_only);
            viewer.audit_drives_core = true;
            if skinning_only {
                let model = viewer.model.as_mut().ok_or_else(|| viewer.error.clone())?;
                if let Ok(method) = std::env::var("KTF_AUDIT_SKINNING_METHOD") {
                    model.rig.preserve_volume = match method.as_str() {
                        "lbs" => false,
                        "dqs" => true,
                        _ => return Err("KTF_AUDIT_SKINNING_METHOD accepts lbs or dqs".into()),
                    };
                }
                let mut rig = model.rig.skinning_audit();
                rig["audit_shoulder"] = json!(model.arms[0]);
                serde_json::to_writer(fs::File::create(output.join("rig.json"))?, &rig)?;
                fs::write(
                    output.join("rest.f32"),
                    bytemuck::cast_slice(&model.surface.rest),
                )?;
                let faces: Vec<_> = model
                    .surface
                    .body_faces
                    .iter()
                    .filter_map(|face| match &**face {
                        [a, b, c] => Some([*a as u32, *b as u32, *c as u32]),
                        _ => None,
                    })
                    .collect();
                fs::write(output.join("faces.u32"), bytemuck::cast_slice(&faces))?;
                if std::env::var_os("KAF_GEOMETRIC_BONES").is_some() {
                    if viewer.geometric_bones.is_empty() {
                        return Err(format!("No shoulder mesh-bone supports: {}", viewer.error).into());
                    }
                    serde_json::to_writer(fs::File::create(output.join("bone-supports.json"))?,
                        &viewer.geometric_bones)?;
                    if std::env::var_os("KAF_SCAPULA_PROFILE").is_none() {
                        serde_json::to_writer_pretty(fs::File::create(output.join("scapula-profile.json"))?,
                            &crate::geometric_bones::Profile::scapula())?;
                    }
                    if std::env::var_os("KAF_CLAVICLE_PROFILE").is_none() {
                        serde_json::to_writer_pretty(fs::File::create(output.join("clavicle-profile.json"))?,
                            &crate::geometric_bones::Profile::clavicle())?;
                    }
                }
            }
            let stages = if capture_stages {
                if viewer.core.is_none() {
                    return Err("Shell stage audit requires Core".into());
                }
                let model = viewer.model.as_ref().ok_or_else(|| viewer.error.clone())?;
                serde_json::to_writer(
                    fs::File::create(output.join("shell-regions.json"))?,
                    &json!({
                        "joint": model.rig.dominant_joint_labels(),
                        "chest_faces": model.leg_contact.chest_faces,
                        "limb_faces": model.leg_contact.triangles,
                    }),
                )?;
                Some(StageCapture {
                    skinning: fs::File::create(output.join("skinning.f32"))?,
                    visible: fs::File::create(output.join("visible.f32"))?,
                    points: Vec::new(),
                })
            } else {
                None
            };
            let activity = if activity {
                let model = viewer.model.as_ref().ok_or_else(|| viewer.error.clone())?;
                fs::write(
                    output.join("rest.f32"),
                    bytemuck::cast_slice(&model.surface.rest),
                )?;
                let edges: Vec<_> = model
                    .surface
                    .faces()
                    .flat_map(|face| {
                        face.iter()
                            .zip(face.iter().cycle().skip(1))
                            .map(|(&a, &b)| [a as u32, b as u32])
                    })
                    .collect();
                fs::write(output.join("edges.u32"), bytemuck::cast_slice(&edges))?;
                let triangles: Vec<_> = model
                    .surface
                    .body_faces
                    .iter()
                    .filter_map(|face| match &**face {
                        [a, b, c] => Some([*a as u32, *b as u32, *c as u32]),
                        _ => None,
                    })
                    .collect();
                fs::write(output.join("faces.u32"), bytemuck::cast_slice(&triangles))?;
                let contact_edges: Vec<_> = model
                    .leg_contact
                    .contact_edges
                    .iter()
                    .map(|&[a, b]| [a as u32, b as u32])
                    .collect();
                fs::write(
                    output.join("contact-edges.u32"),
                    bytemuck::cast_slice(&contact_edges),
                )?;
                Some(fs::File::create(output.join("support.f32"))?)
            } else {
                None
            };
            let diagnostics = if diagnostic_capture {
                let model = viewer.model.as_ref().ok_or_else(|| viewer.error.clone())?;
                Some((crate::skeleton_diagnostics::SurfaceDiagnostics::new(
                    &model.surface, model.rig.dominant_joint_labels()),
                    std::io::BufWriter::new(fs::File::create(output.join("skeleton-diagnostics.jsonl"))?)))
            } else { None };
            Ok(Box::new(Audit {
                viewer,
                output,
                log,
                views,
                coordinates,
                activity,
                stages,
                right_arm_pose: None,
                bimanual,
                axis_sweep: axis_sweep || wrapped_arc,
                skinned: Vec::new(),
                diagnostics,
                close_during,
                poses: audit_poses,
                pose_index: 0,
                warm_done: false,
                waiting: false,
                last_pending_update: None,
                pending_updates: Vec::new(),
                shots: Vec::new(),
                pending: None,
                error: shared_error,
            }))
        }),
    )?;
    let outcome = error.lock().unwrap().take();
    outcome.map_or(Ok(()), |e| Err(e.into()))
}
