mod app;
mod body_mesh;
mod bone_lab;
mod camera;
#[cfg(test)]
mod contact_profile;
mod core;
mod data;
mod dynamic_normals;
mod g2_gpu;
mod geometric_bones;
mod imported_rig;
mod ipc_contact;
mod ipc_native;
mod microstructure;
mod model_view;
mod motion;
mod physics;
mod render;
mod rig;
mod sculpt;
mod skin_optics;
mod skeleton_diagnostics;
mod shoulder_girdle;
mod strain;
mod surface_snap;
mod tissue_solver;
mod video_study;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let result = run();
    let shutdown = core::finish_workers();
    result?;
    Ok(shutdown?)
}

fn default_import_model() -> std::path::PathBuf {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    root.ancestors()
        .map(|parent| parent.join("женские тела/жт скелет KTF.glb"))
        .find(|path| path.is_file())
        .unwrap_or_else(|| root.join("assets/motion-sample.glb"))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1).peekable();
    if args.next_if(|arg| arg == "--editor-launch-check").is_some() {
        let expected = args.next().ok_or("Usage: ktf --editor-launch-check COMMIT [MODEL]")?;
        if expected.to_str().is_none_or(|commit| Some(commit) != option_env!("KTF_EDITOR_BUILD_COMMIT")) {
            return Err("The editor was built for a different Git commit".into());
        }
        let path = args.next().map_or_else(default_import_model, std::path::PathBuf::from);
        if args.next().is_some() {
            return Err("Usage: ktf --editor-launch-check COMMIT [MODEL]".into());
        }
        let (rig, surface) = imported_rig::ImportedRig::load(&path)?;
        if rig.joint_ids.is_empty() || surface.body_faces.is_empty() {
            return Err("The editor verification model has no rig or surface".into());
        }
        println!("KAF editor {} verified", expected.to_string_lossy());
        return Ok(());
    }
    if let Some(mode) = args.next_if(|arg| arg == "--bone-lab" || arg == "--bone-lab-audit" || arg == "--bone-lab-v3-audit") {
        let data = if mode != "--bone-lab" {
            let path = std::path::PathBuf::from(args.next().ok_or("Bone Lab audit requires NEW_DIRECTORY")?);
            std::fs::create_dir(&path)?;
            Some(path)
        } else { None };
        if args.next().is_some() { return Err("Usage: ktf --bone-lab | --bone-lab-audit NEW_DIRECTORY | --bone-lab-v3-audit NEW_DIRECTORY".into()); }
        return bone_lab::run(data, mode == "--bone-lab-v3-audit");
    }
    if args.next_if(|arg| arg == "--g2-aabb").is_some() {
        let usage = "Usage: ktf --g2-aabb POSITIONS_F32 VERTICES OUTPUT_JSON";
        let source = args.next().ok_or(usage)?;
        let vertices = args
            .next()
            .and_then(|x| x.to_str()?.parse().ok())
            .ok_or(usage)?;
        let output = args.next().ok_or(usage)?;
        if args.next().is_some() {
            return Err(usage.into());
        }
        return g2_gpu::run(source.as_ref(), vertices, output.as_ref());
    }
    if args.next_if(|arg| arg == "--editor-audit").is_some() {
        let usage = "Usage: ktf --editor-audit MODEL OUTPUT_DIRECTORY";
        let model = args.next().ok_or(usage)?;
        let output = args.next().ok_or(usage)?;
        if args.next().is_some() {
            return Err(usage.into());
        }
        return app::audit::run(model.into(), output.into());
    }
    if let Some(mode) = args.next_if(|arg| arg == "--ipc-audit" || arg == "--skinning-audit") {
        let usage = "Usage: ktf (--ipc-audit | --skinning-audit) MODEL OUTPUT_DIRECTORY";
        let model = args.next().ok_or(usage)?;
        let output = args.next().ok_or(usage)?;
        if args.next().is_some() {
            return Err(usage.into());
        }
        return model_view::audit::run(model.into(), output.into(), mode == "--skinning-audit");
    }
    if args.next_if(|arg| arg == "--physics-probe").is_some() {
        if args.next().is_some() {
            return Err("Usage: ktf --physics-probe".into());
        }
        let started = std::time::Instant::now();
        let (volume, penetration, expansion) = tissue_solver::press_probe()?;
        let press_ms = started.elapsed().as_secs_f64() * 1000.0;
        let (core_volume, core_penetration) = tissue_solver::rigid_core_probe()?;
        let shell = tissue_solver::shell_probe()?;
        let (impact, unconstrained, solved) = tissue_solver::swept_contact_probe()?;
        println!("swept_contact: impact_step_fraction={impact:.6}, predicted_distance_m={unconstrained:.6}, solved_distance_m={solved:.6}");
        let (edge_pairs, edge_before, edge_after) = tissue_solver::edge_contact_probe()?;
        println!("edge_contact: active_pairs={edge_pairs}, initial_clearance_deficit_m={edge_before:.6}, final_clearance_deficit_m={edge_after:.6}");
        let (self_contacts, self_before, self_after) = tissue_solver::self_contact_probe()?;
        println!("self_contact: active_pairs={self_contacts}, initial_clearance_deficit_m={self_before:.6}, final_clearance_deficit_m={self_after:.6}");
        let (free, friction, friction_volume, friction_gap, energy) =
            tissue_solver::friction_probe()?;
        println!("friction: free_relative_slip_m={free:.6}, mu_0_5_relative_slip_m={friction:.6}, max_volume_error={friction_volume:.6}, max_clearance_deficit_m={friction_gap:.6}, dissipated_energy_j={energy:.6}");
        let (pair_volume, pair_gap, pair_travel) = tissue_solver::soft_contact_probe()?;
        println!("automatic_shell_contact: steps=120, dt=1/120 s, iterations=48, max_volume_error={pair_volume:.6}, max_clearance_deficit_m={pair_gap:.6}, lateral_travel_m={pair_travel:.6}");
        println!("shell: steps=150, dt=1/120 s, iterations=36, max_volume_error={:.6}, max_node_penetration_m={:.6}, max_attachment_error_m={:.6}, max_skin_travel_m={:.6}",shell.volume_error,shell.node_penetration_m,shell.attachment_error_m,shell.shell_travel_m);
        println!("rigid_core_max_volume_error={core_volume:.6}, rigid_core_node_penetration_m={core_penetration:.6}, press_elapsed_ms={press_ms:.3}");
        println!("steps=120, dt=1/120 s, iterations=24, max_volume_error={volume:.6}, penetration_m={penetration:.6}, mean_lateral_growth_m={expansion:.6}");
        return Ok(());
    }
    let default_model = default_import_model();
    let mut initial_model = args.peek().is_none().then(|| default_model.clone());
    let mut initial_study = None;
    let mut editor = false;
    let mut bone_edit = false;
    let mut legacy_viewer = false;
    let mut project = None;
    if args.next_if(|arg| arg == "--prepare-video-study").is_some() {
        let usage = "Usage: ktf --prepare-video-study VIDEO FIRST_FRAME LAST_FRAME";
        let source = args.next().ok_or(usage)?;
        let first = args
            .next()
            .and_then(|v| v.to_str()?.parse().ok())
            .ok_or(usage)?;
        let last = args
            .next()
            .and_then(|v| v.to_str()?.parse().ok())
            .ok_or(usage)?;
        if args.next().is_some() {
            return Err(usage.into());
        }
        let case = video_study::prepare_cli(std::path::Path::new(&source), first, last)?;
        println!("{}", case.display());
        return Ok(());
    }
    while let Some(command) = args.next() {
        if command == "--editor" {
            editor = true;
            continue;
        }
        if command == "--legacy-viewer" {
            legacy_viewer = true;
            continue;
        }
        if command == "--rigged-demo" {
            initial_model = Some(default_model.clone());
            continue;
        }
        let path = args
            .next()
            .ok_or("Usage: ktf [--rigged-demo | --import FILE] [--video-study STUDY_JSON] or ktf --strain-report DIRECTORY")?;

        if command == "--strain-report" {
            strain::write_report(std::path::Path::new(&path))?;
            println!("Wrote joint-strain-summary.csv and joint-strain-field.csv");
            return Ok(());
        }
        if command == "--video-study" {
            initial_study = Some(std::path::PathBuf::from(path));
            continue;
        }
        if command == "--project" {
            project = Some(std::path::PathBuf::from(path));
            continue;
        }
        if command != "--import" && command != "--bone-edit" {
            return Err("Usage: ktf [--rigged-demo | --import FILE | --bone-edit FILE] [--video-study STUDY_JSON] or ktf --strain-report DIRECTORY".into());
        }
        bone_edit |= command == "--bone-edit";
        initial_model = Some(std::path::PathBuf::from(path));
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: render::DEPTH_BITS,
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1120.0, 760.0])
            .with_min_inner_size([720.0, 480.0]),
        ..Default::default()
    };
    Ok(eframe::run_native(
        "KTF — Kinetic Tissue Framework",
        options,
        Box::new(move |cc| {
            if initial_study.is_none() && !editor {
                let model = initial_model.as_deref().unwrap_or(&default_model);
                let viewer = if let Some(path) = project.as_deref() {
                    model_view::Viewer::new_project(cc, path)
                } else if bone_edit {
                    model_view::Viewer::new_bone_edit(cc, model)
                } else if legacy_viewer {
                    model_view::Viewer::new_legacy(cc, model)
                } else {
                    model_view::Viewer::new(cc, model)
                };
                return Ok(Box::new(viewer) as Box<dyn eframe::App>);
            }
            let mut editor = app::Editor::new(cc);
            if let Some(path) = initial_model {
                editor.open_startup_model(&path)?;
                cc.egui_ctx
                    .send_viewport_cmd(eframe::egui::ViewportCommand::Title(format!(
                        "KTF — {}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    )));
            }
            if let Some(path) = initial_study {
                editor.open_video_study(&path);
            }
            Ok(Box::new(editor))
        }),
    )?)
}
