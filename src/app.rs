use eframe::egui::{self, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use glam::{Vec2 as Vec2f, Vec3};

use crate::{
    body_mesh::BodyMesh,
    camera::{plane_intersection, Camera},
    data::Surface,
    dynamic_normals::DynamicNormals,
    imported_rig::{ImportedRig, Retarget},
    microstructure::{MicroMesh, Vertex},
    motion::{library_clips, Layers, Motion, MusclePair, Source, TissueHistory, FPS, ROLES},
    physics::{Grab, Simulation, STEP},
    render,
    rig::{Pose, ELBOW_MAX, KNEE_MAX},
    sculpt::{blend_drivers, Brush, Sculpt, Stroke as SculptStroke},
    skin_optics::estimate_thickness,
    strain::StrainView,
};

type Scene = (Simulation, ViewMesh, Camera, Sculpt);
type ImportResult = Result<(ImportedRig, Surface), String>;

struct MotionTest {
    enabled: bool,
    source: Source,
    playing: bool,
    looping: bool,
    speed: f32,
    target: u32,
    frame: Option<u32>,
    accumulated: f64,
    layers: Layers,
    reference_view: bool,
    reference: Vec<Vec3>,
    soft_tissue: TissueHistory,
    muscles: [MusclePair; 4],
    firmness: Vec<f32>,
    bend_zones: Vec<f32>,
    settings: Option<[u32; 6]>,
    cpu_ms: [f64; 5],
    rms: f32,
    peak: f32,
    contact: Option<crate::model_view::BodyContact>,
}

impl Default for MotionTest {
    fn default() -> Self {
        Self {
            enabled: false,
            source: Source::Library(0),
            playing: false,
            looping: true,
            speed: 1.0,
            target: 0,
            frame: None,
            accumulated: 0.0,
            layers: Layers::default(),
            reference_view: false,
            reference: Vec::new(),
            soft_tissue: TissueHistory::default(),
            muscles: Default::default(),
            firmness: Vec::new(),
            bend_zones: Vec::new(),
            settings: None,
            cpu_ms: [0.0; 5],
            rms: 0.0,
            peak: 0.0,
            contact: None,
        }
    }
}

impl MotionTest {
    fn frame_count(&self, rig: &ImportedRig) -> u32 {
        match self.source {
            Source::Preset(motion) => motion.frames(),
            Source::Library(i) => library_clips()[i].last_frame(),
            Source::File(i) => (rig.clips[i].duration * FPS as f32).ceil().max(1.0) as u32,
        }
    }

    fn seek(&mut self, frame: u32) {
        self.target = frame;
        self.playing = false;
        self.accumulated = 0.0;
    }

    fn tick(&mut self, elapsed: f32, end: u32) {
        if !self.playing || self.frame != Some(self.target) || !elapsed.is_finite() {
            return;
        }
        self.accumulated += f64::from(elapsed.clamp(0.0, 0.08) * self.speed) * f64::from(FPS);
        let advance = self.accumulated.floor().min(4.0) as u32;
        self.accumulated -= f64::from(advance);
        if self.target == end && advance > 0 {
            if self.looping {
                self.target = 0;
                self.frame = None;
            } else {
                self.playing = false;
            }
        } else {
            self.target = self.target.saturating_add(advance).min(end);
        }
    }

    fn physics_frame(
        &mut self,
        rig: &mut ImportedRig,
        map: &Retarget,
        sim: &mut Simulation,
        frame: u32,
    ) -> bool {
        let restarting = self.frame.is_none();
        if restarting {
            self.soft_tissue.reset();
            self.muscles = Default::default();
            self.contact = None;
        }
        let start = std::time::Instant::now();
        let mut support = match self.source {
            Source::Preset(motion) => {
                let pose = motion.sample(frame);
                rig.evaluate_motion(None, 0.0, &[], Some((map, &pose)))
            }
            Source::Library(i) => {
                let pose = library_clips()[i].sample(frame);
                rig.evaluate_motion(None, 0.0, &[], Some((map, pose)))
            }
            Source::File(index) => {
                let time = (frame as f32 / FPS as f32).min(rig.clips[index].duration);
                rig.evaluate(Some(index), time, &[])
            }
        };
        if let Source::Library(i) = self.source {
            if let Some(clearance) = library_clips()[i].ground_clearance(frame) {
                rig.align_library_floor(map, &mut support, &sim.surface.rest, clearance);
            }
        }
        self.cpu_ms[0] = start.elapsed().as_secs_f64() * 1000.0;
        let start = std::time::Instant::now();
        self.reference.clone_from(&support);
        rig.animation_fold_zones(map, &support, &mut self.bend_zones);
        self.firmness.resize(support.len(), 0.0);
        self.firmness.fill(0.0);
        if self.layers.muscle {
            rig.deform_test_muscles(map, &mut support, &mut self.muscles, &mut self.firmness);
        }
        sim.set_imported_firmness(&self.firmness);
        self.cpu_ms[1] = start.elapsed().as_secs_f64() * 1000.0;
        let start = std::time::Instant::now();
        if self.layers.soft {
            self.soft_tissue.follow(&mut support, &self.bend_zones);
        }
        self.cpu_ms[2] = start.elapsed().as_secs_f64() * 1000.0;
        let start = std::time::Instant::now();
        if self.layers.skin {
            let contact = self
                .contact
                .get_or_insert_with(|| crate::model_view::BodyContact::new(rig, &sim.surface));
            contact.advance_imported(&sim.surface, &mut support, true);
        }
        let valid = if restarting || !self.layers.skin {
            let valid = sim.set_imported_support(support);
            sim.reset();
            valid
        } else {
            let valid = sim.set_animated_support(support, &self.bend_zones);
            if valid {
                for _ in 0..(240 / FPS) {
                    sim.step(None);
                }
            }
            valid
        };
        self.cpu_ms[3] = start.elapsed().as_secs_f64() * 1000.0;
        if valid {
            self.frame = Some(frame);
            let (sum, peak) = sim.positions.iter().zip(&self.reference).fold(
                (0.0_f64, 0.0_f32),
                |(sum, peak), (a, b)| {
                    let d = a.distance_squared(*b);
                    (sum + f64::from(d), peak.max(d))
                },
            );
            self.rms = (sum / sim.positions.len().max(1) as f64).sqrt() as f32;
            self.peak = peak.sqrt();
        }
        valid
    }
}

struct ImportedActor {
    rig: ImportedRig,
    retarget: Retarget,
    test: MotionTest,
    contact: Option<crate::model_view::BodyContact>,
    previous_frame: Option<(Option<usize>, f32)>,
    manual_bend_zones: Vec<f32>,
    offsets: Vec<Vec3>,
    joint: Option<usize>,
    clip: Option<usize>,
    time: f32,
    playing: bool,
    pose_dirty: bool,
}

impl ImportedActor {
    fn new(rig: ImportedRig) -> Self {
        let joint = rig.joint_ids.first().copied();
        Self {
            offsets: vec![Vec3::ZERO; rig.node_count()],
            retarget: rig.retarget(),
            test: MotionTest::default(),
            contact: None,
            previous_frame: None,
            manual_bend_zones: Vec::new(),
            rig,
            joint,
            clip: None,
            time: 0.0,
            playing: false,
            pose_dirty: true,
        }
    }

    fn evaluate_support(&mut self, surface: &Surface) -> Vec<Vec3> {
        let mut support = self.rig.evaluate(self.clip, self.time, &self.offsets);
        if self.previous_frame.is_some_and(|(clip, time)| {
            clip != self.clip || self.time < time || self.time - time > 0.055
        }) {
            self.contact = None;
        }
        let contact = self
            .contact
            .get_or_insert_with(|| crate::model_view::BodyContact::new(&self.rig, surface));
        let moving = self.clip.is_some() || self.offsets.iter().any(|&offset| offset != Vec3::ZERO);
        contact.advance_imported(surface, &mut support, moving);
        self.previous_frame = Some((self.clip, self.time));
        self.rig
            .animation_fold_zones(&self.retarget, &support, &mut self.manual_bend_zones);
        support
    }
}

const ACCENT: Color32 = Color32::from_rgb(238, 152, 117);
const DIM: Color32 = Color32::from_rgb(151, 162, 176);
const PANEL: Color32 = Color32::from_rgb(24, 28, 35);
const VIEW: Color32 = Color32::from_rgb(16, 19, 26);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Grab,
    Pinch,
    Paint,
    Erase,
}

impl Tool {
    fn uses_grab(self) -> bool {
        matches!(self, Self::Grab | Self::Pinch)
    }
}

enum DisplayMesh {
    Patch(MicroMesh),
    Body(BodyMesh),
}

#[derive(Clone, Copy)]
struct DsnControls {
    enabled: bool,
    elasticity: f32,
}

struct ViewMesh {
    display: DisplayMesh,
    dsn: DynamicNormals,
    strain_values: Vec<f32>,
    thickness: Vec<f32>,
    optical_samples: Vec<Vec3>,
}

impl ViewMesh {
    fn new(sim: &Simulation) -> Self {
        let display = if sim.surface.is_body() {
            let mut body = BodyMesh::new(&sim.surface, &sim.mask);
            if sim.uses_demo_anatomy() {
                body.enable_demo_uv(&sim.surface);
            }
            DisplayMesh::Body(body)
        } else {
            DisplayMesh::Patch(MicroMesh::new(&sim.surface))
        };
        let mut mesh = Self {
            display,
            dsn: DynamicNormals::new(&sim.surface),
            strain_values: Vec::with_capacity(sim.positions.len()),
            thickness: estimate_thickness(&sim.surface),
            optical_samples: Vec::with_capacity(sim.positions.len()),
        };
        mesh.apply_dsn(&sim.surface);
        mesh.apply_body_optics(sim);
        mesh
    }

    fn buffers(&self) -> (&[Vertex], &[u32]) {
        match &self.display {
            DisplayMesh::Patch(mesh) => (&mesh.vertices, &mesh.indices),
            DisplayMesh::Body(mesh) => (&mesh.vertices, &mesh.indices),
        }
    }

    fn apply_dsn(&mut self, surface: &Surface) {
        let samples = &self.dsn.samples;
        match &mut self.display {
            DisplayMesh::Patch(mesh) => mesh.apply_dsn(surface, samples),
            DisplayMesh::Body(mesh) => mesh.apply_dsn(surface, samples),
        }
    }

    fn apply_body_optics(&mut self, sim: &Simulation) {
        let DisplayMesh::Body(mesh) = &mut self.display else {
            return;
        };
        self.optical_samples.clear();
        self.optical_samples.extend(
            self.thickness
                .iter()
                .zip(
                    sim.skin_support()
                        .iter()
                        .zip(sim.skin_support_normals().iter().zip(&sim.positions)),
                )
                .map(|(&thickness, (&support, (&normal, &position)))| {
                    let delta = position - support;
                    Vec3::new(thickness, delta.dot(normal).max(0.0), delta.length())
                }),
        );
        mesh.apply_optics(&sim.surface, &self.optical_samples);
    }

    fn update(
        &mut self,
        sim: &Simulation,
        base: &[Vec3],
        relief: bool,
        show_mobility: bool,
        controls: DsnControls,
        fold_zones: Option<&[f32]>,
        strain: StrainView,
        scattering: bool,
        elapsed: Option<f32>,
        dirty: bool,
    ) -> bool {
        if dirty {
            if strain.enabled() || (elapsed.is_some() && (controls.enabled || scattering)) {
                self.dsn.measure(
                    &sim.surface,
                    &sim.positions,
                    &sim.material,
                    &sim.mask,
                    controls.elasticity,
                );
                if let Some(zones) = fold_zones {
                    self.dsn.restrict_animated_folds(zones);
                }
            }
            if strain.enabled() {
                self.strain_values.clear();
                self.strain_values.extend(
                    self.dsn
                        .principal_strains()
                        .map(|value| strain.encode(value)),
                );
            }
            match &mut self.display {
                DisplayMesh::Patch(mesh) => {
                    mesh.update(&sim.surface, base, relief);
                    if strain.enabled() {
                        mesh.apply_strain(&sim.surface, &self.strain_values);
                    }
                }
                DisplayMesh::Body(mesh) => {
                    let overlay = if strain.enabled() {
                        &self.strain_values
                    } else {
                        sim.overlay_values(show_mobility)
                    };
                    mesh.update(&sim.surface, base, overlay, relief);
                }
            }
            self.apply_body_optics(sim);
        }
        if !controls.enabled && !scattering {
            return dirty;
        }
        let filtered = elapsed.is_some_and(|elapsed| {
            elapsed > 0.0
                && (dirty || self.dsn.pending)
                && self.dsn.advance(&sim.material, &sim.mask, elapsed)
        });
        if dirty || filtered {
            self.apply_dsn(&sim.surface);
        }
        dirty || filtered
    }
}

struct Drag {
    grab: Grab,
    plane: Vec3,
    normal: Vec3,
    depth: f32,
}

pub struct Editor {
    sculpt: Sculpt,
    sculpt_preview: Option<(Source, u32, Vec<Vec3>)>,
    stroke_surface: Option<Vec<Vec3>>,
    smooth_baseline: Vec<Vec3>,
    video_study: crate::video_study::VideoStudy,
    simulation: Simulation,
    mesh: ViewMesh,
    standby: Option<Scene>,
    import_return: Option<Scene>,
    imported: Option<ImportedActor>,
    import_path: String,
    import_error: Option<String>,
    pending_import: Option<std::sync::mpsc::Receiver<ImportResult>>,
    renderer: eframe::egui_wgpu::RenderState,
    tool: Tool,
    brush_radius: f32,
    grab_radius: f32,
    pose: Pose,
    show_rig: bool,
    show_mask: bool,
    show_mobility: bool,
    painting: bool,
    panning: bool,
    active: bool,
    camera: Camera,
    running: bool,
    relief: bool,
    normal_map: bool,
    dsn: DsnControls,
    lighting: render::SkinLighting,
    strain: StrainView,
    grid: bool,
    drag: Option<Drag>,
    orbiting: bool,
    accumulated: f32,
    fps: f32,
    dirty: bool,
}

impl Editor {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = PANEL;
        visuals.window_fill = PANEL;
        visuals.override_text_color = Some(Color32::from_rgb(225, 229, 235));
        visuals.selection.bg_fill = Color32::from_rgb(112, 63, 49);
        cc.egui_ctx.set_visuals(visuals);
        cc.egui_ctx.style_mut(|style| {
            style.spacing.button_padding = Vec2::new(14.0, 6.0);
            style.spacing.item_spacing = Vec2::new(8.0, 8.0);
        });
        let simulation = Simulation::new(Surface::body());
        let mesh = ViewMesh::new(&simulation);
        let (vertices, indices) = mesh.buffers();
        let renderer = cc.wgpu_render_state.clone().expect("wgpu renderer");
        render::init(&renderer, vertices, indices);
        Self {
            video_study: Default::default(),
            sculpt: Sculpt::default(),
            sculpt_preview: None,
            stroke_surface: None,
            smooth_baseline: Vec::new(),
            simulation,
            mesh,
            camera: Camera::for_body(),
            standby: None,
            import_return: None,
            imported: None,
            import_path: String::new(),
            import_error: None,
            pending_import: None,
            renderer,
            tool: Tool::Grab,
            brush_radius: 0.30,
            grab_radius: 0.27,
            pose: Pose::default(),
            show_rig: false,
            show_mask: false,
            show_mobility: false,
            painting: false,
            panning: false,
            active: false,
            running: true,
            relief: true,
            normal_map: true,
            dsn: DsnControls {
                enabled: true,
                elasticity: 1.0,
            },
            lighting: render::SkinLighting::default(),
            strain: StrainView::Off,
            grid: false,
            drag: None,
            orbiting: false,
            accumulated: 0.0,
            fps: 0.0,
            dirty: false,
        }
    }

    pub fn open_video_study(&mut self, path: &std::path::Path) {
        self.video_study.open_case(path);
    }

    fn geometry_panel(&mut self, ui: &mut egui::Ui) {
        if ui
            .toggle_value(&mut self.sculpt.enabled, "Edit geometry")
            .changed()
        {
            self.dirty = true;
            if self.sculpt.enabled {
                if self.sculpt.original.is_empty() {
                    let rig_space = self
                        .imported
                        .as_ref()
                        .map_or(0, |actor| actor.rig.sculpt_signature());
                    let key_channels = self.imported.as_ref().map_or_else(
                        || {
                            if self.simulation.uses_demo_anatomy() {
                                4
                            } else {
                                0
                            }
                        },
                        |actor| actor.rig.joint_ids.len(),
                    );
                    self.sculpt
                        .bind(&self.simulation.surface, rig_space, key_channels);
                }
                self.running = false;
                self.drag = None;
                self.painting = false;
                if let Some(actor) = &mut self.imported {
                    actor.playing = false;
                    actor.test.playing = false;
                    actor.test.reference_view = false;
                }
            } else {
                self.finish_sculpt(false);
            }
        }
        if !self.sculpt.enabled {
            return;
        }
        ui.add_enabled_ui(self.sculpt.stroke.is_none(), |ui| {
            ui.horizontal_wrapped(|ui| {
                for brush in Brush::ALL {
                    if self.sculpt.driver_brush && brush == Brush::Move {
                        continue;
                    }
                    let label = if self.sculpt.driver_brush && brush == Brush::Smooth {
                        "Erase relief"
                    } else {
                        brush.label()
                    };
                    ui.selectable_value(&mut self.sculpt.brush, brush, label);
                }
            });
            ui.add(egui::Slider::new(&mut self.sculpt.radius, 0.02..=0.65).text("Radius"));
            ui.add(egui::Slider::new(&mut self.sculpt.strength, 0.05..=1.0).text("Strength"));
            ui.small(if self.sculpt.brush == Brush::Move {
                "Drag the surface with the left mouse button."
            } else {
                "Paint on the surface with the left mouse button."
            });
            let supports_driver = self.imported.as_ref().map_or_else(
                || self.simulation.uses_demo_anatomy(),
                |actor| !actor.rig.joint_ids.is_empty(),
            );
            ui.add_enabled_ui(supports_driver, |ui| {
                if ui
                    .checkbox(&mut self.sculpt.driver_brush, "Driver-кисть")
                    .changed()
                    && self.sculpt.driver_brush
                    && self.sculpt.brush == Brush::Move
                {
                    self.sculpt.brush = Brush::Inflate;
                }
            });
            let mut changed = false;
            if self.sculpt.driver_brush || !self.sculpt.drivers.is_empty() {
                changed = ui
                    .add(
                        egui::Slider::new(&mut self.sculpt.driver_radius, 5.0..=90.0)
                            .suffix("°")
                            .text("Pose range"),
                    )
                    .changed();
                self.sculpt.dirty |= changed;
                ui.small(format!(
                    "{} pose keys · normal relief only",
                    self.sculpt.drivers.len()
                ));
            }
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(self.sculpt.can_undo(), egui::Button::new("Undo"))
                    .clicked()
                {
                    changed |= self.sculpt.undo();
                }
                if ui
                    .add_enabled(self.sculpt.can_redo(), egui::Button::new("Redo"))
                    .clicked()
                {
                    changed |= self.sculpt.redo();
                }
            });
            ui.text_edit_singleline(&mut self.sculpt.path)
                .on_hover_text("Geometry edits file path");
            ui.horizontal(|ui| {
                if ui.button("Save edits").clicked() {
                    self.sculpt.status = match self.sculpt.save() {
                        Ok(()) => {
                            self.sculpt.dirty = false;
                            "Edits saved.".into()
                        }
                        Err(error) => error,
                    };
                }
                if ui.button("Load edits").clicked() {
                    self.sculpt.status = match self.sculpt.load() {
                        Ok(loaded) => {
                            changed |= loaded;
                            self.sculpt.dirty = false;
                            "Edits loaded.".into()
                        }
                        Err(error) => error,
                    };
                }
            });
            if changed {
                self.rebuild_edited_surface();
            }
            if self.sculpt.dirty {
                ui.small("Unsaved geometry edits");
            }
            if !self.sculpt.status.is_empty() {
                ui.small(&self.sculpt.status);
            }
        });
        ui.separator();
    }

    fn finish_sculpt(&mut self, commit: bool) {
        let Some(stroke) = self.sculpt.stroke.take() else {
            return;
        };
        let Some(mut preview) = self.stroke_surface.take() else {
            return;
        };
        if commit && !self.sculpt.driver_brush {
            if let Some(actor) = self.imported.as_ref().filter(|actor| actor.test.enabled) {
                self.sculpt_preview = Some((actor.test.source, actor.test.target, preview.clone()));
            }
        }
        let deltas = stroke.finish(&mut preview, commit);
        self.smooth_baseline.clear();
        self.dirty = true;
        if deltas.is_empty() {
            self.sculpt_preview = None;
            return;
        }

        let local = if let Some(actor) = &self.imported {
            actor.rig.unpose_sculpt(&deltas)
        } else if self.simulation.uses_demo_anatomy() {
            self.pose
                .unpose_sculpt(&self.simulation.surface.rest, &deltas)
        } else {
            Some(deltas)
        };
        let Some(local) = local else {
            self.sculpt_preview = None;
            self.sculpt.status = "This pose compresses part of the brush area too much. Try a smaller radius or a shallower pose.".into();
            return;
        };
        if self.sculpt.driver_brush {
            let pose = self.imported.as_ref().map_or_else(
                || self.pose.driver_pose().to_vec(),
                |actor| actor.rig.driver_pose(),
            );
            self.sculpt.record_driver(pose, &local);
            self.sculpt.status = "Normal relief recorded for this pose.".into();
            if let Some(actor) = &mut self.imported {
                actor
                    .rig
                    .set_drivers(&self.sculpt.drivers, self.sculpt.driver_radius);
            }
            return;
        }
        let changes = local
            .into_iter()
            .map(|(index, delta)| (index, self.sculpt.offsets[index] + delta))
            .collect::<Vec<_>>();
        if self.sculpt.apply(changes) {
            self.sculpt.status.clear();
            self.rebuild_edited_surface();
        }
    }

    fn hold_edited_preview(&mut self) {
        if let Some(actor) = &self.imported {
            let test = &actor.test;
            if test.enabled && test.frame == Some(test.target) && !test.reference_view {
                self.sculpt_preview = Some((test.source, test.target, test.reference.clone()));
            }
        }
    }

    fn rebuild_edited_surface(&mut self) {
        if self.sculpt_preview.is_none() {
            self.hold_edited_preview();
        }
        let rest = if let Some(actor) = &mut self.imported {
            actor.rig.set_sculpt_offsets(&self.sculpt.offsets);
            actor.rig.set_drivers(&[], self.sculpt.driver_radius);
            let rest = actor.rig.evaluate(None, 0.0, &[]);
            actor
                .rig
                .set_drivers(&self.sculpt.drivers, self.sculpt.driver_radius);
            rest
        } else {
            self.sculpt
                .original
                .iter()
                .zip(&self.sculpt.offsets)
                .map(|(p, d)| *p + *d)
                .collect()
        };
        self.simulation.replace_rest(rest);
        self.mesh = ViewMesh::new(&self.simulation);
        if let Some(actor) = &mut self.imported {
            if let DisplayMesh::Body(body) = &mut self.mesh.display {
                body.set_imported_uv(&actor.rig.appearance.face_uv);
            }
            actor.test.frame = None;
            actor.pose_dirty = actor.test.enabled;
            if !actor.test.enabled {
                let support = actor.evaluate_support(&self.simulation.surface);
                self.simulation.set_imported_support(support);
            }
        } else if self.simulation.uses_demo_anatomy() {
            self.apply_demo_pose();
        }
        let (vertices, indices) = self.mesh.buffers();
        render::init(&self.renderer, vertices, indices);
        if let Some(actor) = &self.imported {
            render::set_imported_materials(&self.renderer, &actor.rig.appearance);
        }
        self.active = false;
        self.accumulated = 0.0;
        self.dirty = true;
    }

    fn apply_demo_pose(&mut self) {
        self.simulation.set_pose(self.pose);
    }

    fn normal_surface(&self, positions: &[Vec3]) -> Option<Vec<Vec3>> {
        if self.sculpt.drivers.is_empty() {
            return None;
        }

        let result = if let Some(actor) = &self.imported {
            positions
                .iter()
                .zip(&actor.rig.driver_normals)
                .map(|(p, d)| *p + *d)
                .collect()
        } else {
            let rest = &self.simulation.surface.rest;
            let mut offsets = vec![Vec3::ZERO; rest.len()];
            blend_drivers(
                &self.sculpt.drivers,
                self.sculpt.driver_radius,
                &self.pose.driver_pose(),
                &mut offsets,
            );
            let virtual_rest: Vec<_> = rest.iter().zip(offsets).map(|(p, d)| *p + d).collect();
            let posed = self.pose.positions(&virtual_rest);
            positions
                .iter()
                .zip(posed.iter().zip(self.simulation.skin_support()))
                .map(|(p, (v, b))| *p + (*v - *b))
                .collect()
        };
        Some(result)
    }

    fn base_surface<'a>(sim: &'a Simulation, actor: Option<&'a ImportedActor>) -> &'a [Vec3] {
        if let Some(actor) = actor
            .filter(|actor| actor.test.enabled && actor.test.reference.len() == sim.positions.len())
        {
            &actor.test.reference
        } else if sim.surface.is_body() {
            sim.skin_support()
        } else {
            &sim.positions
        }
    }

    fn unedited_surface(&self) -> Vec<Vec3> {
        let positions = Self::base_surface(&self.simulation, self.imported.as_ref());
        if let Some(actor) = &self.imported {
            let offsets = actor.rig.posed_offsets(&self.sculpt.offsets);
            positions.iter().zip(offsets).map(|(p, d)| *p - d).collect()
        } else if self.simulation.uses_demo_anatomy() {
            let original = self.pose.positions(&self.sculpt.original);
            positions
                .iter()
                .zip(original.iter().zip(self.simulation.skin_support()))
                .map(|(p, (o, b))| *p + (*o - *b))
                .collect()
        } else {
            positions
                .iter()
                .zip(&self.sculpt.offsets)
                .map(|(p, d)| *p - *d)
                .collect()
        }
    }

    fn reset(&mut self) {
        self.finish_sculpt(false);
        if let Some(actor) = self.imported.as_mut().filter(|actor| actor.test.enabled) {
            actor.test.seek(0);
            actor.test.frame = None;
        }
        self.simulation.reset();
        self.drag = None;
        self.accumulated = 0.0;
        self.active = false;
        self.dirty = true;
    }

    fn swap_scene(&mut self, (mut simulation, mut mesh, mut camera, mut sculpt): Scene) -> Scene {
        self.finish_sculpt(false);
        self.sculpt_preview = None;
        std::mem::swap(&mut self.sculpt, &mut sculpt);
        self.sculpt.enabled = false;
        std::mem::swap(&mut self.simulation, &mut simulation);
        std::mem::swap(&mut self.mesh, &mut mesh);
        std::mem::swap(&mut self.camera, &mut camera);
        let (vertices, indices) = self.mesh.buffers();
        render::init(&self.renderer, vertices, indices);
        self.tool = Tool::Grab;
        self.drag = None;
        self.painting = false;
        self.panning = false;
        self.orbiting = false;
        self.accumulated = 0.0;
        self.active = !self.simulation.is_settled();
        self.dirty = true;
        (simulation, mesh, camera, sculpt)
    }

    fn switch_model(&mut self) {
        if let Some(previous) = self.import_return.take() {
            self.imported = None;
            self.swap_scene(previous);
            return;
        }
        let previous = self.standby.take().unwrap_or_else(|| {
            let sim = Simulation::new(Surface::patch());
            let mesh = ViewMesh::new(&sim);
            (sim, mesh, Camera::default(), Sculpt::default())
        });
        self.standby = Some(self.swap_scene(previous));
    }

    pub fn open_startup_model(&mut self, path: &std::path::Path) -> Result<(), String> {
        let model =
            ImportedRig::load(path).map_err(|error| format!("{}: {error}", path.display()))?;
        self.finish_import(Ok(model), false);
        match self.import_error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub fn queue_import(&mut self, path: std::path::PathBuf, ctx: &egui::Context) {
        if self.pending_import.is_some() {
            return;
        }
        let (send, receiver) = std::sync::mpsc::channel();
        self.pending_import = Some(receiver);
        self.import_error = None;
        self.import_path = path.to_string_lossy().into_owned();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result =
                std::panic::catch_unwind(|| ImportedRig::load(&path)).unwrap_or_else(|_| {
                    Err("The source file contains unsupported or invalid data.".into())
                });
            let _ = send.send(result);
            ctx.request_repaint();
        });
    }

    fn poll_import(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .find_map(|file| file.path.clone())
        });
        if let Some(path) = dropped {
            self.queue_import(path, ctx);
        }
        if let Some(receiver) = &self.pending_import {
            match receiver.try_recv() {
                Ok(result) => {
                    self.pending_import = None;
                    self.finish_import(result, false);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.pending_import = None;
                    self.import_error = Some("Import worker stopped.".into());
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    fn finish_import(&mut self, result: ImportResult, test_sample: bool) {
        match result {
            Ok((rig, surface)) => {
                let max_buffer = self.renderer.device.limits().max_buffer_size;
                let faces = surface.body_faces.len() as u64;
                if faces * 4 * std::mem::size_of::<Vertex>() as u64 > max_buffer
                    || faces * 9 * std::mem::size_of::<u32>() as u64 > max_buffer
                {
                    self.import_error =
                        Some("The mesh exceeds the GPU viewport buffer limit.".into());
                    return;
                }
                let simulation = Simulation::imported(surface);
                let mut mesh = ViewMesh::new(&simulation);
                if let DisplayMesh::Body(body) = &mut mesh.display {
                    body.set_imported_uv(&rig.appearance.face_uv);
                }
                let previous =
                    self.swap_scene((simulation, mesh, Camera::for_body(), Sculpt::default()));
                if self.import_return.is_none() {
                    self.import_return = Some(previous);
                }
                render::set_imported_materials(&self.renderer, &rig.appearance);
                let mut actor = ImportedActor::new(rig);
                actor.test.enabled = test_sample;
                self.imported = Some(actor);
            }
            Err(error) => self.import_error = Some(error),
        }
    }

    fn import_panel(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Import model").show(ui, |ui| {
            ui.label("Drop a GLB, glTF or FBX file here, or paste its path.")
                .on_hover_text("The viewport uses exported PBR textures and factors. Blender shader graphs require baking or a glTF-compatible material.");
            if ui
                .add_enabled(
                    self.pending_import.is_none(),
                    egui::Button::new("Open rigged sample"),
                )
                .clicked()
            {
                self.import_error = None;
                self.finish_import(ImportedRig::motion_sample(), true);
            }
            let path = ui.add(
                egui::TextEdit::singleline(&mut self.import_path)
                    .hint_text("D:\\Models\\character.glb"),
            );
            let enter = path.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
            if ui
                .add_enabled(
                    self.pending_import.is_none() && !self.import_path.trim().is_empty(),
                    egui::Button::new("Load file"),
                )
                .clicked()
                || enter
            {
                let path = self.import_path.trim().trim_matches('"');
                self.queue_import(path.into(), ui.ctx());
            }
        });
        if self.pending_import.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Importing model…");
            });
        }
        if let Some(error) = &self.import_error {
            ui.colored_label(ACCENT, error);
        }
    }

    fn imported_pose_panel(&mut self, ui: &mut egui::Ui) {
        let Some(actor) = &mut self.imported else {
            return;
        };
        let mut reset_skin = false;
        egui::CollapsingHeader::new("Imported rig")
            .default_open(true)
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "{} joints · {} skins · {} clips",
                        actor.rig.joint_ids.len(),
                        actor.rig.skin_count,
                        actor.rig.clips.len()
                    ))
                    .color(DIM),
                );
                for warning in &actor.rig.appearance.warnings {
                    ui.label(RichText::new(warning).color(ACCENT));
                }
                let previous = actor.clip;
                if !actor.rig.clips.is_empty() {
                    let name = actor
                        .clip
                        .map_or("File pose", |i| actor.rig.clips[i].name.as_str());
                    egui::ComboBox::from_id_salt("import_clip")
                        .width(182.0)
                        .truncate()
                        .selected_text(name)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut actor.clip, None, "File pose");
                            for (i, clip) in actor.rig.clips.iter().enumerate() {
                                ui.selectable_value(&mut actor.clip, Some(i), &clip.name);
                            }
                        });
                    if previous != actor.clip {
                        actor.time = 0.0;
                        actor.playing = false;
                        actor.pose_dirty = true;
                    }
                    if let Some(clip) = actor.clip {
                        let duration = actor.rig.clips[clip].duration;
                        ui.horizontal(|ui| {
                            if ui
                                .button(if actor.playing {
                                    "Pause clip"
                                } else {
                                    "Play clip"
                                })
                                .clicked()
                            {
                                actor.playing = !actor.playing && duration > 0.0;
                            }
                            if ui.button("Restart").clicked() {
                                actor.time = 0.0;
                                actor.pose_dirty = true;
                            }
                        });
                        if duration > 0.0
                            && ui
                                .add(
                                    egui::Slider::new(&mut actor.time, 0.0..=duration)
                                        .fixed_decimals(2)
                                        .suffix(" s")
                                        .text("Time"),
                                )
                                .changed()
                        {
                            actor.playing = false;
                            actor.pose_dirty = true;
                        }
                    }
                }
                if let Some(joint) = actor.joint {
                    ui.checkbox(&mut self.show_rig, "Show skeleton");
                    egui::ComboBox::from_id_salt("import_joint")
                        .width(182.0)
                        .truncate()
                        .selected_text(actor.rig.joint_label(joint))
                        .show_ui(ui, |ui| {
                            for &id in &actor.rig.joint_ids {
                                ui.selectable_value(
                                    &mut actor.joint,
                                    Some(id),
                                    actor.rig.joint_label(id),
                                );
                            }
                        });
                    let offset = &mut actor.offsets[actor.joint.unwrap_or(joint)];
                    for (value, name) in [
                        (&mut offset.x, "Local X"),
                        (&mut offset.y, "Local Y"),
                        (&mut offset.z, "Local Z"),
                    ] {
                        actor.pose_dirty |= ui
                            .add(
                                egui::Slider::new(value, -180.0..=180.0)
                                    .integer()
                                    .suffix("°")
                                    .text(name),
                            )
                            .changed();
                    }
                }
                if ui.button("Reset rig").clicked() {
                    actor.clip = None;
                    actor.time = 0.0;
                    actor.playing = false;
                    actor.offsets.fill(Vec3::ZERO);
                    actor.pose_dirty = true;
                    reset_skin = true;
                }
            });
        if reset_skin {
            self.reset();
        }
    }

    fn animation_test_panel(&mut self, ui: &mut egui::Ui) {
        let Some(actor) = self.imported.as_mut() else {
            return;
        };
        if ui
            .checkbox(&mut actor.test.enabled, "Animation tests")
            .changed()
        {
            actor.playing = false;
            actor.pose_dirty = !actor.test.enabled;
            self.simulation.clear_imported_firmness();
            self.simulation.reset();
            actor.test.seek(0);
            actor.test.frame = None;
            self.drag = None;
            self.painting = false;
            self.active = false;
            self.dirty = true;
        }
        if !actor.test.enabled {
            return;
        }

        let previous = actor.test.source;
        let name = match previous {
            Source::Preset(motion) => motion.name(),
            Source::Library(i) => &library_clips()[i].name,
            Source::File(i) => &actor.rig.clips[i].name,
        };
        egui::ComboBox::from_id_salt("test-motion")
            .width(175.0)
            .truncate()
            .selected_text(name)
            .show_ui(ui, |ui| {
                for (i, clip) in library_clips().iter().enumerate() {
                    ui.selectable_value(
                        &mut actor.test.source,
                        Source::Library(i),
                        format!("KinemIQ · {}", clip.name),
                    );
                }
                ui.separator();
                for motion in Motion::ALL {
                    ui.selectable_value(
                        &mut actor.test.source,
                        Source::Preset(motion),
                        motion.name(),
                    );
                }
                for (i, clip) in actor.rig.clips.iter().enumerate() {
                    ui.selectable_value(
                        &mut actor.test.source,
                        Source::File(i),
                        format!("File · {}", clip.name),
                    );
                }
            });
        if previous != actor.test.source {
            if let Source::Library(i) = actor.test.source {
                actor.test.looping = library_clips()[i].loops_by_default();
            }
            actor.test.seek(0);
            actor.test.frame = None;
        }

        let layers = &mut actor.test.layers;
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut layers.muscle, "Muscles");
            ui.checkbox(&mut layers.soft, "Soft tissues");
            ui.checkbox(&mut layers.skin, "Skin");
            ui.checkbox(&mut layers.dsn, "DSN");
        });
        ui.checkbox(&mut self.show_rig, "Show skeleton");
        egui::CollapsingHeader::new("CPU timing").show(ui, |ui| {
            for (label, ms) in ["Skeleton", "Muscles", "Soft tissues", "Skin", "DSN"]
                .into_iter()
                .zip(actor.test.cpu_ms)
            {
                ui.label(format!("{label}  {ms:.2} ms"));
            }
        });
        egui::CollapsingHeader::new("Retarget").show(ui, |ui| {
            let mapped = actor.retarget.joints.iter().flatten().count();
            ui.label(format!("{mapped} / {} roles mapped", ROLES.len()));
            if ui.button("Auto map").clicked() {
                actor.retarget = actor.rig.retarget();
                actor.test.frame = None;
            }
            if ui
                .checkbox(&mut actor.retarget.flip_forward, "Flip forward")
                .changed()
            {
                actor.retarget.update_basis();
                actor.test.frame = None;
            }
            for (role, label, _) in ROLES {
                let mut assigned = actor.retarget.joints[role as usize];
                let old = assigned;
                egui::ComboBox::from_id_salt(("role", role as usize))
                    .width(175.0)
                    .truncate()
                    .selected_text(assigned.map_or_else(
                        || format!("{label} · Unmapped"),
                        |id| format!("{label} · {}", actor.rig.joint_label(id)),
                    ))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut assigned, None, "Unmapped");
                        for &id in &actor.rig.joint_ids {
                            ui.selectable_value(&mut assigned, Some(id), actor.rig.joint_label(id));
                        }
                    });
                if old != assigned {
                    actor.retarget.set_joint(role, assigned);
                    actor.test.frame = None;
                }
            }
        });
        if matches!(actor.test.source, Source::Preset(_) | Source::Library(_))
            && actor.retarget.joints.iter().all(Option::is_none)
        {
            ui.label("Map the character's joints in Retarget to use a preset.");
        }
    }

    fn animation_timeline(&mut self, ctx: &egui::Context) {
        let Some(actor) = self.imported.as_mut().filter(|actor| actor.test.enabled) else {
            return;
        };
        let end = actor.test.frame_count(&actor.rig);
        let test = &mut actor.test;
        egui::TopBottomPanel::bottom("test-timeline").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("|◀").on_hover_text("First frame").clicked() {
                    test.seek(0);
                }
                if ui.button("−1").on_hover_text("Previous frame").clicked() {
                    test.seek(test.target.saturating_sub(1));
                }
                if ui
                    .button(if test.playing { "Pause" } else { "Play" })
                    .clicked()
                {
                    if !test.playing && test.target == end {
                        test.seek(0);
                    }
                    test.playing = !test.playing;
                    self.running |= test.playing;
                }
                if ui.button("+1").on_hover_text("Next frame").clicked() {
                    test.seek(test.target.saturating_add(1).min(end));
                }
                ui.checkbox(&mut test.looping, "Loop");
                ui.add(
                    egui::Slider::new(&mut test.speed, 0.10..=2.0)
                        .fixed_decimals(2)
                        .suffix("×"),
                );
                ui.separator();
                self.dirty |= ui
                    .selectable_value(&mut test.reference_view, false, "Physics")
                    .changed();
                self.dirty |= ui
                    .selectable_value(&mut test.reference_view, true, "Animation only")
                    .changed();
            });
            ui.horizontal(|ui| {
                let mut requested = test.target;
                if ui
                    .add(egui::Slider::new(&mut requested, 0..=end).text("Frame"))
                    .changed()
                {
                    test.seek(requested);
                }
                let current = test.frame.unwrap_or(0);
                ui.label(format!(
                    "{:.2} s / {:.2} s · {FPS} fps",
                    current as f32 / FPS as f32,
                    end as f32 / FPS as f32
                ));
                if test.frame != Some(test.target) {
                    ui.label(format!("Replaying {current} → {}", test.target));
                } else {
                    ui.label(format!("RMS {:.4} · Peak {:.4}", test.rms, test.peak))
                        .on_hover_text(
                            "Internal tissue offsets from the skeletal surface in normalized KTF units",
                        );
                }
            });
        });
    }

    fn advance_animation_test(&mut self, elapsed: f32) {
        let Some(actor) = self.imported.as_mut().filter(|actor| actor.test.enabled) else {
            return;
        };
        let end = actor.test.frame_count(&actor.rig);
        let test = &mut actor.test;
        let material = &self.simulation.material;
        let mask_signature = self
            .simulation
            .mask
            .iter()
            .fold(2166136261u32, |sum, weight| {
                (sum ^ weight.to_bits()).wrapping_mul(16777619)
            });
        let layer_bits = u32::from(test.layers.muscle)
            | (u32::from(test.layers.soft) << 1)
            | (u32::from(test.layers.skin) << 2)
            | (u32::from(test.layers.dsn) << 3);
        let inputs = [
            material.stiffness.to_bits(),
            material.recovery.to_bits(),
            material.damping.to_bits(),
            self.simulation.mobility_offset.to_bits(),
            self.dsn.elasticity.to_bits(),
            mask_signature ^ layer_bits.rotate_left(12),
        ];
        if test.settings != Some(inputs) {
            test.settings = Some(inputs);
            test.frame = None;
        }
        if self.running {
            test.tick(elapsed, end);
        }
        if test.frame.is_some_and(|frame| frame > test.target) {
            test.frame = None;
        }
        if test.frame.is_none() {
            self.mesh.dsn.reset_history();
        }
        for _ in 0..4 {
            if test.frame == Some(test.target) {
                break;
            }
            let frame = test.frame.map_or(0, |prior| prior + 1);
            if !test.physics_frame(&mut actor.rig, &actor.retarget, &mut self.simulation, frame) {
                test.playing = false;
                test.enabled = false;
                actor.pose_dirty = true;
                let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("work");
                let report = format!(
                    "Animation test failed\nModel: {}\nSource: {:?}\nFrame: {}\nLayers: {:?}\nInputs: {:?}\n",
                    actor.rig.name, test.source, frame, test.layers, inputs,
                );
                let saved = std::fs::create_dir_all(&directory)
                    .and_then(|_| {
                        std::fs::write(directory.join("animation-test-error.txt"), report)
                    })
                    .is_ok();
                self.import_error = Some(if saved {
                    "Invalid test pose. See work/animation-test-error.txt.".into()
                } else {
                    "Invalid pose during animation test.".into()
                });
                return;
            }
            let start = std::time::Instant::now();
            if test.layers.dsn {
                self.mesh.dsn.measure(
                    &self.simulation.surface,
                    &self.simulation.positions,
                    &self.simulation.material,
                    &self.simulation.mask,
                    self.dsn.elasticity,
                );
                self.mesh.dsn.restrict_animated_folds(&test.bend_zones);
                self.mesh.dsn.advance(
                    &self.simulation.material,
                    &self.simulation.mask,
                    1.0 / FPS as f32,
                );
            }
            test.cpu_ms[4] = start.elapsed().as_secs_f64() * 1000.0;
            self.dirty = true;
        }
    }

    fn advance_imported_pose(&mut self, elapsed: f32) {
        let Some(actor) = &mut self.imported else {
            return;
        };
        if actor.test.enabled {
            return;
        }
        if actor.playing && self.drag.is_none() && !self.painting {
            if let Some(i) = actor.clip {
                let duration = actor.rig.clips[i].duration;
                if duration > 0.0 {
                    actor.time = (actor.time + elapsed.clamp(0.0, 0.05)).rem_euclid(duration);
                    actor.pose_dirty = true;
                }
            }
        }
        if actor.pose_dirty {
            let support = actor.evaluate_support(&self.simulation.surface);
            actor.pose_dirty = false;
            if self.simulation.set_imported_support(support) {
                self.dirty = true;
            } else {
                actor.playing = false;
                self.import_error = Some("The rig produced an invalid pose.".into());
            }
        }
    }

    fn toolbar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.add_space(10.0);
                ui.label(RichText::new("KTF").size(23.0).strong().color(ACCENT));
                ui.label(
                    RichText::new("Kinetic Tissue Framework")
                        .size(15.0)
                        .strong(),
                );
                ui.add_space(12.0);
                ui.separator();
                if ui.selectable_label(self.running, "Play").clicked() {
                    self.running = true;
                }
                if ui.selectable_label(!self.running, "Pause").clicked() {
                    self.running = false;
                    self.drag = None;
                    self.accumulated = 0.0;
                }
                if ui
                    .button("Reset")
                    .on_hover_text("Release skin to the current pose")
                    .clicked()
                {
                    self.reset();
                }
                if ui
                    .selectable_label(self.video_study.open, "Video study")
                    .clicked()
                {
                    self.video_study.open = !self.video_study.open;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(format!("{:.0} FPS", self.fps))
                            .monospace()
                            .color(ACCENT),
                    );
                    ui.label(RichText::new("dt  4.17 ms").monospace().color(DIM));
                });
            });
            ui.add_space(8.0);
        });
    }

    fn sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("surface")
            .resizable(false)
            .exact_width(244.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let body = self.simulation.surface.is_body();
                    ui.add_space(12.0);
                    self.import_panel(ui);
                    ui.separator();
                    let name = self.imported.as_ref().map_or(
                        if body { "ж2  т.fbx" } else { "Tissue sample" },
                        |actor| actor.rig.name.as_str(),
                    );
                    ui.label(
                        RichText::new(name)
                            .size(21.0)
                            .strong(),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{} vertices · {} faces",
                            self.simulation.positions.len(),
                            self.simulation.surface.faces().count(),
                        ))
                        .color(DIM),
                    );
                    if let Some(actor) = &self.imported {
                        if actor.rig.skin_count > 0 {
                            ui.small(format!("Imported skeleton · {} bones", actor.rig.joint_ids.len()));
                        }
                    } else if body {
                        ui.small("Demo mesh · approximate joints");
                    }
                    if ui
                        .button(if self.imported.is_some() {
                            "Return to demo"
                        } else if body {
                            "Open sample"
                        } else {
                            "Open body demo"
                        })
                        .clicked()
                    {
                        self.switch_model();
                        return;
                    }
                    ui.separator();

                    self.geometry_panel(ui);
                    if body {
                        if self.imported.is_some() {
                            if let Some(actor) = &mut self.imported {
                                if ui.checkbox(&mut actor.rig.preserve_volume, "Preserve Volume")
                                    .on_hover_text("Use dual-quaternion skinning for joint rotations")
                                    .changed()
                                {
                                    actor.test.frame = None;
                                    actor.pose_dirty = true;
                                }
                            }
                            self.animation_test_panel(ui);
                            if !self.imported.as_ref().is_some_and(|actor| actor.test.enabled) {
                                self.imported_pose_panel(ui);
                            }
                        } else { self.pose_panel(ui); }
                        ui.separator();
                        ui.label(RichText::new("Tissue properties").strong());
                        let material = &mut self.simulation.material;
                        self.dirty |= ui.add(
                            egui::Slider::new(&mut material.stiffness, 0.20..=3.00)
                                .fixed_decimals(2)
                                .text("Stiffness"),
                        ).changed();
                        ui.add(
                            egui::Slider::new(&mut material.recovery, 0.15..=3.00)
                                .fixed_decimals(2)
                                .text("Recovery"),
                        );
                        ui.add(
                            egui::Slider::new(&mut material.damping, 0.35..=2.50)
                                .fixed_decimals(2)
                                .text("Damping"),
                        );

                        if self.imported.is_none() {

                            ui.add(egui::Slider::new(&mut self.simulation.fiber_tension, 0.0..=1.0)
                            .fixed_decimals(2).text("Fibers"))
                            .on_hover_text("Masked skin resists stretch more along the limb. Compression stays flexible.");

                        }
                        let mut offset = self.simulation.mobility_offset;
                        if ui.add(egui::Slider::new(&mut offset, -0.75..=0.75).fixed_decimals(2).text("Mobility"))
                            .on_hover_text("Adjust the skin's attachment within the mask. Zero uses the model's default mobility.")
                            .changed()
                        {
                            self.simulation.set_mobility_offset(offset);
                            self.dirty = true;
                        }
                        self.dirty |= ui.checkbox(&mut self.show_mobility, "Show mobility zones")
                            .on_hover_text("Brighter turquoise means the skin can move farther.")
                            .changed();

                        ui.separator();
                        ui.label(RichText::new("Material mask").strong());
                        let previous_tool = self.tool;
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().button_padding.x = 8.0;
                            ui.selectable_value(&mut self.tool, Tool::Grab, "Grab");
                            ui.selectable_value(&mut self.tool, Tool::Pinch, "Pinch");
                            ui.selectable_value(&mut self.tool, Tool::Paint, "Paint");
                            ui.selectable_value(&mut self.tool, Tool::Erase, "Erase");
                        });
                        self.dirty |= self.tool != previous_tool;
                        let slider = if self.tool.uses_grab() {
                            egui::Slider::new(&mut self.grab_radius, 0.08..=0.40)
                                .text("Grab radius")
                        } else {
                            egui::Slider::new(&mut self.brush_radius, 0.08..=0.60)
                                .text("Brush radius")
                        };
                        ui.add(slider.fixed_decimals(2));
                        ui.horizontal(|ui| {
                            if ui.button("Fill all").clicked() {
                                self.simulation.fill_mask(1.0);
                                self.dirty = true;
                            }
                            if ui.button("Clear").clicked() {
                                self.simulation.fill_mask(0.0);
                                self.dirty = true;
                            }
                        });
                        ui.checkbox(&mut self.show_mask, "Show mask");
                        ui.separator();
                    }

                    let previous_strain = self.strain;
                    egui::CollapsingHeader::new("Surface strain").show(ui, |ui| {
                        egui::ComboBox::from_id_salt("principal_strain")
                            .selected_text(self.strain.label())
                            .show_ui(ui, |ui| {
                                for view in [StrainView::Off, StrainView::Minimum, StrainView::Maximum] {
                                    ui.selectable_value(&mut self.strain, view, view.label());
                                }
                            });
                        if self.strain.enabled() {
                            ui.horizontal(|ui| {
                                ui.colored_label(Color32::from_rgb(98, 185, 250), "−25%");
                                ui.label("0%");
                                ui.colored_label(Color32::from_rgb(255, 140, 109), "+25%");
                            });
                            ui.label(RichText::new("Green–Lagrange · relative to rest").color(DIM));
                        }
                    });
                    self.dirty |= previous_strain != self.strain;
                    ui.label(RichText::new("Surface display").strong());
                    egui::CollapsingHeader::new("Lighting").show(ui, |ui| {
                        self.dirty |= ui.checkbox(&mut self.lighting.scattering, "Skin scattering").changed();
                        if self.lighting.scattering {
                            ui.add(egui::Slider::new(&mut self.lighting.intensity, 0.0..=1.4)
                                .fixed_decimals(2).text("Backlight"));
                            ui.add(egui::Slider::new(&mut self.lighting.angle_degrees, -80.0..=80.0)
                                .integer().suffix("°").text("Light angle"))
                                .on_hover_text("Angle of the rear light relative to the camera.");
                        }
                    });
                    if self.has_reference_normal() {
                        ui.checkbox(&mut self.normal_map, "Baked normal map");
                    }
                    if !body {
                        self.dirty |= ui.checkbox(&mut self.relief, "Sample relief").changed();
                    }
                    self.dirty |= ui.checkbox(&mut self.dsn.enabled, "Dynamic Skin Normals").changed();
                    if self.dsn.enabled {
                        self.dirty |= ui.add(
                            egui::Slider::new(&mut self.dsn.elasticity, 0.25..=2.0)
                                .fixed_decimals(2).text("Elasticity")
                        ).on_hover_text("Visual response to compression. Uses the material mask.")
                        .changed();
                    }
                    ui.checkbox(&mut self.grid, "Mesh edges");
                    if ui.button("Reset view").clicked() {
                        self.camera = if body {
                            Camera::for_body()
                        } else {
                            Camera::default()
                        };
                    }
                    ui.separator();
                    ui.label(RichText::new("Mouse controls").strong());
                    ui.label("Left drag · Use selected tool");
                    ui.label("Right drag · Orbit");
                    ui.label("Middle drag · Pan");
                    ui.label("Scroll · Zoom or grab depth");
                });
            });
    }

    fn pose_panel(&mut self, ui: &mut egui::Ui) {
        let previous = self.pose;
        let mut reset = false;
        egui::CollapsingHeader::new("Skeleton pose").show(ui, |ui| {
            ui.add(
                egui::Slider::new(&mut self.pose.left_elbow, 0.0..=ELBOW_MAX)
                    .integer()
                    .suffix("°")
                    .text("Left elbow"),
            );
            ui.add(
                egui::Slider::new(&mut self.pose.right_elbow, 0.0..=ELBOW_MAX)
                    .integer()
                    .suffix("°")
                    .text("Right elbow"),
            );
            ui.add(
                egui::Slider::new(&mut self.pose.left_knee, 0.0..=KNEE_MAX)
                    .integer()
                    .suffix("°")
                    .text("Left knee"),
            );
            ui.add(
                egui::Slider::new(&mut self.pose.right_knee, 0.0..=KNEE_MAX)
                    .integer()
                    .suffix("°")
                    .text("Right knee"),
            );
            ui.scope(|ui| {
                ui.spacing_mut().slider_width = 86.0;
                ui.add(
                    egui::Slider::new(&mut self.pose.muscle_tone, 0.0..=1.0)
                        .fixed_decimals(2)
                        .text("Muscle tone"),
                )
                .on_hover_text("Muscle activation during elbow and knee flexion. Zero leaves passive tissue deformation.");
                ui.add(
                    egui::Slider::new(&mut self.pose.calf_compression, 0.0..=1.0)
                        .fixed_decimals(2)
                        .text("Left calf band"),
                )
                .on_hover_text("Circumferential load on the left calf. The displaced tissue bulges above and below the band.");
            });
            ui.checkbox(&mut self.show_rig, "Show skeleton");
            if ui.button("Reset pose").clicked() {
                self.pose = Pose::default();
                reset = true;
            }
        });
        if previous != self.pose {
            self.apply_demo_pose();
            self.drag = None;
            self.dirty = true;
            self.active = !self.simulation.is_settled();
        }
        if reset {
            self.reset();
        }
    }

    fn has_reference_normal(&self) -> bool {
        self.simulation.uses_demo_anatomy()
            || self
                .imported
                .as_ref()
                .is_some_and(|actor| actor.rig.appearance.reference_normal)
    }

    fn viewport(&mut self, ui: &mut egui::Ui, elapsed: f32) {
        let (rect, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
        if rect.width() < 2.0 || rect.height() < 2.0 {
            return;
        }
        let aspect = rect.width() / rect.height();
        let hover = ui
            .ctx()
            .pointer_latest_pos()
            .filter(|&p| rect.contains(p) && ui.ctx().layer_id_at(p) == Some(ui.layer_id()));
        let mut finish_sculpt = None;

        let testing = self
            .imported
            .as_ref()
            .is_some_and(|actor| actor.test.enabled);
        let body = self.simulation.surface.is_body();
        let strain = if self.tool.uses_grab() {
            self.strain
        } else {
            StrainView::Off
        };
        let show_mobility = body && self.show_mobility && self.tool.uses_grab();
        ui.input(|input| {
            use egui::PointerButton::{Middle, Primary, Secondary};
            let pointer = &input.pointer;
            let mouse = pointer.latest_pos();
            let inside = hover.is_some();
            let delta = pointer.delta();
            if pointer.button_pressed(Secondary)
                && inside
                && self.drag.is_none()
                && self.sculpt.stroke.is_none()
            {
                self.orbiting = true;
            }
            if pointer.button_pressed(Middle)
                && inside
                && self.drag.is_none()
                && self.sculpt.stroke.is_none()
            {
                self.panning = true;
            }
            self.orbiting &= pointer.button_down(Secondary) && input.focused;
            self.panning &= pointer.button_down(Middle) && input.focused;
            if self.orbiting {
                self.camera.orbit(Vec2f::new(delta.x, delta.y));
            }
            if self.panning {
                self.camera.pan(Vec2f::new(delta.x, delta.y), rect.height());
            }

            let eye = self.camera.position();
            let ray_at = |p: Pos2| {
                self.camera.ray(
                    Vec2f::new(
                        (p.x - rect.left()) / rect.width(),
                        (p.y - rect.top()) / rect.height(),
                    ),
                    aspect,
                )
            };
            let started =
                pointer.button_pressed(Primary) && inside && !self.orbiting && !self.panning;
            let held = pointer.button_down(Primary) && input.focused;
            if self.sculpt.enabled {
                let pose_ready = self.imported.as_ref().is_none_or(|actor| {
                    !actor.test.enabled
                        || (actor.test.frame == Some(actor.test.target)
                            && !actor.test.reference_view)
                });
                if started && pose_ready {
                    self.running = false;
                    if let Some(actor) = &mut self.imported {
                        actor.playing = false;
                        actor.test.playing = false;
                    }
                    let base = Self::base_surface(&self.simulation, self.imported.as_ref());
                    let mut preview = if self.sculpt.driver_brush {
                        self.normal_surface(base).unwrap_or_else(|| base.to_vec())
                    } else {
                        base.to_vec()
                    };
                    if self.sculpt.brush == Brush::Smooth {
                        self.smooth_baseline = if self.sculpt.driver_brush {
                            base.to_vec()
                        } else {
                            self.unedited_surface()
                        };
                    }
                    std::mem::swap(&mut self.simulation.positions, &mut preview);
                    self.sculpt.stroke = mouse.and_then(|p| {
                        SculptStroke::new(
                            &self.simulation,
                            eye,
                            ray_at(p),
                            (eye - self.camera.target).normalize(),
                            self.sculpt.brush,
                            self.sculpt.radius,
                            self.sculpt.strength,
                        )
                    });
                    std::mem::swap(&mut self.simulation.positions, &mut preview);
                    if self.sculpt.stroke.is_some() {
                        self.stroke_surface = Some(preview);
                    }
                }
                if let Some(stroke) = &mut self.sculpt.stroke {
                    if held {
                        if let Some(p) = mouse {
                            let count = if self.sculpt.brush == Brush::Move {
                                1
                            } else {
                                let distance = eye.distance(self.camera.target).max(0.3);
                                let spacing = (self.sculpt.radius * rect.height() * 0.24
                                    / distance)
                                    .clamp(2.0, 24.0);
                                (delta.length() / spacing).ceil().clamp(1.0, 8.0) as usize
                            };
                            if let Some(preview) = self.stroke_surface.as_mut() {
                                std::mem::swap(&mut self.simulation.positions, preview);
                            }
                            for i in 1..=count {
                                let sample = p - delta * (1.0 - i as f32 / count as f32);
                                if rect.contains(sample) || self.sculpt.brush == Brush::Move {
                                    stroke.preview(
                                        &mut self.simulation,
                                        eye,
                                        ray_at(sample),
                                        elapsed / count as f32,
                                        &self.smooth_baseline,
                                        self.sculpt.driver_brush,
                                    );
                                }
                            }
                            if let Some(preview) = self.stroke_surface.as_mut() {
                                std::mem::swap(&mut self.simulation.positions, preview);
                            }
                            self.dirty = true;
                        }
                    } else {
                        finish_sculpt = Some(input.focused);
                    }
                    if input.key_pressed(egui::Key::Escape) {
                        finish_sculpt = Some(false);
                    }
                } else if inside && input.raw_scroll_delta.y != 0.0 {
                    self.camera.zoom(input.raw_scroll_delta.y);
                }
                return;
            }
            if started && !testing && self.running && self.tool.uses_grab() {
                if let Some(hit) = mouse.and_then(|p| {
                    self.simulation.pick_on(
                        Self::base_surface(&self.simulation, self.imported.as_ref()),
                        eye,
                        ray_at(p),
                    )
                }) {
                    self.drag = Some(Drag {
                        plane: hit.point,
                        normal: (eye - self.camera.target).normalize(),
                        grab: self.simulation.grab(
                            hit,
                            if body { self.grab_radius } else { 0.85 },
                            self.tool == Tool::Pinch,
                        ),
                        depth: 0.0,
                    });
                    self.active = true;
                }
            }
            if started && !testing && !self.tool.uses_grab() {
                self.painting = true;
            }
            if !held {
                self.painting = false;
                self.drag = None;
            }

            if !testing
                && !self.tool.uses_grab()
                && (started || (self.painting && delta.length_sq() > 0.0))
            {
                if let Some(p) = mouse {
                    let count = if started {
                        1
                    } else {
                        let distance = eye.distance(self.camera.target).max(0.3);
                        let step =
                            (self.brush_radius * rect.height() * 0.28 / distance).clamp(2.0, 11.0);
                        (delta.length() / step).ceil().clamp(1.0, 32.0) as usize
                    };
                    for sample in 1..=count {
                        let position = p - delta * (1.0 - sample as f32 / count as f32);
                        if rect.contains(position) {
                            if let Some(hit) = self.simulation.pick_on(
                                Self::base_surface(&self.simulation, self.imported.as_ref()),
                                eye,
                                ray_at(position),
                            ) {
                                self.simulation.paint(
                                    &hit,
                                    self.brush_radius,
                                    self.tool == Tool::Erase,
                                );
                                self.dirty = true;
                            }
                        }
                    }
                }
            }

            let scroll = input.raw_scroll_delta.y;
            if let Some(drag) = &mut self.drag {
                let max_depth = if body { 0.21 } else { 1.2 };
                let speed = if body { 0.0009 } else { 0.0035 };
                drag.depth = (drag.depth + scroll * speed).clamp(-max_depth, max_depth);
                if let Some(point) =
                    mouse.and_then(|p| plane_intersection(eye, ray_at(p), drag.plane, drag.normal))
                {
                    let offset = point - drag.plane;
                    if body {
                        drag.grab.set_draw_direction(offset);
                    }
                    let slide = if body { offset * 0.25 } else { offset };
                    let displacement = if self.tool == Tool::Pinch {
                        drag.grab.normal * (slide.length() + drag.depth).max(0.0)
                    } else {
                        slide + drag.normal * drag.depth
                    };
                    drag.grab.target = drag.plane + displacement.clamp_length_max(2.1);
                }
            } else if inside && scroll != 0.0 {
                self.camera.zoom(scroll);
            }
        });

        if let Some(commit) = finish_sculpt {
            self.finish_sculpt(commit);
        }
        if !self.sculpt.enabled && !testing && self.running && self.active {
            self.accumulated += elapsed.min(0.05);
            while self.accumulated >= STEP {
                self.simulation
                    .step(self.drag.as_ref().map(|drag| &drag.grab));
                self.accumulated -= STEP;
                self.dirty = true;
            }
            if self.drag.is_none() && self.simulation.is_settled() {
                self.reset();
            }
        }

        let painter = ui.painter_at(rect);
        backdrop(&painter, rect);
        let mut dsn = self.dsn;
        let mut lighting = self.lighting;
        let relief = self.relief && !body && !self.sculpt.enabled;
        if self
            .sculpt_preview
            .as_ref()
            .is_some_and(|(source, frame, _)| {
                self.imported.as_ref().is_none_or(|actor| {
                    !actor.test.enabled
                        || actor.test.reference_view
                        || actor.test.source != *source
                        || actor.test.target != *frame
                        || actor.test.frame == Some(*frame)
                })
            })
        {
            self.sculpt_preview = None;
        }
        let artist_preview = self.stroke_surface.as_deref();
        let holding_preview = self.sculpt_preview.is_some();
        let base = if let Some((_, _, preview)) = self.sculpt_preview.as_ref() {
            preview.as_slice()
        } else if let Some(preview) = artist_preview.filter(|_| !self.sculpt.driver_brush) {
            preview
        } else {
            Self::base_surface(&self.simulation, self.imported.as_ref())
        };
        let test = self
            .imported
            .as_ref()
            .map(|actor| &actor.test)
            .filter(|test| test.enabled);
        let reference_view = test.is_some_and(|test| test.reference_view);
        if let Some(test) = test {
            lighting.scattering = false;
            dsn.enabled = test.layers.dsn && !reference_view;
        }
        if holding_preview {
            dsn.enabled = false;
        }
        let automatic = body
            && !reference_view
            && !holding_preview
            && !self.sculpt.enabled
            && test.map_or(self.active, |test| {
                test.layers.skin || test.layers.muscle || test.layers.soft
            });
        let computed;
        let authored = if self.dirty && body && !holding_preview {
            if let Some(stroke) = artist_preview.filter(|_| self.sculpt.driver_brush) {
                Some(stroke)
            } else {
                computed = self.normal_surface(base);
                computed.as_deref()
            }
        } else {
            None
        };
        let manual_zones;
        let zones = self
            .imported
            .as_ref()
            .filter(|actor| {
                !testing && actor.manual_bend_zones.len() == self.simulation.positions.len()
            })
            .map(|actor| actor.manual_bend_zones.as_slice());
        let zones = if self.dirty && dsn.enabled && self.active {
            manual_zones = zones.map(|zones| {
                zones
                    .iter()
                    .zip(
                        self.simulation
                            .positions
                            .iter()
                            .zip(self.simulation.skin_support()),
                    )
                    .map(|(&zone, (p, support))| {
                        zone.max(((p.distance(*support) - 0.0005) / 0.015).clamp(0.0, 1.0))
                    })
                    .collect::<Vec<_>>()
            });
            manual_zones.as_deref()
        } else {
            zones
        };
        let upload = self.mesh.update(
            &self.simulation,
            base,
            relief,
            show_mobility,
            dsn,
            zones,
            strain,
            lighting.scattering,
            (!testing).then_some(elapsed),
            self.dirty,
        );
        if self.dirty && (authored.is_some() || automatic) {
            if let DisplayMesh::Body(mesh) = &mut self.mesh.display {
                mesh.apply_skin_shading(
                    &self.simulation.surface,
                    base,
                    authored,
                    automatic.then_some(&self.simulation.positions),
                );
            }
        }
        render::draw(
            &painter,
            rect,
            upload.then_some(self.mesh.buffers().0),
            self.camera.view_projection(aspect),
            self.camera.position(),
            render::Display {
                body,
                grid: self.grid,
                mask: body
                    && !self.sculpt.enabled
                    && (show_mobility || self.show_mask || !self.tool.uses_grab()),
                relief,
                normal_map: self.normal_map && self.has_reference_normal(),
                folds_only: false,
                animated_folds: testing || zones.is_some(),
                dsn: dsn.enabled,
                strain: strain.enabled(),
                polygon_strain: false,
                lighting,
            },
        );
        self.dirty = false;
        if body && self.show_rig {
            let projection = self.camera.view_projection(aspect);
            if let Some(actor) = &self.imported {
                draw_skeleton(&painter, rect, projection, actor.rig.bones());
            } else {
                draw_skeleton(&painter, rect, projection, self.pose.bones());
            }
        }

        if self.sculpt.enabled {
            if let Some(position) = hover {
                let distance = self.camera.position().distance(self.camera.target).max(0.3);
                let radius =
                    (self.sculpt.radius * rect.height() / (0.75 * distance)).clamp(3.0, 180.0);
                painter.circle_stroke(position, radius, Stroke::new(1.3_f32, ACCENT));
            }
        }
        let (status, color) = if self.sculpt.enabled {
            (self.sculpt.brush.label(), ACCENT)
        } else if let Some(actor) = self.imported.as_ref().filter(|actor| actor.test.enabled) {
            if actor.test.reference_view {
                ("ANIMATION ONLY", DIM)
            } else {
                ("PHYSICS TEST", ACCENT)
            }
        } else if self.drag.is_some() {
            (
                if self.tool == Tool::Pinch {
                    "PINCHING"
                } else {
                    "GRABBING"
                },
                ACCENT,
            )
        } else if self.tool == Tool::Paint {
            ("PAINT MASK", ACCENT)
        } else if self.tool == Tool::Erase {
            ("ERASE MASK", ACCENT)
        } else if self.running {
            ("LIVE PHYSICS", Color32::from_rgb(141, 204, 173))
        } else {
            ("PAUSED", DIM)
        };
        painter.text(
            rect.left_top() + Vec2::new(19.0, 18.0),
            egui::Align2::LEFT_TOP,
            "PERSPECTIVE",
            FontId::monospace(12.0),
            DIM,
        );
        painter.text(
            rect.left_bottom() + Vec2::new(19.0, -18.0),
            egui::Align2::LEFT_BOTTOM,
            status,
            FontId::monospace(12.0),
            color,
        );
        if self.drag.is_some() {
            ui.output_mut(|out| out.cursor_icon = egui::CursorIcon::Grabbing);
        }
    }
}
fn draw_skeleton(
    painter: &egui::Painter,
    rect: Rect,
    projection: glam::Mat4,
    bones: impl IntoIterator<Item = [Vec3; 2]>,
) {
    let project = |point: Vec3| {
        let clip = projection * point.extend(1.0);
        if clip.w <= 0.05 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some(rect.center() + Vec2::new(ndc.x * rect.width(), -ndc.y * rect.height()) * 0.5)
    };
    let color = Color32::from_rgb(97, 220, 195);
    for [a, b] in bones {
        if let (Some(start), Some(end)) = (project(a), project(b)) {
            painter.line_segment([start, end], Stroke::new(2.0_f32, color));
            painter.circle_filled(end, 3.3, color);
        }
    }
}

fn backdrop(painter: &egui::Painter, rect: Rect) {
    painter.rect_filled(rect, 0.0, VIEW);
    let step = 32.0;
    let stroke = Stroke::new(1.0_f32, Color32::from_rgb(26, 31, 41));
    let mut x = rect.center().x - (rect.width() / (2.0 * step)).floor() * step;
    while x < rect.right() {
        painter.vline(x, rect.y_range(), stroke);
        x += step;
    }
    let mut y = rect.center().y - (rect.height() / (2.0 * step)).floor() * step;
    while y < rect.bottom() {
        painter.hline(rect.x_range(), y, stroke);
        y += step;
    }
    painter.circle_filled(Pos2::new(rect.center().x, rect.center().y), 2.0, DIM);
}

impl eframe::App for Editor {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let elapsed = ctx.input(|input| input.unstable_dt);
        if elapsed.is_finite() && elapsed > 0.0 {
            let rate = 1.0 / elapsed;
            self.fps = if self.fps == 0.0 {
                rate
            } else {
                0.93 * self.fps + 0.07 * rate
            };
        }
        for event in ctx.input(|input| input.events.clone()) {
            if let egui::Event::Screenshot {
                image, user_data, ..
            } = event
            {
                if let Some(capture) = user_data
                    .data
                    .as_ref()
                    .and_then(|data| data.downcast_ref::<crate::video_study::Capture>())
                {
                    self.video_study.receive_capture(capture, &image);
                }
            }
        }
        self.poll_import(ctx);
        self.toolbar(ctx);
        self.sidebar(ctx);
        self.animation_timeline(ctx);
        if self.sculpt.stroke.is_none() {
            self.advance_animation_test(elapsed);
            self.advance_imported_pose(elapsed);
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                if std::mem::take(&mut self.video_study.capture) {
                    if let Some(frame) = self.video_study.capture_frame() {
                        self.video_study.open = false;
                        let actor = self.imported.as_ref();
                        let motion = actor
                            .map(|actor| match actor.test.source {
                                Source::Preset(motion) => motion.name().to_owned(),
                                Source::Library(id) => library_clips()[id].name.to_owned(),
                                Source::File(id) => actor.rig.clips[id].name.clone(),
                            })
                            .unwrap_or_default();
                        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
                            egui::UserData::new(crate::video_study::Capture {
                                frame,
                                rect: ui.max_rect(),
                                pixels_per_point: ctx.pixels_per_point(),
                                meta: crate::video_study::Comparison {
                                    frame,
                                    motion,
                                    simulation_frame: actor.and_then(|actor| actor.test.frame),
                                    model: actor
                                        .map(|actor| actor.rig.name.clone())
                                        .unwrap_or_else(|| "KTF sample".into()),
                                    camera_position: self.camera.position().to_array(),
                                    camera_target: self.camera.target.to_array(),
                                },
                            }),
                        ));
                    }
                }
                self.viewport(ui, elapsed);
            });
        self.video_study.show(ctx);
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod animation_tests {
    use super::*;

    #[test]
    fn playback_uses_fixed_frames_and_restarts_the_loop() {
        let mut clock = MotionTest {
            playing: true,
            frame: Some(0),
            ..MotionTest::default()
        };
        clock.tick(0.5 / FPS as f32, 2);
        assert_eq!(clock.target, 0);
        clock.tick(0.5 / FPS as f32, 2);
        assert_eq!(clock.target, 1);
        clock.tick(1.0 / FPS as f32, 2);
        assert_eq!(clock.target, 1, "the previous frame must be solved first");
        clock.frame = Some(1);
        clock.tick(1.0 / FPS as f32, 2);
        assert_eq!(clock.target, 2);
        clock.frame = Some(2);
        clock.tick(1.0 / FPS as f32, 2);
        assert_eq!(clock.target, 0);
        assert_eq!(clock.frame, None);
    }

    #[test]
    fn animation_replay_reaches_the_same_surface_and_each_layer_can_be_isolated() {
        let (mut rig, surface) = ImportedRig::motion_sample().unwrap();
        let mut sim = Simulation::imported(surface);
        let target = rig.retarget();
        assert!(target.joints.iter().all(Option::is_some));
        let mut test = MotionTest::default();
        let mut run = |test: &mut MotionTest| {
            test.frame = None;
            for frame in 0..=23 {
                assert!(test.physics_frame(&mut rig, &target, &mut sim, frame));
            }
            (test.reference.clone(), sim.positions.clone(), test.rms)
        };

        let all = run(&mut test);
        assert_eq!(all, run(&mut test));
        assert!(all.2 > 0.001);

        let off = Layers {
            muscle: false,
            soft: false,
            skin: false,
            dsn: false,
        };
        test.layers = off;
        let only_animation = run(&mut test);
        assert_eq!(only_animation.0, only_animation.1);
        assert_eq!(only_animation.2, 0.0);
        for layers in [
            Layers {
                muscle: true,
                ..off
            },
            Layers { soft: true, ..off },
            Layers { skin: true, ..off },
        ] {
            test.layers = layers;
            let generated = run(&mut test);
            assert_eq!(generated.0, only_animation.0);
            assert!(generated.2 > 0.0001, "{layers:?}: {}", generated.2);
        }
    }
}
