use super::*;
use crate::core::Owner;

pub(super) struct SceneSlot<T>(Option<T>);

impl<T> SceneSlot<T> {
    pub fn new(data: T) -> Self {
        Self(Some(data))
    }
    pub fn take(&mut self) -> T {
        self.0.take().expect("scene is idle")
    }
    fn put(&mut self, data: T) {
        self.0 = Some(data);
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl<T> std::ops::Deref for SceneSlot<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.0.as_ref().expect("scene is idle")
    }
}

impl<T> std::ops::DerefMut for SceneSlot<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.0.as_mut().expect("scene is idle")
    }
}

pub(super) enum Step {
    Animation { elasticity: f32, inputs: [u32; 7] },
    Support,
    Interact { count: usize },
}

pub(super) struct Work {
    step: Step,
    simulation: Simulation,
    actor: Option<ImportedActor>,
    drag: Option<Drag>,
    dsn: Option<DynamicNormals>,
    settled: bool,
    warning: Option<String>,
}

impl Work {
    fn run(&mut self) {
        match self.step {
            Step::Support => {
                let actor = self.actor.as_mut().expect("support work requires an actor");
                let support = actor.evaluate_support(&self.simulation.surface);
                actor.pose_dirty = false;
                if !self.simulation.set_imported_support(support) {
                    actor.playing = false;
                    self.warning = Some("The rig produced an invalid pose.".into());
                }
            }
            Step::Interact { count } => {
                for _ in 0..count {
                    self.simulation
                        .step(self.drag.as_ref().map(|drag| &drag.grab));
                }
                self.settled = self.drag.is_none() && self.simulation.is_settled();
            }
            Step::Animation { elasticity, inputs } => self.animate(elasticity, inputs),
        }
    }

    fn animate(&mut self, elasticity: f32, inputs: [u32; 7]) {
        let actor = self
            .actor
            .as_mut()
            .expect("animation work requires an actor");
        let dsn = self
            .dsn
            .as_mut()
            .expect("animation work requires DSN buffers");
        let test = &mut actor.test;
        if test.frame.is_none() {
            dsn.reset_history();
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
                self.warning = Some(if saved {
                    "Invalid test pose. See work/animation-test-error.txt.".into()
                } else {
                    "Invalid pose during animation test.".into()
                });
                return;
            }
            let start = std::time::Instant::now();
            // DSN history follows physical frames regardless of whether the layer is drawn.
            dsn.measure(
                &self.simulation.surface,
                &self.simulation.positions,
                &self.simulation.material,
                &self.simulation.mask,
                elasticity,
            );
            dsn.restrict_animated_folds(&test.bend_zones);
            dsn.advance(
                &self.simulation.material,
                &self.simulation.mask,
                1.0 / FPS as f32,
            );
            test.cpu_ms[4] = start.elapsed().as_secs_f64() * 1000.0;
        }
    }
}

pub(super) type EditorOwner = Owner<Box<Work>, Box<Work>>;

impl Editor {
    pub(super) fn start_work(&mut self, ctx: &egui::Context) {
        let Some(step) = self.next_step.take() else {
            return;
        };
        if self.owner.is_none() {
            match Owner::start(
                "ktf-editor-core",
                ctx.clone(),
                |_, mut work: Box<Work>, _| {
                    work.run();
                    Ok(work)
                },
            ) {
                Ok(owner) => self.owner = Some(owner),
                Err(error) => {
                    self.import_error = Some(error);
                    return;
                }
            }
        }
        let dsn = matches!(step, Step::Animation { .. }).then(|| self.mesh.dsn.take());
        let work = Box::new(Work {
            step,
            simulation: self.simulation.take(),
            actor: self.imported.take(),
            drag: self.drag.take(),
            dsn,
            settled: false,
            warning: None,
        });
        if let Err(work) = self.owner.as_mut().expect("Core started").submit(work) {
            self.accept_work(*work);
            self.owner = None;
            self.import_error = Some("Could not submit the physical step.".into());
        }
    }

    pub(super) fn poll_work(&mut self) {
        match self.owner.as_mut().and_then(Owner::poll) {
            Some(Ok(work)) => self.accept_work(*work),
            Some(Err(error)) => {
                self.import_error = Some(error);
            }
            None => {}
        }
    }

    fn accept_work(&mut self, work: Work) {
        self.simulation.put(work.simulation);
        self.imported = work.actor;
        self.drag = work.drag;
        if let Some(dsn) = work.dsn {
            self.mesh.dsn.put(dsn);
        }
        if let Some(warning) = work.warning {
            self.import_error = Some(warning);
        }
        if work.settled {
            self.reset();
        }
        self.dirty = true;
    }
}
