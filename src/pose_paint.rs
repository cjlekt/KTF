use crate::sculpt::{blend_drivers, Brush, Sculpt, Stroke};
#[derive(Default)]
struct PosePaint {
    layers: [Sculpt; 2],
    relief: bool,
    sim: Option<crate::physics::Simulation>,
    stroke: Option<Stroke>,
    base: Vec<Vec3>,
    smooth_target: Vec<Vec3>,
    pressure: Option<f32>,
    status: String,
}
impl PosePaint {
    fn bind(&mut self, rig: &ImportedRig, surface: &Surface) {
        for (i, s) in self.layers.iter_mut().enumerate() {
            if s.original.is_empty() {
                s.bind(
                    surface,
                    rig.sculpt_signature() ^ (0x504f534500 + i as u64),
                    rig.joint_ids.len(),
                );
                if std::path::Path::new(&s.path).exists() {
                    if let Err(e) = s.load() {
                        self.status = e;
                    }
                }
            }
        }
    }
    fn offsets(&self, rig: &ImportedRig, layer: usize, n: usize) -> Vec<Vec3> {
        let mut local = vec![Vec3::ZERO; n];
        let s = &self.layers[layer];
        blend_drivers(&s.drivers, s.driver_radius, &rig.driver_pose(), &mut local);
        rig.posed_offsets(&local)
    }
    fn shade(&self, rig: &ImportedRig, surface: &Surface, mesh: &mut BodyMesh, base: &[Vec3]) {
        if self.layers[1].drivers.is_empty() {
            return;
        }
        let relief: Vec<_> = self
            .offsets(rig, 1, base.len())
            .iter()
            .zip(base)
            .map(|(d, p)| *d + *p)
            .collect();
        mesh.apply_skin_shading(surface, base, Some(&relief), None);
    }
    fn read_pressure(&mut self, ctx: &egui::Context) -> f32 {
        ctx.input(|i| {
            for e in &i.events {
                if let egui::Event::Touch { phase, force, .. } = e {
                    self.pressure = match phase {
                        egui::TouchPhase::Start | egui::TouchPhase::Move => {
                            force.filter(|f| f.is_finite()).map(|f| f.clamp(0.0, 1.0))
                        }
                        _ => None,
                    };
                }
            }
            if !i.focused || !i.pointer.primary_down() {
                self.pressure = None;
            }
        });
        self.pressure.unwrap_or(1.0)
    }
    fn cursor(
        &self,
        ui: &egui::Ui,
        camera: &Camera,
        rect: egui::Rect,
        pos: egui::Pos2,
        mesh: &BodyMesh,
    ) {
        let aspect = rect.aspect_ratio();
        let ray = camera.ray(
            Vec2::new(
                (pos.x - rect.left()) / rect.width(),
                (pos.y - rect.top()) / rect.height(),
            ),
            aspect,
        );
        let eye = camera.position();
        let mut nearest = f32::INFINITY;
        let mut normal = Vec3::ZERO;
        // Imported triangles have three source corners followed by their rendering center.
        for face in mesh.vertices.chunks_exact(4) {
            let p = |i: usize| Vec3::from_array(face[i].position);
            if let Some((d, w)) = crate::physics::ray_triangle(eye, ray, p(0), p(1), p(2)) {
                if d < nearest {
                    nearest = d;
                    normal = (Vec3::from_array(face[0].normal) * w.x
                        + Vec3::from_array(face[1].normal) * w.y
                        + Vec3::from_array(face[2].normal) * w.z)
                        .normalize_or_zero();
                }
            }
        }
        if !nearest.is_finite() || normal == Vec3::ZERO {
            return;
        }
        let center = eye + ray * nearest;
        let radius = self.layers[self.relief as usize].radius;
        let u = normal.any_orthonormal_vector() * radius;
        let v = normal.cross(u);
        let vp = camera.view_projection(aspect);
        let mut ring = Vec::with_capacity(65);
        for k in 0..=64 {
            let (s, c) = (k as f32 * std::f32::consts::TAU / 64.).sin_cos();
            let clip = vp * (center + c * u + s * v).extend(1.0);
            if clip.w <= 0.0 {
                return;
            }
            ring.push(egui::pos2(
                rect.center().x + rect.width() * 0.5 * clip.x / clip.w,
                rect.center().y - rect.height() * 0.5 * clip.y / clip.w,
            ));
        }
        let painter = ui.painter().with_clip_rect(rect);
        painter.add(egui::Shape::line(
            ring.clone(),
            egui::Stroke::new(3.0_f32, egui::Color32::from_black_alpha(155)),
        ));
        painter.add(egui::Shape::line(
            ring,
            egui::Stroke::new(1.4_f32, egui::Color32::from_rgb(147, 245, 227)),
        ));
        painter.circle_filled(pos, 1.8, egui::Color32::WHITE);
    }
    fn panel(&mut self, ui: &mut egui::Ui, standalone_save: bool) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.relief, false, "Форма");
            ui.selectable_value(&mut self.relief, true, "Рельеф");
        });
        let s = &mut self.layers[self.relief as usize];
        egui::ComboBox::from_label("Кисть")
            .selected_text(match s.brush {
                Brush::Move => "Сдвиг",
                Brush::Inflate => "Объём",
                Brush::Flatten => "Вдавить",
                Brush::Smooth => "Восстановить",
            })
            .show_ui(ui, |ui| {
                for (b, n) in [
                    (Brush::Move, "Сдвиг"),
                    (Brush::Inflate, "Объём"),
                    (Brush::Flatten, "Вдавить"),
                    (Brush::Smooth, "Восстановить"),
                ] {
                    ui.selectable_value(&mut s.brush, b, n);
                }
            });
        ui.add(egui::Slider::new(&mut s.radius, 0.04..=0.45).text("Радиус"));
        ui.add(egui::Slider::new(&mut s.strength, 0.02..=1.0).text("Сила"));
        ui.label(self.pressure.map_or_else(
            || "Нажим: мышь / нет сигнала".into(),
            |f| format!("Нажим: {:.0}%", f * 100.0),
        ));
        ui.horizontal(|ui| {
            if ui
                .add_enabled(s.can_undo(), egui::Button::new("Отменить"))
                .clicked()
            {
                changed |= s.undo();
            }
            if ui
                .add_enabled(s.can_redo(), egui::Button::new("Повторить"))
                .clicked()
            {
                changed |= s.redo();
            }
            if standalone_save && ui.button("Сохранить").clicked() {
                self.status = match s.save() {
                    Ok(()) => "Слой сохранён".into(),
                    Err(e) => e,
                };
            }
        });
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
        changed
    }
}

impl Model {
    fn start_paint(&mut self, eye: Vec3, ray: Vec3) {
        self.contact = None;
        let base = self.posed_body();
        let layer = self.paint.relief as usize;
        let mut preview = base.clone();
        if layer == 1 && !self.paint.layers[1].drivers.is_empty() {
            for (p, d) in preview
                .iter_mut()
                .zip(self.paint.offsets(&self.rig, 1, base.len()))
            {
                *p += d;
            }
        }
        self.paint.smooth_target = if layer == 1 { base.clone() } else { self.base_body() };
        self.paint.base = base;
        if self.paint.sim.is_none() {
            self.paint.sim = Some(crate::physics::Simulation::imported(self.author_surface()));
        }
        let sim = self.paint.sim.as_mut().unwrap();
        sim.set_imported_support(preview);
        sim.reset();
        let s = &self.paint.layers[layer];
        self.paint.stroke = Stroke::new(sim, eye, ray, -ray, s.brush, s.radius, s.strength);
    }
    fn preview_paint(&mut self, eye: Vec3, ray: Vec3, force: f32, dt: f32) {
        let s = &self.paint.layers[self.paint.relief as usize];
        let stroke = self.paint.stroke.as_mut().unwrap();
        stroke.set_strength(s.strength * force);
        let sim = self.paint.sim.as_mut().unwrap();
        stroke.preview(
            sim,
            eye,
            ray,
            dt,
            &self.paint.smooth_target,
            self.paint.relief,
        );
        if self.paint.relief {
            self.mesh.update(
                &self.surface,
                &self.paint.base,
                &self.gravity.weights,
                false,
            );
            self.mesh.apply_skin_shading(
                &self.surface,
                &self.paint.base,
                Some(&sim.positions),
                None,
            );
        } else {
            self.mesh
                .update(&self.surface, &sim.positions, &self.gravity.weights, false);
            self.paint.shade(
                &self.rig,
                &self.surface,
                &mut self.mesh,
                &self.paint.sim.as_ref().unwrap().positions,
            );
        }
    }
    fn finish_paint(&mut self, commit: bool) {
        if self.record_paint(commit) && !self.paint.relief {
            self.pose();
        } else {
            self.refresh_published_mesh();
        }
    }

    fn record_paint(&mut self, commit: bool) -> bool {
        let stroke = self.paint.stroke.take().unwrap();
        let changes = stroke.finish(&mut self.paint.sim.as_mut().unwrap().positions, commit);
        if changes.is_empty() {
            return false;
        }
        let Some(local) = self.rig.unpose_sculpt(&changes) else { return false; };
        self.paint.layers[self.paint.relief as usize].record_driver(self.rig.driver_pose(), &local);
        true
    }
}
