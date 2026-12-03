use super::*;

impl Editor {
    pub(super) fn elements(&self) -> Vec<Vec<usize>> {
        let part = &self.parts[self.active];
        match self.element {
            Element::Bone => Vec::new(),
            Element::Vertex => (0..part.points.len()).map(|i| vec![i]).collect(),
            Element::Edge => part.bone.edges.iter().map(|edge| edge.to_vec()).collect(),
            Element::Face => part
                .bone
                .quads
                .iter()
                .map(|q| q.to_vec())
                .chain(part.profile.triangles.iter().map(|t| t.to_vec()))
                .collect(),
        }
    }

    pub(super) fn update_selected_points(&mut self) {
        self.selected.fill(false);
        let elements = self.elements();
        for points in self.marked.iter().filter_map(|&id| elements.get(id)) {
            for &point in points {
                self.selected[point] = true;
            }
        }
    }

    pub(super) fn select_all(&mut self, chosen: bool) {
        if self.element == Element::Bone {
            if !self.display.isolate || !chosen {
                self.objects.fill(chosen);
            }
        } else {
            self.marked = if chosen {
                (0..self.elements().len()).collect()
            } else {
                Vec::new()
            };
            self.selected.fill(chosen);
        }
    }

    pub(super) fn select_box(&mut self, viewport: Rect, bounds: Rect, add: bool) {
        if !self.display.polygonal {
            return;
        }
        let depth = (!self.display.in_front && self.display.opacity > 0.0).then_some(&self.surface);
        let camera = &self.camera;
        let inside = |point| {
            screen(camera, viewport, point).is_some_and(|p| bounds.contains(p))
                && skeleton_display::visible(camera.visibility_eye(point), point, depth)
        };
        if self.element == Element::Bone {
            let mut active = None;
            for (id, (part, selected)) in self.parts.iter().zip(&mut self.objects).enumerate() {
                if self.display.isolate && !*selected {
                    continue;
                }
                let hit = part.points.iter().copied().any(inside);
                *selected = hit || (add && *selected);
                if *selected {
                    active = Some(id);
                }
            }
            if let Some(id) = active {
                self.activate(id);
            }
        } else {
            if !add {
                self.marked.clear();
            }
            let points = &self.parts[self.active].points;
            for (id, element) in self.elements().into_iter().enumerate() {
                let center =
                    element.iter().map(|&i| points[i]).sum::<Vec3>() / element.len() as f32;
                if inside(center) && !self.marked.contains(&id) {
                    self.marked.push(id);
                }
            }
            self.update_selected_points();
        }
    }

    fn view_axis(&mut self, yaw: f32, pitch: f32) {
        self.camera.orient(yaw, pitch);
        self.camera.orthographic = true;
    }

    fn focus(&mut self) {
        if let Some(center) = self.selection_center() {
            let editor: &Editor = self;
            let radius = self
                .parts
                .iter()
                .enumerate()
                .flat_map(|(id, part)| {
                    part.points
                        .iter()
                        .enumerate()
                        .filter(move |(point, _)| editor.is_selected(id, *point))
                        .map(move |(_, p)| p.distance(center))
                })
                .fold(0.0, f32::max);
            self.camera.frame(center, radius);
        }
    }

    fn camera_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Спереди").clicked() {
                self.view_axis(0.0, 0.0);
            }
            if ui.button("Сзади").clicked() {
                self.view_axis(std::f32::consts::PI, 0.0);
            }
            if ui.button("Сбоку").clicked() {
                self.view_axis(std::f32::consts::FRAC_PI_2, 0.0);
            }
            if ui.button("Сверху").clicked() {
                self.view_axis(0.0, std::f32::consts::FRAC_PI_2);
            }
            if ui
                .button(if self.camera.orthographic {
                    "Ортография"
                } else {
                    "Перспектива"
                })
                .clicked()
            {
                self.camera.orthographic = !self.camera.orthographic;
            }
            if ui
                .add_enabled(
                    self.selection_center().is_some(),
                    egui::Button::new("К выделению"),
                )
                .clicked()
            {
                self.focus();
            }
        });
    }

    fn keyboard(&mut self, ctx: &egui::Context, start: Pos2, viewport: egui::Id) {
        if ctx.wants_keyboard_input() && !ctx.memory(|m| m.has_focus(viewport)) {
            return;
        }
        let key = |k| ctx.input(|i| i.key_pressed(k));
        let modifiers = ctx.input(|i| i.modifiers);
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::Tab)) {
            self.snap.enabled = !self.snap.enabled;
        }
        if let Some(gesture) = &mut self.gesture {
            if modifiers.command || modifiers.alt {
                return;
            }
            for (axis, k) in [
                (Axis::X, egui::Key::X),
                (Axis::Y, egui::Key::Y),
                (Axis::Z, egui::Key::Z),
            ] {
                if key(k) {
                    gesture.axis = (gesture.axis != Some(axis)).then_some(axis);
                    gesture.plane = None;
                }
            }
            if key(egui::Key::Backspace) {
                gesture.number.pop();
            }
            ctx.input(|i| {
                for event in &i.events {
                    if let egui::Event::Text(text) = event {
                        gesture.number.extend(
                            text.chars()
                                .filter(|c| "0123456789-+.,".contains(*c))
                                .take(15usize.saturating_sub(gesture.number.len())),
                        );
                    }
                }
            });
            return;
        }
        if modifiers.alt {
            if key(egui::Key::Z) {
                self.display.in_front = !self.display.in_front;
            }
            return;
        }
        if modifiers.command {
            if key(egui::Key::Z) {
                self.history(modifiers.shift);
            }
            if key(egui::Key::Y) {
                self.history(true);
            }
            return;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Tab)) {
            self.set_element(if self.element == Element::Bone {
                self.edit_element
            } else {
                Element::Bone
            });
        }
        if key(egui::Key::Q) {
            self.show_gizmo = false;
        }
        if key(egui::Key::A) {
            self.select_all(true);
        }
        if key(egui::Key::B) {
            self.box_select = true;
        }
        if key(egui::Key::Escape) {
            self.box_select = false;
            self.drag_box = None;
        }
        if modifiers.shift && key(egui::Key::D) && self.duplicate_objects() {
            self.start(start, Transform::Move, None, false);
            if let Some(gesture) = &mut self.gesture {
                gesture.duplicate_move = true;
            }
        }
        if self.element != Element::Bone {
            for (element, k) in [
                (Element::Vertex, egui::Key::Num1),
                (Element::Edge, egui::Key::Num2),
                (Element::Face, egui::Key::Num3),
            ] {
                if key(k) {
                    self.set_element(element);
                }
            }
        } else {
            if key(egui::Key::Num1) {
                self.view_axis(
                    if modifiers.shift {
                        std::f32::consts::PI
                    } else {
                        0.0
                    },
                    0.0,
                );
            }
            if key(egui::Key::Num3) {
                self.view_axis(std::f32::consts::FRAC_PI_2, 0.0);
            }
        }
        if key(egui::Key::Num7) {
            self.view_axis(0.0, std::f32::consts::FRAC_PI_2);
        }
        if key(egui::Key::Num5) {
            self.camera.orthographic = !self.camera.orthographic;
        }
        if key(egui::Key::Period) {
            self.focus();
        }
        if self.gesture.is_none() {
            for (transform, k) in [
                (Transform::Move, egui::Key::G),
                (Transform::Rotate, egui::Key::R),
                (Transform::Scale, egui::Key::S),
            ] {
                if key(k) {
                    self.tool = transform;
                    self.show_gizmo = true;
                    self.start(start, transform, None, false);
                }
            }
        }
    }

    pub(super) fn viewport(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.add_enabled_ui(self.gesture.is_none(), |ui| self.camera_toolbar(ui));
        let size = ui.available_size() - egui::vec2(0.0, 28.0);
        if size.x < 1.0 || size.y < 1.0 {
            return;
        }
        let (rect, view) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        if self.exit_dialog {
            self.draw(ui, rect);
            return;
        }
        let delta = ctx.input(|i| i.pointer.delta());
        let modifiers = ctx.input(|i| i.modifiers);
        let pointer = ctx.pointer_latest_pos();
        if self.gesture.is_none() {
            if view.dragged_by(egui::PointerButton::Middle) {
                if modifiers.shift {
                    self.camera.pan(Vec2::new(delta.x, delta.y), rect.height());
                } else {
                    self.camera.orbit(Vec2::new(delta.x, delta.y));
                }
            }
            if view.hovered() {
                self.camera.zoom(ui.input(|i| i.raw_scroll_delta.y));
            }
        }
        if view.hovered() && ctx.input(|i| i.pointer.primary_pressed()) {
            view.request_focus();
        }
        self.keyboard(&ctx, pointer.unwrap_or(rect.center()), view.id);
        let mut box_used = self.box_select;
        if self.box_select && view.drag_started_by(egui::PointerButton::Primary) {
            self.drag_box = ctx.input(|i| i.pointer.press_origin());
        }
        if view.drag_stopped_by(egui::PointerButton::Primary) {
            if let Some(a) = self.drag_box.take() {
                if let Some(b) = pointer {
                    self.select_box(rect, Rect::from_two_pos(a, b), modifiers.shift);
                }
                self.box_select = false;
                box_used = true;
            }
        }
        if !box_used
            && self.gesture.is_none()
            && ctx.input(|i| i.pointer.primary_pressed())
            && view.hovered()
            && !self.picking_region
        {
            if let Some((p, handle)) =
                pointer.and_then(|p| self.pick_gizmo(rect, p).map(|h| (p, h)))
            {
                self.start(
                    p,
                    self.tool,
                    if let Handle::Axis(axis) = handle {
                        Some(axis)
                    } else {
                        None
                    },
                    true,
                );
                if let (Handle::Plane(axis), Some(gesture)) = (handle, &mut self.gesture) {
                    gesture.plane = Some(axis);
                }
            }
        }
        if self.gesture.is_some() {
            let cancel = ctx.input(|i| {
                i.key_pressed(egui::Key::Escape)
                    || i.pointer.button_pressed(egui::PointerButton::Secondary)
                    || !i.focused
            });
            if cancel {
                let previous = self.gesture.take().unwrap().before;
                self.restore(previous);
                self.status = "Операция отменена.".into();
            } else {
                if let Some(p) = pointer {
                    self.update_gesture(rect, p, modifiers.shift);
                }
                let gesture = self.gesture.as_ref().unwrap();
                let accept = ctx.input(|i| {
                    i.key_pressed(egui::Key::Enter)
                        || (gesture.button_drag && i.pointer.primary_released())
                        || (!gesture.button_drag && view.hovered() && i.pointer.primary_pressed())
                });
                if accept {
                    if gesture.number.is_empty()
                        || gesture
                            .number
                            .replace(',', ".")
                            .parse::<f32>()
                            .is_ok_and(f32::is_finite)
                    {
                        let gesture = self.gesture.take().unwrap();
                        let previous =
                            if gesture.duplicate_move && !self.matches_snapshot(&gesture.before) {
                                self.undo.pop().unwrap_or(gesture.before)
                            } else {
                                gesture.before
                            };
                        self.commit(previous);
                    } else {
                        self.status = "Проверьте введённое число.".into();
                    }
                }
            }
        } else if !box_used && view.clicked_by(egui::PointerButton::Primary) {
            if let Some(p) = pointer {
                if self.picking_region {
                    let (origin, ray) = self.ray(rect, p);
                    self.chosen_region = self.surface.ray(origin, ray, 50.0, None);
                    self.picking_region = false;
                    self.status = if self.chosen_region.is_some() {
                        "Участок выбран."
                    } else {
                        "Луч вне поверхности."
                    }
                    .into();
                } else {
                    self.pick(rect, p, modifiers.shift);
                }
            }
        }
        self.draw(ui, rect);
        if let Some(gesture) = &self.gesture {
            ui.small(format!(
                "Enter — применить · Esc — отменить · Shift — точно    {}",
                gesture.number
            ));
        } else if self.box_select {
            ui.small("Проведите рамку ЛКМ · Shift — добавить · Esc — отменить");
        } else {
            ui.small("ЛКМ — выбор · СКМ — вращение · Shift+СКМ — сдвиг · B — рамка");
        }
    }
}
