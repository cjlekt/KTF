use std::collections::{BTreeMap, BTreeSet};

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2,
};

use super::anatomy_project::{
    Activation, BoneId, Data, Graph, Interpolation, Kind, Link, Motion, Node, NodeId, Unit,
};

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Bone => "Кость",
            Self::Pose => "Положения",
            Self::Condition => "Условие",
            Self::Response => "Реакция",
            Self::Connection => "Соединение",
            Self::Curve => "Кривая",
        }
    }

    fn color(self) -> Color32 {
        let [r, g, b] = match self {
            Self::Bone => [206, 166, 107],
            Self::Pose => [172, 142, 230],
            Self::Condition => [112, 163, 232],
            Self::Response => [229, 141, 130],
            Self::Connection => [109, 190, 143],
            Self::Curve => [106, 188, 193],
        };
        Color32::from_rgb(r, g, b)
    }

    fn ports(self) -> [bool; 2] {
        [
            matches!(
                self,
                Self::Condition | Self::Pose | Self::Connection | Self::Response
            ),
            self != Self::Response,
        ]
    }
}

pub(super) enum Action {
    Restore(NodeId, usize),
}

pub(super) struct Canvas {
    pub focused: Option<NodeId>,
    output: Option<NodeId>,
    wire_press: Option<(NodeId, Pos2)>,
    pan: Vec2,
    zoom: f32,
    fit_pending: bool,
    drag_node: Option<NodeId>,
    pub message: String,
}

impl Default for Canvas {
    fn default() -> Self {
        Self {
            focused: None,
            output: None,
            wire_press: None,
            pan: Vec2::ZERO,
            zoom: 0.84,
            fit_pending: false,
            drag_node: None,
            message: String::new(),
        }
    }
}

impl Canvas {
    pub fn fit_visible(&mut self) {
        self.fit_pending = true;
    }

    pub fn reset_view(&mut self, graph: &Graph, visible: &BTreeSet<NodeId>) {
        let offset = visible
            .iter()
            .map(|id| Vec2::from(graph.nodes[id].xy))
            .reduce(|a, b| a.min(b))
            .unwrap_or_default();
        self.pan = -offset * self.zoom;
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        graph: &mut Graph,
        visible: &BTreeSet<NodeId>,
        labels: &BTreeMap<BoneId, String>,
        slot: Option<(NodeId, usize)>,
    ) -> (bool, Option<Action>) {
        let (rect, background) = ui.allocate_exact_size(
            ui.available_size().max(Vec2::new(1., 40.)),
            Sense::click_and_drag(),
        );
        if std::mem::take(&mut self.fit_pending) {
            let bounds = visible
                .iter()
                .map(|id| {
                    let node = &graph.nodes[id];
                    Rect::from_min_size(Pos2::from(node.xy), card_size(node))
                })
                .reduce(|a, b| a.union(b));
            if let Some(bounds) = bounds {
                let size = (rect.size() - Vec2::splat(36.)).max(Vec2::splat(1.));
                self.zoom = (size.x / bounds.width())
                    .min(size.y / bounds.height())
                    .clamp(0.25, 1.);
                self.pan = (rect.size() - bounds.size() * self.zoom) * 0.5
                    - bounds.min.to_vec2() * self.zoom
                    - Vec2::splat(18.);
            }
        }
        let mut changed = false;
        let mut action = None;
        if self.focused.is_some_and(|id| !visible.contains(&id)) {
            self.focused = None;
        }
        if self.output.is_some_and(|id| !visible.contains(&id)) {
            self.output = None;
            self.wire_press = None;
        }
        let pointer = ui.input(|i| i.pointer.hover_pos());
        if let Some(pointer) = pointer.filter(|p| rect.contains(*p)) {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0. {
                let zoom = (self.zoom * (scroll * 0.004).exp()).clamp(0.25, 1.65);
                self.pan =
                    pointer - rect.min - (pointer - rect.min - self.pan) * (zoom / self.zoom);
                self.zoom = zoom;
            }
        }
        if background.dragged_by(egui::PointerButton::Middle)
            || (self.wire_press.is_none() && background.dragged_by(egui::PointerButton::Primary))
        {
            self.pan += background.drag_delta();
        }
        if background.clicked() {
            self.focused = None;
            self.output = None;
            self.message.clear();
        }
        let painter = ui.painter().with_clip_rect(rect);
        painter.rect_filled(rect, 5., Color32::from_rgb(25, 27, 32));
        let spacing = 23. * self.zoom;
        let origin = rect.min + self.pan + Vec2::splat(18.);
        let offset = origin - rect.min;
        let dot = Vec2::new(offset.x.rem_euclid(spacing), offset.y.rem_euclid(spacing));
        for column in 0..=(rect.width() / spacing) as u32 {
            for row in 0..=(rect.height() / spacing) as u32 {
                painter.circle_filled(
                    rect.min + dot + Vec2::new(column as f32, row as f32) * spacing,
                    0.85,
                    Color32::from_rgb(53, 56, 64),
                );
            }
        }
        if visible.is_empty() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Выберите кости в сцене",
                FontId::proportional(14.),
                Color32::GRAY,
            );
        }
        let card = |id: NodeId| {
            let node = &graph.nodes[&id];
            Rect::from_min_size(
                origin + Vec2::from(node.xy) * self.zoom,
                card_size(node) * self.zoom,
            )
        };
        let cards: BTreeMap<_, _> = visible.iter().map(|&id| (id, card(id))).collect();
        let ports = |card: Rect| {
            [card.left_top(), card.right_top()].map(|p| p + egui::vec2(0., 22. * self.zoom))
        };
        let port_rect = |point| {
            Rect::from_center_size(point, Vec2::splat((17. * self.zoom).clamp(10., 15.)))
                .intersect(rect)
        };
        let mut items: Vec<_> = cards.iter().collect();
        items.sort_by_key(|(&id, _)| Some(id) == self.focused);
        let port_at = |pos, index| {
            if !ui.is_enabled() || ui.ctx().layer_id_at(pos) != Some(ui.layer_id()) {
                return None;
            }
            items.iter().rev().find_map(|&(&id, &card)| {
                (graph.nodes[&id].data.kind().ports()[index]
                    && port_rect(ports(card)[index]).contains(pos))
                .then_some(id)
            })
        };
        // A short native drag can deliver down, motion and up together in one frame.
        // Use the event coordinates, including the release position under pointer capture.
        let mut connect = None;
        let pointer_events = ui.input(|input| {
            input
                .events
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        egui::Event::PointerButton { .. } | egui::Event::PointerGone
                    )
                })
                .cloned()
                .collect::<Vec<_>>()
        });
        for event in pointer_events {
            if let egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                ..
            } = event
            {
                if pressed {
                    self.wire_press = port_at(pos, 1).map(|id| (id, pos));
                } else if let Some((from, start)) = self.wire_press.take() {
                    if start.distance(pos) >= 6. {
                        connect = port_at(pos, 0).map(|to| Link { from, to });
                        self.output = None;
                        self.message.clear();
                    }
                }
            } else if matches!(event, egui::Event::PointerGone) {
                self.wire_press = None;
            }
        }
        let line = |a: Pos2, b: Pos2, color: Color32| {
            let dx = ((b.x - a.x).abs() * 0.52).max(28.);
            painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
                [a, a + egui::vec2(dx, 0.), b - egui::vec2(dx, 0.), b],
                false,
                Color32::TRANSPARENT,
                Stroke::new(2_f32, color),
            ));
        };
        for link in &graph.links {
            if let Some((from, to)) = cards.get(&link.from).zip(cards.get(&link.to)) {
                line(
                    ports(*from)[1],
                    ports(*to)[0],
                    graph.nodes[&link.from].data.kind().color(),
                );
            }
        }
        let active_output = self.wire_press.map(|(id, _)| id).or(self.output);
        if let Some((from, cursor)) = active_output.and_then(|id| cards.get(&id)).zip(pointer) {
            line(ports(*from)[1], cursor, Color32::LIGHT_BLUE);
        }
        let mut delete = None;
        let mut remove_links = Vec::new();
        for (&id, &card) in items {
            if !card.expand(9.).intersects(rect) {
                continue;
            }
            let node = &mut graph.nodes.get_mut(&id).unwrap();
            let kind = node.data.kind();
            let accent = kind.color();
            let heading = Rect::from_min_size(card.min, Vec2::new(card.width(), 30. * self.zoom));
            let response = ui.interact(
                heading.intersect(rect),
                ui.id().with(("node", id)),
                Sense::click_and_drag(),
            );
            if response.drag_started_by(egui::PointerButton::Primary) {
                self.drag_node = Some(id);
                self.focused = Some(id);
            }
            if self.drag_node == Some(id) && response.dragged_by(egui::PointerButton::Primary) {
                let movement = Vec2::from(node.xy) + response.drag_delta() / self.zoom;
                node.xy = movement.into();
                changed = true;
            }
            if response.drag_stopped() && self.drag_node == Some(id) {
                self.drag_node = None;
            }
            if response.clicked() || response.secondary_clicked() {
                self.focused = Some(id);
            }
            if response.double_clicked() {
                node.collapsed = !node.collapsed;
                changed = true;
            }
            response.context_menu(|ui| {
                if ui
                    .button(if node.collapsed {
                        "Развернуть"
                    } else {
                        "Свернуть"
                    })
                    .clicked()
                {
                    node.collapsed = !node.collapsed;
                    changed = true;
                    ui.close_menu();
                }
                for link in graph
                    .links
                    .iter()
                    .filter(|link| link.from == id || link.to == id)
                {
                    let other = if link.from == id { link.to } else { link.from };
                    if ui
                        .button(format!("Удалить связь с нодой #{}", other + 1))
                        .clicked()
                    {
                        remove_links.push(*link);
                        ui.close_menu();
                    }
                }
                if ui.button("Удалить ноду").clicked() {
                    delete = Some(id);
                    ui.close_menu();
                }
            });
            painter.rect(
                card,
                6.,
                Color32::from_rgb(33, 36, 44),
                Stroke::new(
                    if self.focused == Some(id) {
                        2_f32
                    } else {
                        1_f32
                    },
                    accent.gamma_multiply(0.72),
                ),
                StrokeKind::Inside,
            );
            painter.rect_filled(
                heading,
                CornerRadius {
                    nw: 6,
                    ne: 6,
                    sw: 0,
                    se: 0,
                },
                accent.gamma_multiply(0.29),
            );
            painter.text(
                heading.left_center() + egui::vec2(12., 0.) * self.zoom,
                Align2::LEFT_CENTER,
                kind.label(),
                FontId::proportional(14. * self.zoom),
                Color32::WHITE,
            );
            if !node.collapsed {
                let body = card.min + egui::vec2(11., 43.) * self.zoom;
                match &node.data {
                    Data::Pose { poses } => {
                        let start = slot
                            .filter(|(node, _)| *node == id)
                            .map_or(0, |(_, i)| i.saturating_sub(2));
                        for (i, saved) in poses.slots.iter().enumerate().skip(start).take(3) {
                            let tile = Rect::from_min_size(
                                body + egui::vec2(52. * (i - start) as f32, -4.) * self.zoom,
                                egui::vec2(47., 32.) * self.zoom,
                            );
                            let active = slot == Some((id, i));
                            let hit = ui.interact(
                                tile.intersect(rect),
                                ui.id().with(("pose", id, i)),
                                Sense::click(),
                            );
                            if hit.clicked() {
                                self.focused = Some(id);
                                action = Some(Action::Restore(id, i));
                            }
                            hit.on_hover_text(if saved.bones.is_empty() {
                                "Положение не записано"
                            } else {
                                "Восстановить положение"
                            });
                            painter.rect(
                                tile,
                                4.,
                                Color32::from_rgb(43, 46, 55),
                                Stroke::new(
                                    1_f32,
                                    if active {
                                        accent
                                    } else {
                                        Color32::from_gray(75)
                                    },
                                ),
                                StrokeKind::Inside,
                            );
                            painter.text(
                                tile.center(),
                                Align2::CENTER_CENTER,
                                format!("{:.0}{}", saved.parameter, poses.unit.label()),
                                FontId::proportional(11.5 * self.zoom),
                                if saved.bones.is_empty() {
                                    Color32::GRAY
                                } else {
                                    Color32::WHITE
                                },
                            );
                        }
                    }
                    data => {
                        let caption = match data {
                            Data::Bone { bone } => labels[bone].clone(),
                            Data::Connection { .. } => "A / B · зависимости".into(),
                            Data::Condition { motion, axis, .. } => {
                                format!("{} · {}", motion.label(), ["X", "Y", "Z"][*axis as usize])
                            }
                            Data::Response { motion, .. } => motion.label().into(),
                            Data::Curve { interpolation, .. } => interpolation.label().into(),
                            Data::Pose { .. } => unreachable!(),
                        };
                        painter.with_clip_rect(card.intersect(rect)).text(
                            body,
                            Align2::LEFT_TOP,
                            caption,
                            FontId::proportional(12. * self.zoom),
                            Color32::from_gray(201),
                        );
                    }
                }
            }
            for (i, point) in ports(card).into_iter().enumerate() {
                if !kind.ports()[i] || !rect.expand(5.).contains(point) {
                    continue;
                }
                let hit = ui.interact(
                    port_rect(point),
                    ui.id().with(("port", id, i)),
                    if i == 1 {
                        Sense::click_and_drag()
                    } else {
                        Sense::click()
                    },
                );
                let under_pointer =
                    pointer.is_some_and(|pointer| port_rect(point).contains(pointer));
                let lit = hit.hovered()
                    || (i == 1 && active_output == Some(id))
                    || (i == 0 && self.wire_press.is_some() && under_pointer);
                painter.circle_filled(point, if lit { 5.6 } else { 4.3 }, accent);
                if i == 1 && hit.clicked() {
                    self.output = Some(id);
                    self.message = "Выберите вход другой ноды".into();
                } else if i == 0 && hit.clicked() && connect.is_none() {
                    connect = self.output.map(|from| Link { from, to: id });
                }
                hit.on_hover_text(if i == 1 {
                    "Выход. Перетащите провод или нажмите, затем выберите вход."
                } else {
                    match kind {
                        Kind::Condition => "Вход условия: кость-источник",
                        Kind::Pose => "Вход положений: одно или несколько условий",
                        Kind::Response => "Вход реакции: условия, положения или соединение",
                        _ => "Вход соединения: кости, условия, положения или кривая",
                    }
                });
            }
        }
        if connect.is_some() {
            self.output = None;
            self.message.clear();
        }
        if let Some(link) = connect {
            match graph.connect(link.from, link.to) {
                Ok(()) => {
                    self.message.clear();
                    changed = true;
                }
                Err(error) => self.message = error.into(),
            }
        }
        for link in remove_links {
            changed |= graph.links.remove(&link);
        }
        if let Some(id) = delete {
            graph.remove(id);
            self.focused = None;
            changed = true;
        }
        (changed, action)
    }
}

fn card_size(node: &Node) -> Vec2 {
    let height = if node.collapsed {
        30.
    } else if node.data.kind() == Kind::Pose {
        86.
    } else {
        64.
    };
    Vec2::new(175., height)
}

impl Motion {
    fn label(self) -> &'static str {
        match self {
            Self::Rotation => "Вращение",
            Self::Translation => "Перемещение",
            Self::Distortion => "Искажение",
        }
    }

    fn unit(self) -> &'static str {
        match self {
            Self::Rotation => "°",
            Self::Translation => "мм",
            Self::Distortion => "%",
        }
    }
}

impl Interpolation {
    fn label(self) -> &'static str {
        match self {
            Self::Linear => "Линейная",
            Self::Smooth => "Плавная",
            Self::Custom => "Пользовательская",
        }
    }
}

pub(super) fn bone_picker(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash,
    bone: &mut BoneId,
    labels: &BTreeMap<BoneId, String>,
) -> bool {
    let before = *bone;
    egui::ComboBox::from_id_salt(id)
        .selected_text(&labels[bone])
        .show_ui(ui, |ui| {
            for (&id, label) in labels {
                ui.selectable_value(bone, id, label);
            }
        });
    *bone != before
}

fn motion_controls(
    ui: &mut egui::Ui,
    motion: &mut Motion,
    axis: &mut u8,
    positive: &mut bool,
    distortion: bool,
) -> bool {
    let mut changed = false;
    egui::ComboBox::from_id_salt("motion")
        .selected_text(motion.label())
        .show_ui(ui, |ui| {
            for value in [Motion::Rotation, Motion::Translation, Motion::Distortion] {
                if value != Motion::Distortion || distortion {
                    changed |= ui.selectable_value(motion, value, value.label()).changed();
                }
            }
        });
    ui.horizontal_wrapped(|ui| {
        for (i, name) in ["X", "Y", "Z"].into_iter().enumerate() {
            changed |= ui.selectable_value(axis, i as u8, name).changed();
        }
        ui.separator();
        changed |= ui.selectable_value(positive, true, "+").changed();
        changed |= ui.selectable_value(positive, false, "−").changed();
    });
    changed
}

pub(super) fn settings(
    ui: &mut egui::Ui,
    data: &mut Data,
    labels: &BTreeMap<BoneId, String>,
    wired_source: Option<BoneId>,
) -> bool {
    let mut changed = false;
    match data {
        Data::Condition {
            source,
            motion,
            axis,
            positive,
            start,
            end,
            activation,
        } => {
            ui.label("Кость-источник");
            if let Some(bone) = wired_source {
                ui.strong(&labels[&bone])
                    .on_hover_text("Источник задан входной связью");
            } else {
                changed |= bone_picker(ui, "source", source, labels);
            }
            changed |= motion_controls(ui, motion, axis, positive, false);
            let label = |activation| match activation {
                Activation::InRange => "В диапазоне",
                Activation::Above => "От начального",
                Activation::Below => "До конечного",
            };
            egui::ComboBox::from_id_salt("activation")
                .selected_text(label(*activation))
                .show_ui(ui, |ui| {
                    for value in [Activation::InRange, Activation::Above, Activation::Below] {
                        changed |= ui
                            .selectable_value(activation, value, label(value))
                            .changed();
                    }
                });
            ui.horizontal_wrapped(|ui| {
                changed |= ui
                    .add(
                        egui::DragValue::new(start)
                            .prefix("От ")
                            .suffix(motion.unit()),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::DragValue::new(end)
                            .prefix("До ")
                            .suffix(motion.unit()),
                    )
                    .changed();
            });
        }
        Data::Response {
            target,
            motion,
            axis,
            positive,
            magnitude,
        } => {
            ui.label("Кость-получатель");
            changed |= bone_picker(ui, "target", target, labels);
            changed |= motion_controls(ui, motion, axis, positive, true);
            changed |= ui
                .add(
                    egui::DragValue::new(magnitude)
                        .prefix("Величина ")
                        .suffix(motion.unit())
                        .range(0.0..=100_000.0),
                )
                .changed();
        }
        Data::Connection { bones, points } => {
            for (&bone, point) in bones.iter().zip(points) {
                ui.horizontal_wrapped(|ui| {
                    ui.label(&labels[&bone]);
                    changed |= ui.selectable_value(point, 0, "A").changed();
                    changed |= ui.selectable_value(point, 1, "B").changed();
                });
            }
        }
        Data::Curve {
            interpolation,
            midpoint,
        } => {
            egui::ComboBox::from_id_salt("curve")
                .selected_text(interpolation.label())
                .show_ui(ui, |ui| {
                    for value in [
                        Interpolation::Linear,
                        Interpolation::Smooth,
                        Interpolation::Custom,
                    ] {
                        changed |= ui
                            .selectable_value(interpolation, value, value.label())
                            .changed();
                    }
                });
            if *interpolation == Interpolation::Custom {
                changed |= ui
                    .add(egui::Slider::new(midpoint, 0.0..=1.0).text("Середина"))
                    .changed();
            }
        }
        _ => {}
    }
    changed
}

pub(super) const UNITS: [Unit; 3] = [Unit::Percent, Unit::Degrees, Unit::Millimeters];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anatomy_canvas_fits_visible_cards_without_moving_them() {
        let context = egui::Context::default();
        let mut canvas = Canvas::default();
        let mut graph = Graph::default();
        let first = graph.bone(3, [300., -100.]);
        let last = graph.add(
            Data::Pose {
                poses: Default::default(),
            },
            &[3],
            [810., 235.],
        );
        let visible = graph.visible(&[3]);
        let labels = BTreeMap::from([(3, "Кость".into())]);
        let view = Rect::from_min_size(Pos2::ZERO, Vec2::new(340., 300.));
        canvas.fit_visible();
        let _ = context.run(
            egui::RawInput {
                screen_rect: Some(view),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |ui| {
                        assert!(!canvas.show(ui, &mut graph, &visible, &labels, None).0);
                    });
            },
        );
        assert_eq!(graph.nodes[&first].xy, [300., -100.]);
        assert_eq!(graph.nodes[&last].xy, [810., 235.]);
        for id in visible {
            let node = &graph.nodes[&id];
            let drawn = Rect::from_min_size(
                view.min + canvas.pan + Vec2::splat(18.) + Vec2::from(node.xy) * canvas.zoom,
                card_size(node) * canvas.zoom,
            );
            assert!(view.shrink(8.).contains_rect(drawn));
        }
    }

    #[test]
    fn anatomy_canvas_drags_a_wire_from_bone_to_condition() {
        drag_wire(false);
        drag_wire(true);
    }

    fn drag_wire(batched: bool) {
        let context = egui::Context::default();
        let mut canvas = Canvas::default();
        let mut graph = Graph::default();
        let bone = graph.bone(3, [0., 0.]);
        let condition = graph.add(
            Data::Condition {
                source: 3,
                motion: Motion::Rotation,
                axis: 0,
                positive: true,
                start: 85.,
                end: 95.,
                activation: Activation::InRange,
            },
            &[3],
            [220., 0.],
        );
        let visible = graph.visible(&[3]);
        let labels = BTreeMap::from([(3, "Кость".into())]);
        let mut frame = |events| {
            let _ = context.run(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(700., 500.))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show(ctx, |ui| {
                            canvas.show(ui, &mut graph, &visible, &labels, None);
                        });
                },
            );
        };
        let from = Pos2::new(165., 36.5);
        let to = Pos2::new(203., 36.5);
        let click = |pos, pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: egui::Modifiers::NONE,
        };
        frame(vec![]);
        frame(vec![egui::Event::PointerMoved(from)]);
        if batched {
            frame(vec![
                click(from, true),
                egui::Event::PointerMoved(to),
                click(to, false),
            ]);
        } else {
            frame(vec![click(from, true)]);
            frame(vec![egui::Event::PointerMoved(to)]);
            frame(vec![click(to, false)]);
        }
        assert!(graph.links.contains(&Link {
            from: bone,
            to: condition
        }));
    }
}
