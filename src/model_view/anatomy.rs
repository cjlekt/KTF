use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use eframe::egui::{self, Color32, Rect, Response};
use glam::Vec3;

use super::{
    anatomy_graph::{self as graph_ui, Action, Canvas},
    anatomy_landmarks::BoneLandmarkInput,
    anatomy_project::*,
    skeleton_display::{self, Overlay},
    Model, TouchTool, Viewer,
};
#[path = "anatomy_scene.rs"]
mod scene;
#[path = "anatomy_symmetry.rs"]
mod symmetry;
use symmetry::{MirrorPoint, SurfaceSymmetry};

type Bind = BTreeMap<BoneId, ([Vec3; 2], Joints)>;
const MIRROR_UNAVAILABLE: &str = "На противоположной стороне не найден соответствующий участок сетки.";

#[derive(Clone, Copy, PartialEq)]
enum SceneTool {
    Select,
    Rotate,
    Translate,
    SurfacePoints,
}

#[derive(Clone, Copy, PartialEq)]
enum FileAction {
    Open,
    SaveAs,
    Export,
    Import,
}

impl FileAction {
    fn label(self) -> &'static str {
        match self {
            Self::Open => "Открыть проект",
            Self::SaveAs => "Сохранить как",
            Self::Export => "Экспорт JSON",
            Self::Import => "Импорт модели",
        }
    }
}

pub(super) struct Editor {
    doc: Document,
    bind: Bind,
    labels: BTreeMap<BoneId, String>,
    manual_weights: BTreeMap<usize, BTreeMap<BoneId, f32>>,
    project_path: Option<PathBuf>,
    file: Option<FileAction>,
    file_path: String,
    confirm: bool,
    status: String,
    dirty: bool,
    panel: bool,
    expanded: bool,
    graph: Canvas,
    slot: Option<(NodeId, usize)>,
    experiments_tab: bool,
    proposal: bool,
    comparison: Option<usize>,
    original: bool,
    pub(super) clay: bool,
    pub(super) floor_y: f32,
    pub(super) topology: crate::render::TopologyDisplay,
    pub(super) topology_changed: bool,
    scene_tool: SceneTool,
    drag: Option<(BoneId, usize, egui::Vec2)>,
    selected_surface_point: Option<usize>,
    dragging_surface_point: bool,
    surface_point_symmetry: bool,
    surface_symmetry_cache: Option<SurfaceSymmetry>,
    pose_pending: bool,
    closing: bool,
    close_confirmed: bool,
}

impl Editor {
    fn new(model: Option<&mut Model>) -> Self {
        let components = model.map_or(
            Components {
                contact: true,
                shoulder_assist: true,
                adaptive: true,
                ..Components::default()
            },
            |m| Components {
                contact: true,
                forearm_stop: false,
                marker_contact: false,
                predictive_gap_mm: None,
                contact_search_hint: false,
                folds: m.skin.is_some(),
                preserve_volume: m.rig.preserve_volume,
                shoulder_assist: true,
                adaptive: m.adaptive,
                gravity: m.gravity.strength,
                chest_pressure: m.leg_contact.chest_pressure,
                repulsion: m.leg_contact.repulsion,
                functional_strength: m.rig.functional_girdle_strength().copied(),
            },
        );
        Self {
            doc: Document::new(components),
            bind: BTreeMap::new(),
            labels: BTreeMap::new(),
            manual_weights: BTreeMap::new(),
            project_path: None,
            file: None,
            file_path: String::new(),
            confirm: false,
            status: String::new(),
            dirty: false,
            panel: true,
            expanded: false,
            graph: Canvas::default(),
            slot: None,
            experiments_tab: false,
            proposal: false,
            comparison: None,
            original: false,
            clay: true,
            floor_y: 0.,
            topology: Default::default(),
            topology_changed: false,
            scene_tool: SceneTool::Select,
            drag: None,
            selected_surface_point: None,
            dragging_surface_point: false,
            surface_point_symmetry: false,
            surface_symmetry_cache: None,
            pose_pending: false,
            closing: false,
            close_confirmed: false,
        }
    }

    fn cache_rig(&mut self, model: &Model) {
        self.bind = model
            .rig
            .anatomy_bind()
            .map(|(id, points, local)| (id, (points, local)))
            .collect();
        self.labels = model
            .rig
            .joint_ids
            .iter()
            .map(|&id| (id, model.rig.joint_label(id)))
            .collect();
        self.floor_y = model
            .surface
            .rest
            .iter()
            .map(|p| p.y)
            .reduce(f32::min)
            .unwrap_or(0.);
    }

    pub(super) fn components(&self) -> Components {
        self.doc.current().components
    }
    pub(super) fn dirty(&self) -> bool {
        self.dirty
    }
    pub(super) fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    fn edit(&self, id: BoneId) -> BoneEdit {
        self.doc
            .current()
            .manual
            .get(&id)
            .copied()
            .unwrap_or_default()
    }

    fn joints(&self, id: BoneId) -> Joints {
        self.edit(id).joints_local_mm.unwrap_or(self.bind[&id].1)
    }

    fn store(&mut self, id: BoneId, edit: BoneEdit) {
        if edit == BoneEdit::default() {
            self.doc.current_mut().manual.remove(&id);
        } else {
            self.doc.current_mut().manual.insert(id, edit);
        }
        self.pose_pending = true;
        self.dirty = true;
    }

    fn select(&mut self, bone: Option<BoneId>, add: bool) {
        let before = self.doc.selected.clone();
        if !add {
            self.doc.selected.clear();
        }
        if let Some(id) = bone {
            if let Some(index) = self.doc.selected.iter().position(|&other| other == id) {
                self.doc.selected.remove(index);
            } else {
                self.doc.selected.push(id);
            }
        }
        if self.doc.selected != before {
            self.proposal = self.needs_connection();
            if self.proposal {
                self.preview_bones();
            }
            self.dirty = true;
            self.graph.focused = None;
            self.fit_graph();
        }
    }

    fn needs_connection(&self) -> bool {
        self.doc.selected.len() == 2
            && !self.doc.current().graph.nodes.values().any(|node| {
                matches!(&node.data, Data::Connection { bones, .. }
                if bones.iter().all(|id| self.doc.selected.contains(id)))
            })
    }

    fn preview_bones(&mut self) {
        let selection = self.doc.selected.clone();
        let graph = &mut self.doc.current_mut().graph;
        let mut y = graph
            .visible(&selection)
            .iter()
            .map(|id| &graph.nodes[id])
            .filter(|node| node.xy[0].abs() < 90.)
            .map(|node| node.xy[1] + 105.)
            .fold(0., f32::max);
        for bone in selection {
            let count = graph.nodes.len();
            graph.bone(bone, [0., y]);
            if graph.nodes.len() != count {
                y += 105.;
                self.dirty = true;
            }
        }
    }

    fn fit_graph(&mut self) {
        let graph = &self.doc.current().graph;
        self.graph
            .reset_view(graph, &graph.visible(&self.doc.selected));
    }

    fn add_node(&mut self, kind: Kind) {
        let selected = self.doc.selected.clone();
        let Some(&first) = selected.first() else {
            return;
        };
        let current = &mut self.doc.current_mut().graph;
        let ids = current.visible(&selected);
        let placement = |x: f32, graph: &Graph| {
            let y = ids
                .iter()
                .map(|id| &graph.nodes[id])
                .filter(|node| (node.xy[0] - x).abs() < 90.)
                .map(|node| node.xy[1] + 105.)
                .fold(0., f32::max);
            [x, y]
        };
        let data = match kind {
            Kind::Bone => {
                for id in &selected {
                    current.bone(*id, placement(0., current));
                }
                self.fit_graph();
                self.dirty = true;
                return;
            }
            Kind::Pose => Data::Pose {
                poses: Poses::default(),
            },
            Kind::Condition => Data::Condition {
                source: first,
                motion: Motion::Rotation,
                axis: 0,
                positive: true,
                start: 0.,
                end: 90.,
                activation: Activation::InRange,
            },
            Kind::Response => Data::Response {
                target: selected.get(1).copied().unwrap_or(first),
                motion: Motion::Rotation,
                axis: 0,
                positive: true,
                magnitude: 15.,
            },
            Kind::Connection => {
                let [a, b] = selected.as_slice() else {
                    return;
                };
                Data::Connection {
                    bones: [*a, *b],
                    points: [1, 0],
                }
            }
            Kind::Curve => Data::Curve {
                interpolation: Interpolation::Linear,
                midpoint: 0.5,
            },
        };
        let x = match (self.expanded, kind) {
            (true, Kind::Pose | Kind::Connection) => 394.,
            (true, Kind::Response) => 591.,
            (_, Kind::Condition | Kind::Connection | Kind::Response) => 197.,
            _ => 0.,
        };
        let id = current.add(data, &selected, placement(x, current));
        if kind == Kind::Connection {
            for (row, bone) in selected.iter().enumerate() {
                let from = current.bone(*bone, [0., row as f32 * 105.]);
                current
                    .connect(from, id)
                    .expect("connection owns both bone endpoints");
            }
            self.proposal = false;
        }
        self.graph.focused = Some(id);
        self.slot = (kind == Kind::Pose).then_some((id, 0));
        self.dirty = true;
    }

    fn choose_slot(&mut self, id: NodeId, index: usize) {
        let Some(Node {
            data: Data::Pose { poses },
            ..
        }) = self.doc.current().graph.nodes.get(&id)
        else {
            return;
        };
        let Some(saved) = poses.slots.get(index) else {
            return;
        };
        let bones = saved.bones.clone();
        self.slot = Some((id, index));
        if !bones.is_empty() {
            self.doc.current_mut().restore(&bones);
            self.pose_pending = true;
            self.dirty = true;
        }
    }

    fn snapshot(&self, model: &Model, id: BoneId) -> BonePose {
        let (translation_parent_m, orientation_parent_xyzw) = model.rig.anatomy_local(id);
        BonePose {
            translation_parent_m,
            orientation_parent_xyzw,
            manual: self.edit(id),
            joints_local_mm: self.joints(id),
        }
    }

    fn pose_settings(&mut self, ui: &mut egui::Ui, node: NodeId, model: &Model, settled: bool) {
        let can_record = settled && !self.doc.selected.is_empty();
        let Some(Node {
            data: Data::Pose { poses },
            ..
        }) = self.doc.current_mut().graph.nodes.get_mut(&node)
        else {
            return;
        };
        let mut selection = None;
        egui::ScrollArea::horizontal()
            .id_salt(("pose_row", node))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (i, saved) in poses.slots.iter().enumerate() {
                        let label = egui::RichText::new(format!(
                            "{:.1}{}",
                            saved.parameter,
                            poses.unit.label()
                        ));
                        let label = if saved.bones.is_empty() {
                            label.weak()
                        } else {
                            label.strong()
                        };
                        if ui
                            .selectable_label(self.slot == Some((node, i)), label)
                            .on_hover_text(if saved.bones.is_empty() {
                                "Пустая ячейка"
                            } else {
                                "Восстановить положение"
                            })
                            .clicked()
                        {
                            selection = Some(i);
                        }
                    }
                });
            });
        let mut record = None;
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("unit")
                .selected_text(poses.unit.label())
                .show_ui(ui, |ui| {
                    for unit in graph_ui::UNITS {
                        if ui
                            .selectable_value(&mut poses.unit, unit, unit.label())
                            .changed()
                        {
                            if unit == Unit::Percent {
                                for slot in &mut poses.slots {
                                    slot.parameter = slot.parameter.clamp(0., 100.);
                                }
                            }
                            self.dirty = true;
                        }
                    }
                });
            if ui
                .button("+")
                .on_hover_text("Добавить контрольное положение")
                .clicked()
            {
                let parameter = if poses.unit == Unit::Percent {
                    let mut values: Vec<f32> = poses
                        .slots
                        .iter()
                        .map(|s| s.parameter.clamp(0., 100.))
                        .collect();
                    values.extend([0., 100.]);
                    values.sort_by(f32::total_cmp);
                    values
                        .windows(2)
                        .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))
                        .map_or(0., |pair| (pair[0] + pair[1]) * 0.5)
                } else {
                    poses.slots.last().map_or(0., |slot| slot.parameter + 10.)
                };
                selection = Some(poses.slots.len());
                poses.slots.push(PoseSlot {
                    parameter,
                    bones: BTreeMap::new(),
                });
                self.dirty = true;
            }
            if let Some((_, i)) = self
                .slot
                .filter(|(id, i)| *id == node && *i < poses.slots.len())
            {
                let value = egui::DragValue::new(&mut poses.slots[i].parameter)
                    .speed(0.5)
                    .suffix(poses.unit.label());
                self.dirty |= if poses.unit == Unit::Percent {
                    ui.add(value.range(0.0..=100.0))
                } else {
                    ui.add(value)
                }
                .changed();
                if ui.button("Удалить").clicked() {
                    poses.slots.remove(i);
                    self.slot = None;
                    self.dirty = true;
                } else if ui
                    .add_enabled(
                        can_record,
                        egui::Button::new(if poses.slots[i].bones.is_empty() {
                            "Записать положение"
                        } else {
                            "Перезаписать"
                        }),
                    )
                    .on_disabled_hover_text("Выберите кости и дождитесь завершения расчёта позы")
                    .clicked()
                {
                    record = Some(i);
                }
            }
        });
        if poses.unit == Unit::Percent {
            ui.collapsing("Исходный диапазон движения", |ui| {
                ui.horizontal_wrapped(|ui| {
                    let unit = poses.range_unit;
                    egui::ComboBox::from_id_salt("range_unit")
                        .selected_text(unit.label())
                        .show_ui(ui, |ui| {
                            for value in [Unit::Degrees, Unit::Millimeters] {
                                self.dirty |= ui
                                    .selectable_value(&mut poses.range_unit, value, value.label())
                                    .changed();
                            }
                        });
                    for (label, value) in ["От ", "До "].into_iter().zip(&mut poses.range) {
                        self.dirty |= ui
                            .add(
                                egui::DragValue::new(value)
                                    .prefix(label)
                                    .suffix(unit.label()),
                            )
                            .changed();
                    }
                });
            });
        }
        if let Some(i) = selection {
            self.choose_slot(node, i);
        }
        if let Some(i) = record {
            let bones = self
                .doc
                .selected
                .iter()
                .map(|&id| (id, self.snapshot(model, id)))
                .collect();
            if let Data::Pose { poses } = &mut self
                .doc
                .current_mut()
                .graph
                .nodes
                .get_mut(&node)
                .unwrap()
                .data
            {
                poses.slots[i].bones = bones;
                self.dirty = true;
            }
        }
    }

    fn fields(ui: &mut egui::Ui, name: &str, values: &mut [f32; 3], unit: &str) -> bool {
        let mut changed = false;
        ui.label(name);
        ui.horizontal_wrapped(|ui| {
            for (axis, value) in ["X ", "Y ", "Z "].into_iter().zip(values) {
                changed |= ui
                    .add(
                        egui::DragValue::new(value)
                            .speed(0.45)
                            .prefix(axis)
                            .suffix(unit)
                            .range(-100_000.0..=100_000.0)
                            .max_decimals(2),
                    )
                    .changed();
            }
        });
        changed
    }

    fn bone_settings(&mut self, ui: &mut egui::Ui, id: BoneId, model: &Model) {
        let mut edit = self.edit(id);
        let mut joints = self.joints(id);
        ui.weak(format!("glTF #{}", id));
        let mut changed = Self::fields(ui, "Локальное вращение XYZ", &mut edit.rotation_deg, "°");
        changed |= Self::fields(
            ui,
            "Перемещение по осям родителя",
            &mut edit.translation_mm,
            " мм",
        );
        ui.collapsing(
            "Суставные точки и направления",
            |ui| {
                if Self::fields(ui, "A · локальная", &mut joints[0], " мм")
                    | Self::fields(ui, "B · локальная", &mut joints[1], " мм")
                {
                    edit.joints_local_mm = Some(joints);
                    changed = true;
                }
                let [_, x, y, z] = model.rig.joint_axes(id);
                let main =
                    (Vec3::from_array(joints[1]) - Vec3::from_array(joints[0])).normalize_or_zero();
                let auxiliary = if main == Vec3::ZERO {
                    Vec3::X
                } else {
                    main.any_orthonormal_vector()
                };
                ui.weak(format!(
                    "A → B [{:.2}, {:.2}, {:.2}]",
                    main.x, main.y, main.z
                ));
                ui.weak(format!(
                    "Вспомогательное [{:.2}, {:.2}, {:.2}]",
                    auxiliary.x, auxiliary.y, auxiliary.z
                ));
                for (axis, v) in ["X", "Y", "Z"].into_iter().zip([x, y, z]) {
                    ui.weak(format!("Ось {axis} [{:.2}, {:.2}, {:.2}]", v.x, v.y, v.z));
                }
            },
        );
        if ui.button("Восстановить исходную").clicked() {
            edit = BoneEdit::default();
            changed = true;
        }
        if changed {
            self.store(id, edit);
        }
    }

    fn activate(&mut self, which: Option<usize>) {
        self.experiments_tab = which.is_some();
        if self.doc.active != which {
            self.doc.active = which;
            self.graph = Canvas::default();
            self.slot = None;
            self.drag = None;
            self.proposal = self.needs_connection();
            if self.proposal {
                self.preview_bones();
            }
            self.fit_graph();
            self.dirty = true;
            self.pose_pending = true;
        }
    }

    fn experiments(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("experiment")
                .selected_text(
                    self.doc.active.map_or("Выберите эксперимент", |i| {
                        self.doc.experiments[i].name.as_str()
                    }),
                )
                .show_ui(ui, |ui| {
                    let mut selected = self.doc.active;
                    for (i, exp) in self.doc.experiments.iter().enumerate() {
                        ui.selectable_value(&mut selected, Some(i), &exp.name);
                    }
                    if selected.is_some() && selected != self.doc.active {
                        self.activate(selected);
                    }
                });
            if ui.button("+ Новый").clicked() {
                let i = self.doc.experiments.len();
                self.doc.experiments.push(Configuration::new(
                    format!("Эксперимент {}", i + 1),
                    Components::default(),
                ));
                self.activate(Some(i));
            }
            if ui
                .add_enabled(self.doc.active.is_some(), egui::Button::new("Копия"))
                .clicked()
            {
                let mut copy = self.doc.current().clone();
                let i = self.doc.experiments.len();
                copy.name.push_str(" · копия");
                self.comparison = self.doc.active;
                self.doc.experiments.push(copy);
                self.activate(Some(i));
            }
        });
        let Some(active) = self.doc.active else {
            return;
        };
        self.dirty |= ui
            .text_edit_singleline(&mut self.doc.experiments[active].name)
            .changed();
        ui.collapsing("Сравнение версий A/B", |ui| {
            egui::ComboBox::from_id_salt("comparison")
                .selected_text(self.comparison.map_or("Выберите версию B", |i| {
                    self.doc.experiments[i].name.as_str()
                }))
                .show_ui(ui, |ui| {
                    for (i, exp) in self
                        .doc
                        .experiments
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != active)
                    {
                        ui.selectable_value(&mut self.comparison, Some(i), &exp.name);
                    }
                });
            if let Some(other) = self.comparison.filter(|&i| i != active) {
                let [a, b] = [active, other].map(|i| &self.doc.experiments[i]);
                ui.label(format!(
                    "Правки костей {} / {} · ноды {} / {}",
                    a.manual.len(),
                    b.manual.len(),
                    a.graph.nodes.len(),
                    b.graph.nodes.len()
                ));
                ui.weak(if a.components == b.components {
                    "Вычислительные настройки совпадают"
                } else {
                    "Вычислительные настройки различаются"
                });
                if ui.button("Поменять A и B в сцене").clicked() {
                    self.comparison = Some(active);
                    self.activate(Some(other));
                }
            }
        });
    }

    fn file_action(&mut self, action: FileAction) {
        self.confirm = false;
        self.file_path = match action {
            FileAction::SaveAs => self.project_path.as_ref().map_or_else(
                || "анатомия.kaf.json".into(),
                |p| p.to_string_lossy().into_owned(),
            ),
            FileAction::Export => "анатомия.settings.json".into(),
            _ => String::new(),
        };
        self.file = Some(action);
    }

    fn scene_bar(
        &mut self,
        ui: &mut egui::Ui,
        model: Option<&mut Model>,
        display: &mut skeleton_display::Settings,
        weights: &mut bool,
    ) -> bool {
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.toggle_value(&mut display.in_front, "X-Ray")
                .on_hover_text("Показывать кости сквозь тело");
            ui.toggle_value(&mut display.axes, "XYZ")
                .on_hover_text("Локальные оси выделенных костей");
            ui.toggle_value(&mut display.pivots, "A/B")
                .on_hover_text("Суставные точки");
            ui.toggle_value(&mut self.original, "Исходная")
                .on_hover_text("Показать исходные сегменты выделенных костей");
            changed |= ui
                .toggle_value(weights, "Веса")
                .on_hover_text("Веса последней оценки скиннинга для активной кости")
                .changed();
            ui.menu_button("Сцена", |ui| {
                ui.checkbox(&mut display.ordinary, "Скелет");
                ui.checkbox(&mut display.polygonal, "Костные опоры");
                ui.checkbox(&mut display.names, "Имена костей");
                ui.checkbox(&mut self.clay, "Серый материал");
                ui.add(egui::Slider::new(&mut display.opacity, 0.0..=1.0).text("Тело"));
            });
        });
        if let Some(model) = model {
            model.joint = self.doc.selected.last().copied();
        }
        changed
    }

    fn component_panel(
        &mut self,
        ui: &mut egui::Ui,
        tool: &mut TouchTool,
        functional_available: bool,
        stop_marks: Option<usize>,
        marker_contact: Option<(usize, usize)>,
        search_faces: Option<usize>,
    ) {
        let c = &mut self.doc.current_mut().components;
        let before = *c;
        ui.checkbox(&mut c.contact, "Контакт и ткани");
        let stop_supported = c.contact && !crate::ipc_contact::enabled()
            && c.functional_strength.unwrap_or(0.0) == 0.0;
        ui.add_enabled(
            stop_supported,
            egui::Checkbox::new(&mut c.forearm_stop, "Ограничитель левого предплечья (эксп.)"),
        )
        .on_hover_text("Учитывает размеченную переднюю поверхность туловища вместе со штатным контактом.")
        .on_disabled_hover_text("Доступен со штатным контактом без IPC и функционального плечевого пояса.");
        if c.forearm_stop && stop_supported {
            if let Some(marks) = stop_marks {
                ui.weak(format!("Опорных точек передней границы: {marks}"));
            } else {
                ui.weak("Нет подходящей разметки передней поверхности туловища.");
            }
        }
        ui.add_enabled(
            stop_supported,
            egui::Checkbox::new(&mut c.marker_contact, "Контакт по опорным точкам (эксп.)"),
        )
        .on_hover_text("Ромбики на конечности используются как пробы контакта, остальные размечают опорную поверхность.")
        .on_disabled_hover_text("Доступен со штатным контактом без IPC и функционального плечевого пояса.");
        if c.marker_contact && stop_supported {
            if let Some((moving, support)) = marker_contact {
                ui.weak(format!("Точек на конечностях: {moving} · прочих опорных: {support}"));
            } else {
                ui.weak("Добавьте опорные точки на треугольную сетку модели.");
            }
        }
        if c.marker_contact && stop_supported {
            let mut enabled = c.predictive_gap_mm.is_some();
            if ui.checkbox(&mut enabled, "Предиктивный контакт (эксп.)").changed() {
                c.predictive_gap_mm = enabled.then_some(0.1);
            }
            if let Some(gap) = &mut c.predictive_gap_mm {
                ui.add(
                    egui::Slider::new(gap, 0.1..=0.5)
                        .step_by(0.1)
                        .fixed_decimals(1)
                        .text("Контактный зазор, мм"),
                )
                .on_hover_text("Минимальный целевой зазор при движении к поверхности опоры.");
            }
        }
        let search_supported = c.contact && !crate::ipc_contact::enabled();
        ui.add_enabled(
            search_supported,
            egui::Checkbox::new(&mut c.contact_search_hint, "Локальный поиск контакта (эксп.)"),
        )
        .on_hover_text("Ускоряет поиск пересечений по разметке. Контакт вне размеченной области сохраняется.")
        .on_disabled_hover_text("Доступен со штатным контактом без IPC.");
        if c.contact_search_hint && search_supported {
            if let Some(faces) = search_faces {
                ui.weak(format!("Граней в области поиска по разметке: {faces}"));
            } else {
                ui.weak("Подходящей разметки нет. Используется обычный поиск.");
            }
        }
        ui.checkbox(&mut c.folds, "Складки");
        ui.checkbox(&mut c.preserve_volume, "Сохранение объёма при скиннинге");
        ui.checkbox(&mut c.shoulder_assist, "Помощь плечевого пояса");
        if functional_available {
            let strength = c.functional_strength.get_or_insert(0.);
            ui.add(egui::Slider::new(strength, 0. ..=1.).text("Функциональный плечевой пояс"));
        }
        ui.add_enabled_ui(c.contact, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (kind, name) in [
                    (TouchTool::Camera, "Обзор"),
                    (TouchTool::Pinch, "Щипок"),
                    (TouchTool::Press, "Нажать"),
                    (TouchTool::Driver, "Driver-кисть"),
                ] {
                    if ui.selectable_value(tool, kind, name).clicked()
                        && kind != TouchTool::Camera
                        && self.scene_tool == SceneTool::SurfacePoints
                    {
                        self.scene_tool = SceneTool::Select;
                        self.dragging_surface_point = false;
                    }
                }
            });
            ui.checkbox(&mut c.adaptive, "Адаптивные веса тканей");
            ui.add(egui::Slider::new(&mut c.gravity, 0.0..=1.0).text("Гравитация тканей"));
            ui.add(egui::Slider::new(&mut c.chest_pressure, 0.0..=2.0).text("Податливость"));
            ui.add(egui::Slider::new(&mut c.repulsion, 0.0..=0.5).text("Отталкивание"));
        });
        if *c != before {
            self.pose_pending = true;
            self.dirty = true;
        }
    }
}

impl Viewer {
    pub(super) fn enable_anatomy(&mut self) {
        self.reset_anatomy_document();
        self.layout_restore_pending = false;
        self.layout.active = super::Workspace::Model;
        self.skeleton = self.layout.display;
        self.skeleton.axes = true;
        self.skeleton.pivots = true;
    }

    pub(super) fn reset_anatomy_document(&mut self) {
        let mut editor = Editor::new(self.model.as_mut());
        if let Some(model) = &self.model {
            editor.cache_rig(model);
        }
        self.anatomy = Some(editor);
        self.tool = TouchTool::Camera;
        self.show_joint_weights = false;
    }

    pub(super) fn apply_anatomy_document(&mut self, project: Project) {
        if let Some(model) = &mut self.model {
            for (layer, snapshot) in model.paint.layers.iter_mut().zip(project.geometry_layers) {
                layer.apply_project_edit(snapshot);
            }
        }
        self.reset_anatomy_document();
        let editor = self.anatomy.as_mut().unwrap();
        editor.doc = project.anatomy;
        editor.manual_weights = project.manual_weights;
        editor.experiments_tab = editor.doc.active.is_some();
        editor.fit_graph();
        self.sync_anatomy_pose();
    }

    pub(super) fn reopen_anatomy_project(&mut self, ctx: &egui::Context, path: &Path) {
        let project = match Project::open(path) {
            Ok(project) => project,
            Err(error) => {
                self.error = error;
                return;
            }
        };
        let old_path = std::mem::replace(
            &mut self.path,
            project.resource.path.to_string_lossy().into_owned(),
        );
        let level = project.resource.subdivision;
        self.opening_project = Some(project);
        self.load_level(ctx, level, false);
        if self.opening_project.take().is_some() {
            self.path = old_path;
        } else {
            let editor = self.anatomy.as_mut().unwrap();
            editor.project_path = Some(path.to_owned());
            editor.status = "Проект открыт".into();
        }
    }

    fn save_anatomy_project(&mut self, path: &Path, export: bool) -> Result<(), String> {
        let model = self.model.as_ref().ok_or("Сначала откройте модель.")?;
        let editor = self.anatomy.as_mut().unwrap();
        let source = self
            .loaded_path
            .as_ref()
            .and_then(|path| std::fs::canonicalize(path).ok())
            .ok_or("Исходный ресурс модели недоступен.")?;
        if path.canonicalize().is_ok_and(|target| target == source)
            || !path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            return Err("Выберите отдельный файл с расширением .json.".into());
        }
        let resource_path = source
            .strip_prefix(
                path.parent()
                    .and_then(|p| p.canonicalize().ok())
                    .unwrap_or_default(),
            )
            .unwrap_or(&source)
            .to_owned();
        let resource = Resource {
            path: resource_path,
            subdivision: self.level,
            rig_signature: format!("{:016x}", model.rig.sculpt_signature()),
        };
        let poses: BTreeMap<_, _> = model
            .rig
            .joint_ids
            .iter()
            .map(|&id| (id, editor.snapshot(model, id)))
            .collect();
        let bone_landmarks = BoneLandmarkInput::from_mesh(
            &editor.doc,
            &model.mesh,
            model.rig.world_units_per_ktf_unit,
        )?;
        let evaluated = serde_json::json!({
            "current_local_pose": poses,
            "bone_landmarks": bone_landmarks,
        });
        let project = Project::new(
            resource,
            editor.doc.clone(),
            model.rig.bone_profiles.clone(),
            std::array::from_fn(|i| model.paint.layers[i].project_edit()),
            evaluated,
            model.rig.skinning_audit(),
            editor.manual_weights.clone(),
        );
        if export {
            project.export(path)?;
            editor.status = "Настройки экспортированы".into();
        } else {
            project.save(path)?;
            editor.project_path = Some(path.to_owned());
            editor.status = "Проект сохранён".into();
            editor.dirty = false;
        }
        Ok(())
    }

    fn sync_anatomy_pose(&mut self) {
        let Some((editor, model)) = self.anatomy.as_ref().zip(self.model.as_mut()) else {
            return;
        };
        model.apply_anatomy_configuration(editor.doc.current(), &editor.doc.surface_points);
        model.joint = editor.doc.selected.last().copied();
    }

    pub(super) fn refresh_anatomy_pose(&mut self) {
        let model = self.model.as_mut().unwrap();
        model.skinning_only(true, &mut self.spare_positions);
        model.add_pose_drivers(&mut self.spare_positions);
        model.update_pose_mesh(&self.spare_positions, true);
    }
}

impl Model {
    pub(super) fn apply_anatomy_configuration(
        &mut self,
        config: &Configuration,
        points: &[MarkedSurfacePoint],
    ) {
        let components = config.components;
        self.offsets.fill(Vec3::ZERO);
        self.rig
            .manual_translation_mm
            .resize(self.offsets.len(), Vec3::ZERO);
        self.rig.manual_translation_mm.fill(Vec3::ZERO);
        for (&id, edit) in &config.manual {
            self.offsets[id] = Vec3::from_array(edit.rotation_deg);
            self.rig.manual_translation_mm[id] = Vec3::from_array(edit.translation_mm);
        }
        self.rig.preserve_volume = components.preserve_volume;
        self.rig.shoulder_assist_enabled = components.shoulder_assist;
        if let Some(strength) = self.rig.functional_girdle_strength() {
            *strength = components.functional_strength.unwrap_or(0.);
        }
        self.adaptive = components.adaptive;
        self.gravity.strength = components.gravity;
        self.leg_contact.chest_pressure = components.chest_pressure;
        self.leg_contact.repulsion = components.repulsion;
        if self.skin.is_some() != components.folds {
            self.set_skin(components.folds);
        }
        self.configure_forearm_stop(
            points,
            components.contact && components.forearm_stop && !crate::ipc_contact::enabled()
                && components.functional_strength.unwrap_or(0.0) == 0.0,
        );
        self.configure_marker_contact(
            points,
            components.contact && components.marker_contact && !crate::ipc_contact::enabled()
                && components.functional_strength.unwrap_or(0.0) == 0.0,
        );
        if let Some(contact) = &mut self.marker_contact {
            contact.set_predictive_gap(components.predictive_gap_mm);
        }
        self.configure_contact_search(
            points,
            components.contact && components.contact_search_hint && !crate::ipc_contact::enabled(),
        );
    }
}

impl Viewer {
    pub(super) fn anatomy_panels(&mut self, ctx: &egui::Context) -> super::workspace::PanelChanges {
        let mut immediate = None;
        let old_contact = self.anatomy.as_ref().unwrap().components().contact;
        let old_configuration = self.anatomy.as_ref().unwrap().doc.active;
        let settled = !self.core_dirty && self.core.as_ref().is_none_or(|core| !core.busy());
        let editor = self.anatomy.as_mut().unwrap();
        if ctx.input(|input| input.viewport().close_requested())
            && editor.dirty
            && !editor.close_confirmed
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            editor.closing = true;
        }
        let (open, save, save_as) = ctx.input_mut(|input| {
            let save_as = input.consume_key(
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                egui::Key::S,
            );
            (
                input.consume_key(egui::Modifiers::COMMAND, egui::Key::O),
                !save_as && input.consume_key(egui::Modifiers::COMMAND, egui::Key::S),
                save_as,
            )
        });
        if open {
            editor.file_action(FileAction::Open);
        }
        if save_as {
            editor.file_action(FileAction::SaveAs);
        }
        if save {
            if let Some(path) = &editor.project_path {
                immediate = Some((FileAction::SaveAs, path.clone()));
            } else {
                editor.file_action(FileAction::SaveAs);
            }
        }
        let mut colors = false;
        egui::TopBottomPanel::top("anatomy_header").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("KAF");
                ui.weak("Анатомический редактор");
                ui.separator();
                if ui
                    .selectable_label(!editor.experiments_tab, "Основная")
                    .clicked()
                {
                    editor.activate(None);
                }
                if ui
                    .selectable_label(editor.experiments_tab, "Экспериментальные модели")
                    .clicked()
                {
                    editor.experiments_tab = true;
                    if editor.doc.active.is_none() && !editor.doc.experiments.is_empty() {
                        editor.activate(Some(0));
                    }
                }
                ui.menu_button("Файл", |ui| {
                    if ui.button("Сохранить · Ctrl+S").clicked() {
                        if let Some(path) = &editor.project_path {
                            immediate = Some((FileAction::SaveAs, path.clone()));
                        } else {
                            editor.file_action(FileAction::SaveAs);
                        }
                        ui.close_menu();
                    }
                    for action in [
                        FileAction::Open,
                        FileAction::SaveAs,
                        FileAction::Export,
                        FileAction::Import,
                    ] {
                        if ui.button(action.label()).clicked() {
                            editor.file_action(action);
                            ui.close_menu();
                        }
                    }
                });
                ui.toggle_value(&mut editor.panel, "Панель")
                    .on_hover_text("Показать или скрыть ноды");
                if editor.dirty {
                    ui.weak("Изменён");
                }
            });
            if let Some(action) = editor.file {
                ui.horizontal_wrapped(|ui| {
                    ui.label(action.label());
                    let response = ui.add(
                        egui::TextEdit::singleline(&mut editor.file_path)
                            .desired_width(355.)
                            .hint_text(if action == FileAction::Import {
                                "Путь к FBX, GLB или glTF"
                            } else {
                                "Путь к JSON"
                            }),
                    );
                    if response.changed() {
                        editor.confirm = false;
                    }
                    if ui
                        .button(if editor.confirm {
                            "Подтвердить"
                        } else {
                            "Выполнить"
                        })
                        .clicked()
                        || (response.lost_focus()
                            && ui.input(|input| input.key_pressed(egui::Key::Enter)))
                    {
                        if editor.file_path.trim().is_empty() {
                            editor.status = "Укажите путь к файлу".into();
                        } else {
                            let path = PathBuf::from(editor.file_path.trim().trim_matches('"'));
                            let destructive =
                                matches!(action, FileAction::Open | FileAction::Import)
                                    && editor.dirty
                                    || matches!(action, FileAction::SaveAs | FileAction::Export)
                                        && path.exists();
                            if destructive && !editor.confirm {
                                editor.confirm = true;
                                editor.status = if matches!(
                                    action,
                                    FileAction::Open | FileAction::Import
                                ) {
                                    "Несохранённые изменения будут потеряны. Подтвердите открытие."
                                        .into()
                                } else {
                                    "Файл уже существует. Подтвердите замену.".into()
                                };
                            } else {
                                immediate = Some((action, path));
                            }
                        }
                    }
                    if ui.button("Отмена").clicked() {
                        editor.file = None;
                    }
                });
            }
            if editor.closing {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Есть несохранённые изменения");
                    if ui.button("Сохранить").clicked() {
                        if let Some(path) = &editor.project_path {
                            immediate = Some((FileAction::SaveAs, path.clone()));
                        } else {
                            editor.file_action(FileAction::SaveAs);
                        }
                    }
                    if ui.button("Выйти без сохранения").clicked() {
                        editor.close_confirmed = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    if ui.button("Продолжить работу").clicked() {
                        editor.closing = false;
                    }
                });
            }
            if editor.experiments_tab {
                editor.experiments(ui);
            }
            colors |= editor.scene_bar(
                ui,
                self.model.as_mut(),
                &mut self.skeleton,
                &mut self.show_joint_weights,
            );
        });
        egui::TopBottomPanel::bottom("anatomy_status").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if editor.surface_points_active() {
                    ui.weak("ЛКМ · поставить или выбрать   ЛКМ с движением · переместить   ПКМ · орбита");
                    ui.label(format!("Точек: {}", editor.doc.surface_points.len()));
                    if ui
                        .add_enabled(
                            editor.selected_surface_point.is_some(),
                            egui::Button::new("Удалить точку"),
                        )
                        .on_hover_text("Delete при указателе над сценой")
                        .clicked()
                    {
                        editor.delete_surface_point();
                    }
                } else if editor.doc.selected.is_empty() {
                    ui.weak("ЛКМ · выбор   Shift · несколько   ПКМ · орбита");
                } else {
                    for id in editor.doc.selected.iter().take(4) {
                        ui.label(&editor.labels[id]);
                    }
                    if editor.doc.selected.len() > 4 {
                        ui.weak(format!("+{}", editor.doc.selected.len() - 4));
                    }
                }
                if !self.error.is_empty() {
                    ui.colored_label(Color32::LIGHT_RED, &self.error);
                } else if !editor.status.is_empty() {
                    ui.weak(&editor.status);
                }
                if self.show_joint_weights && !editor.doc.selected.is_empty() {
                    ui.separator();
                    for (label, color) in [
                        ("0", Color32::from_rgb(63, 117, 204)),
                        ("0,5", Color32::from_rgb(64, 189, 145)),
                        ("1", Color32::from_rgb(242, 98, 68)),
                    ] {
                        ui.colored_label(color, label);
                    }
                }
            });
        });
        let mut edit = false;
        if editor.panel {
            let width = ctx.screen_rect().width();
            let panel = egui::SidePanel::right(if editor.expanded {
                "anatomy_expanded"
            } else {
                "anatomy_side"
            })
            .default_width(if editor.expanded {
                width * 0.74
            } else {
                width * 0.32
            })
            .min_width(if editor.expanded {
                width * 0.58
            } else {
                (width * 0.25).min(255.)
            })
            .max_width(if editor.expanded {
                width * 0.86
            } else {
                width * 0.56
            })
            .show(ctx, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.strong("Анатомия");
                    ui.separator();
                    ui.menu_button("+", |ui| {
                        for kind in [
                            Kind::Bone,
                            Kind::Pose,
                            Kind::Condition,
                            Kind::Response,
                            Kind::Connection,
                            Kind::Curve,
                        ] {
                            let enabled = !editor.doc.selected.is_empty()
                                && (kind != Kind::Connection || editor.doc.selected.len() == 2);
                            if ui
                                .add_enabled(enabled, egui::Button::new(kind.label()))
                                .clicked()
                            {
                                if kind == Kind::Connection {
                                    editor.proposal = true;
                                    editor.preview_bones();
                                } else {
                                    editor.add_node(kind);
                                }
                                ui.close_menu();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Добавить ноду");
                    if ui
                        .button("К нодам")
                        .on_hover_text("Уместить видимые ноды в панели")
                        .clicked()
                    {
                        editor.graph.fit_visible();
                    }
                    if ui
                        .button(if editor.expanded {
                            "Свернуть"
                        } else {
                            "Развернуть"
                        })
                        .clicked()
                    {
                        editor.expanded = !editor.expanded;
                    }
                });
                if let Some(model) = self.model.as_mut() {
                    let context_max = (ui.available_height() * 0.37).min(285.);
                    egui::ScrollArea::vertical()
                        .id_salt("anatomy_context")
                        .max_height(context_max)
                        .show(ui, |ui| {
                            if editor.proposal {
                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("Подтвердить соединение").clicked()
                                    {
                                        editor.add_node(Kind::Connection);
                                    }
                                    if ui.small_button("Отмена").clicked() {
                                        editor.proposal = false;
                                    }
                                });
                            }
                            let visible = editor.doc.current().graph.visible(&editor.doc.selected);
                            let focus = editor.graph.focused.filter(|id| visible.contains(id));
                            if let Some(id) = focus {
                                let graph = &editor.doc.current().graph;
                                let kind = graph.nodes[&id].data.kind();
                                let wired_source = graph.condition_bone(id);
                                let incoming_conditions = graph.incoming_conditions(id);
                                ui.strong(kind.label());
                                if matches!(
                                    kind,
                                    Kind::Pose
                                        | Kind::Condition
                                        | Kind::Response
                                        | Kind::Connection
                                        | Kind::Curve
                                ) {
                                    ui.weak("Автоматическое выполнение графа не подключено");
                                }
                                if incoming_conditions > 1 {
                                    let mode = &mut editor
                                        .doc
                                        .current_mut()
                                        .graph
                                        .nodes
                                        .get_mut(&id)
                                        .unwrap()
                                        .condition_mode;
                                    editor.dirty |= ui
                                        .horizontal_wrapped(|ui| {
                                            ui.label("Активация");
                                            ui.selectable_value(
                                                mode,
                                                ConditionMode::All,
                                                "Все условия",
                                            )
                                            .changed()
                                                | ui.selectable_value(
                                                    mode,
                                                    ConditionMode::Any,
                                                    "Любое условие",
                                                )
                                                .changed()
                                        })
                                        .inner;
                                }
                                ui.push_id(id, |ui| match kind {
                                    Kind::Pose => {
                                        editor.pose_settings(ui, id, model, settled);
                                        if let Some(&bone) = editor.doc.selected.last() {
                                            ui.collapsing(
                                                "Поза активной кости",
                                                |ui| editor.bone_settings(ui, bone, model),
                                            );
                                        }
                                    }
                                    Kind::Bone => {
                                        if let Data::Bone { bone } =
                                            editor.doc.current().graph.nodes[&id].data
                                        {
                                            editor.bone_settings(ui, bone, model);
                                        }
                                    }
                                    _ => {
                                        let data = &mut editor
                                            .doc
                                            .current_mut()
                                            .graph
                                            .nodes
                                            .get_mut(&id)
                                            .unwrap()
                                            .data;
                                        editor.dirty |= graph_ui::settings(
                                            ui,
                                            data,
                                            &editor.labels,
                                            wired_source,
                                        );
                                    }
                                });
                            } else if let Some(mut id) = editor
                                .doc
                                .selected
                                .last()
                                .copied()
                                .or_else(|| model.rig.joint_ids.first().copied())
                            {
                                if graph_ui::bone_picker(
                                    ui,
                                    "selected_bone",
                                    &mut id,
                                    &editor.labels,
                                ) {
                                    editor.select(Some(id), false);
                                }
                                if editor.doc.selected.contains(&id) {
                                    editor.bone_settings(ui, id, model);
                                } else if ui.button("Выбрать кость").clicked() {
                                    editor.select(Some(id), false);
                                }
                            }
                            ui.collapsing(
                                "Вычислительные компоненты",
                                |ui| {
                                    editor.component_panel(
                                        ui,
                                        &mut self.tool,
                                        model.rig.functional_girdle_strength().is_some(),
                                        model.forearm_stop.as_ref().map(|stop| stop.marks),
                                        model.marker_contact.as_ref().map(super::marker_contact::MarkerContact::coverage),
                                        model.leg_contact.search.as_ref().map(|search| search.marked_faces),
                                    );
                                    if editor.components().contact
                                        && self.tool == TouchTool::Driver
                                        && model.paint.panel(ui, false)
                                    {
                                        editor.dirty = true;
                                        if model.paint.relief {
                                            model.refresh_published_mesh();
                                            colors = true;
                                        } else {
                                            editor.pose_pending = true;
                                        }
                                    }
                                },
                            );
                            ui.collapsing("Диагностика весов", |ui| {
                                colors |= ui
                                    .checkbox(&mut self.show_joint_weights, "Карта 0–1")
                                    .changed();
                                ui.add_enabled(
                                    false,
                                    egui::Button::new("Кисть · Сглаживание · Градиент"),
                                )
                                .on_disabled_hover_text(
                                    "Ручное редактирование весов пока не подключено",
                                );
                            });
                            if editor.doc.active.is_none() {
                                edit = ui.small_button("Открыть костные опоры")
                                    .on_hover_text("Настройка формы ключиц и лопаток в исходной позе")
                                    .clicked();
                            }
                        });
                }
                ui.separator();
                let hint = if editor.graph.message.is_empty() {
                    "Соедините выход с входом · колесо меняет масштаб"
                } else {
                    &editor.graph.message
                };
                ui.add(egui::Label::new(egui::RichText::new(hint).weak()).truncate())
                    .on_hover_text(hint);
                let selected = editor.doc.selected.clone();
                let config = match editor.doc.active {
                    Some(i) => &mut editor.doc.experiments[i],
                    None => &mut editor.doc.main,
                };
                let visible = config.graph.visible(&selected);
                let (changed, action) =
                    editor
                        .graph
                        .show(ui, &mut config.graph, &visible, &editor.labels, editor.slot);
                editor.dirty |= changed;
                if let Some(Action::Restore(id, slot)) = action {
                    editor.choose_slot(id, slot);
                }
            });
            let _ = panel;
        }
        let mut pose = std::mem::take(&mut editor.pose_pending);
        if let Some((action, path)) = immediate {
            self.error.clear();
            if settled && !pose || matches!(action, FileAction::Open | FileAction::Import) {
                match action {
                    FileAction::Open => {
                        self.reopen_anatomy_project(ctx, &path);
                        pose = false;
                        colors = true;
                    }
                    FileAction::Import => {
                        let old =
                            std::mem::replace(&mut self.path, path.to_string_lossy().into_owned());
                        self.open(ctx);
                        if !self.error.is_empty() {
                            self.path = old;
                        }
                        pose = false;
                        colors = true;
                    }
                    FileAction::SaveAs | FileAction::Export => {
                        if let Err(error) =
                            self.save_anatomy_project(&path, action == FileAction::Export)
                        {
                            self.error = error;
                        }
                    }
                }
                if self.error.is_empty() {
                    let editor = self.anatomy.as_mut().unwrap();
                    editor.file = None;
                    if action == FileAction::SaveAs && editor.closing {
                        editor.closing = false;
                        editor.close_confirmed = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            } else {
                self.error = "Дождитесь окончания расчёта позы и повторите сохранение.".into();
            }
        }
        let use_contact = self.anatomy.as_ref().unwrap().components().contact;
        if pose {
            self.sync_anatomy_pose();
            let switched = old_configuration != self.anatomy.as_ref().unwrap().doc.active;
            if old_contact != use_contact || switched {
                if let Some(model) = &mut self.model {
                    model.contact = None;
                    model.leg_contact.published.clear();
                    model.leg_contact.ipc.borrow_mut().take();
                    model.rig.clear_manual_arc_history();
                }
                if old_contact || use_contact {
                    self.attach_core(ctx);
                    if use_contact && self.core.is_none() && self.error.is_empty() {
                        pose = false;
                        colors = true;
                    }
                }
            }
        }
        super::workspace::PanelChanges { pose, colors, edit }
    }

    pub(super) fn anatomy_viewport_gesture(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        response: &Response,
    ) -> bool {
        let Some((editor, model)) = self.anatomy.as_mut().zip(self.model.as_ref()) else {
            return false;
        };
        if self.tool != TouchTool::Camera && editor.components().contact {
            return false;
        }
        if matches!(editor.scene_tool, SceneTool::Select | SceneTool::SurfacePoints) {
            return false;
        }
        let pointer = ui.input(|i| i.pointer.press_origin());
        if response.drag_started_by(egui::PointerButton::Primary) {
            editor.drag =
                editor
                    .doc
                    .selected
                    .last()
                    .copied()
                    .zip(pointer)
                    .and_then(|(id, pointer)| {
                        scene::pick_gizmo(editor, model, &self.camera, rect, id, pointer)
                            .map(|(axis, direction)| (id, axis, direction))
                    });
        }
        let mut changed = false;
        if let Some((id, axis, direction)) = editor.drag {
            if response.dragged_by(egui::PointerButton::Primary) {
                let delta = response.drag_delta().dot(direction);
                if delta != 0. {
                    let mut edit = editor.edit(id);
                    match editor.scene_tool {
                        SceneTool::Rotate => {
                            edit.rotation_deg[axis] =
                                (edit.rotation_deg[axis] + delta * 0.6).clamp(-100_000., 100_000.)
                        }
                        SceneTool::Translate => {
                            edit.translation_mm[axis] = (edit.translation_mm[axis] + delta * 0.85)
                                .clamp(-100_000., 100_000.)
                        }
                        SceneTool::Select | SceneTool::SurfacePoints => {}
                    }
                    editor.store(id, edit);
                    editor.pose_pending = false;
                    changed = true;
                }
            }
        }
        if response.drag_stopped() {
            editor.drag = None;
        }
        if changed {
            self.sync_anatomy_pose();
        }
        changed
    }

    pub(super) fn anatomy_claims_primary_drag(&self) -> bool {
        self.anatomy
            .as_ref()
            .is_some_and(|e| e.drag.is_some() || e.surface_points_active())
    }

    pub(super) fn mark_anatomy_dirty(&mut self) {
        if let Some(editor) = &mut self.anatomy {
            editor.dirty = true;
        }
    }
}

impl Editor {
    pub(super) fn surface_points_active(&self) -> bool {
        self.scene_tool == SceneTool::SurfacePoints
    }

    pub(super) fn needs_surface_point_depth(&self) -> bool {
        self.surface_points_active() || !self.doc.surface_points.is_empty()
    }

    fn delete_surface_point(&mut self) {
        if let Some(index) = self.selected_surface_point.take() {
            self.doc.remove_surface_point(index);
            self.dragging_surface_point = false;
            self.surface_points_changed();
        }
    }

    fn surface_points_changed(&mut self) {
        self.mark_dirty();
        let components = self.components();
        self.pose_pending |= components.contact && components.marker_contact;
    }

    fn toggle_surface_point_symmetry(&mut self) {
        self.surface_point_symmetry = !self.surface_point_symmetry;
        if self.status == MIRROR_UNAVAILABLE {
            self.status.clear();
        }
    }

    fn mirror_surface_point(&mut self, model: &Model, point: SurfacePoint) -> Option<MirrorPoint> {
        let mirror = self.surface_symmetry_cache
            .get_or_insert_with(|| SurfaceSymmetry::new(model))
            .mirror(point);
        if mirror.is_none() {
            self.status = MIRROR_UNAVAILABLE.into();
        } else if self.status == MIRROR_UNAVAILABLE {
            self.status.clear();
        }
        mirror
    }

    fn insert_surface_point(&mut self, model: &Model, point: SurfacePoint) {
        let mirror = if self.surface_point_symmetry {
            match self.mirror_surface_point(model, point) {
                Some(MirrorPoint::Partner(other)) => Some(other),
                _ => None,
            }
        } else {
            None
        };
        match self.doc.add_surface_point(point, mirror) {
            Ok(index) => {
                self.selected_surface_point = Some(index);
                self.surface_points_changed();
            }
            Err(error) => self.status = error.into(),
        }
    }

    fn move_surface_point(&mut self, model: &Model, index: usize, point: SurfacePoint) {
        let mut changed = self.doc.surface_points[index].attachment != point;
        if self.surface_point_symmetry {
            if let Some(partner) = self.doc.surface_point_partner(index) {
                let mirror = match self.mirror_surface_point(model, point) {
                    Some(MirrorPoint::Partner(other)) => other,
                    Some(MirrorPoint::Center) => point,
                    None => return,
                };
                changed |= self.doc.surface_points[partner].attachment != mirror;
                self.doc.surface_points[partner].attachment = mirror;
            }
        }
        self.doc.surface_points[index].attachment = point;
        if changed {
            self.surface_points_changed();
        }
    }

    pub(super) fn surface_points_overlay(
        &mut self,
        ui: &egui::Ui,
        response: &Response,
        model: &Model,
        camera: &crate::camera::Camera,
        depth: &crate::surface_snap::Index,
    ) {
        scene::surface_points(ui, response, self, model, camera, depth);
    }
}

pub(super) fn overlay(
    editor: &mut Editor,
    model: &mut Model,
    view: &Overlay<'_>,
    response: &Response,
    display: skeleton_display::Settings,
    parts: &[crate::geometric_bones::MeshBone],
    allow_pick: bool,
) -> bool {
    let active = editor.doc.selected.last().copied();
    let accent = Color32::from_rgb(237, 177, 103);
    let mut best = None::<(BoneId, f32, f32)>;
    let cursor = response
        .interact_pointer_pos()
        .filter(|_| allow_pick && response.clicked_by(egui::PointerButton::Primary));
    if display.ordinary {
        for &id in &model.rig.joint_ids {
            let selected = editor.doc.selected.contains(&id);
            let [a, b] = editor
                .joints(id)
                .map(|local| model.rig.anatomy_point(id, local));
            if let Some(cursor) = cursor {
                if let Some((distance, depth)) = view.hit_segment(a, b, cursor, 10.) {
                    if best.is_none_or(|(_, d, z)| {
                        distance + 1. < d || ((distance - d).abs() <= 1. && depth < z)
                    }) {
                        best = Some((id, distance, depth));
                    }
                }
            }
            let color = if selected {
                accent
            } else {
                Color32::from_rgba_unmultiplied(167, 174, 193, 128)
            };
            if editor.original && selected {
                let [start, end] = editor.bind[&id].0;
                let ghost = Color32::from_rgb(125, 159, 231);
                view.line(start, end, 2., ghost);
                view.point(start, 3.2, ghost);
            }
            view.line(a, b, if selected { 3. } else { 1.2 }, color);
            view.point(a, if selected { 4.0 } else { 2.5 }, color);
            if display.pivots && selected {
                view.point(b, 3.4, color);
                if a.distance(b) < 0.002 {
                    view.label(a, "A/B", color);
                } else {
                    view.label(a, "A", color);
                    view.label(b, "B", color);
                }
            }
            if display.names || selected {
                view.label(a + Vec3::Y * 0.052, &editor.labels[&id], color);
            }
            if active == Some(id) && display.axes && editor.scene_tool == SceneTool::Select {
                view.axes(scene::active_axes(model, editor.scene_tool, id), 0.24);
            }
        }
    }
    if display.polygonal {
        for part in parts
            .iter()
            .filter(|part| !part.virtual_anchor && editor.doc.selected.contains(&part.anchor))
        {
            let (origin, rotation) = model.rig.mesh_bone_frame(part);
            let point = |index: usize| origin + rotation * Vec3::from_array(part.vertices[index]);
            let fill = Color32::from_rgba_unmultiplied(191, 157, 111, 62);
            for &triangle in &part.triangles {
                view.face(triangle.map(point), fill);
            }
            for &[a, b] in &part.edges {
                view.line(point(a), point(b), 1.0, accent.gamma_multiply(0.60));
            }
        }
    }
    if cursor.is_some() {
        let add = response.ctx.input(|input| input.modifiers.shift);
        editor.select(best.map(|(id, _, _)| id), add);
        model.joint = editor.doc.selected.last().copied();
        return true;
    }
    false
}

pub(super) fn scene_hud(
    ui: &mut egui::Ui,
    rect: Rect,
    camera: &crate::camera::Camera,
    editor: &mut Editor,
    model: &Model,
    tool: &mut TouchTool,
) {
    scene::hud(ui, rect, camera, editor, model, tool);
}

pub(super) fn scene_excludes_pointer(rect: Rect, pointer: egui::Pos2, surface_points: bool) -> bool {
    scene::over_dock(rect, pointer, surface_points)
}

pub(super) fn backdrop(ui: &egui::Ui, rect: Rect, camera: &crate::camera::Camera, y: f32) {
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect, 5., Color32::from_rgb(25, 28, 34));
    let matrix = camera.view_projection(rect.aspect_ratio());
    for i in -10_i32..=10 {
        let p = i as f32 * 0.5;
        let color = Color32::from_rgba_unmultiplied(115, 124, 144, if i == 0 { 44 } else { 23 });
        for [start, end] in [
            [Vec3::new(p, y, -5.), Vec3::new(p, y, 5.)],
            [Vec3::new(-5., y, p), Vec3::new(5., y, p)],
        ] {
            if let Some((a, b)) = skeleton_display::screen(matrix, rect, start)
                .zip(skeleton_display::screen(matrix, rect, end))
            {
                painter.line_segment([a, b], egui::Stroke::new(1.0_f32, color));
            }
        }
    }
}

pub(super) fn style(ctx: &egui::Context) {
    ctx.style_mut(|style| {
        let visuals = &mut style.visuals;
        visuals.panel_fill = Color32::from_rgb(31, 33, 39);
        visuals.extreme_bg_color = Color32::from_rgb(23, 25, 30);
        visuals.window_fill = Color32::from_rgb(35, 38, 45);
        visuals.override_text_color = Some(Color32::from_gray(217));
        visuals.widgets.noninteractive.bg_stroke.color = Color32::from_gray(58);
        visuals.widgets.noninteractive.fg_stroke.color = Color32::from_gray(169);
        visuals.selection.bg_fill = Color32::from_rgb(53, 79, 133);
        for (widget, rgb) in [
            (&mut visuals.widgets.inactive, [43, 46, 54]),
            (&mut visuals.widgets.hovered, [55, 62, 76]),
            (&mut visuals.widgets.active, [61, 93, 154]),
        ] {
            widget.bg_fill = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
            widget.weak_bg_fill = widget.bg_fill;
            widget.corner_radius = 4.into();
        }
    });
}
