use std::path::PathBuf;

use eframe::egui;
use serde::{Deserialize, Serialize};

use super::skeleton_display::Settings;

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Workspace {
    #[default]
    Model,
    Skeleton,
    Tissue,
    Diagnostics,
}

// UI preferences only. The viewer owns this state; it never becomes a Core command.
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Layout {
    pub active: Workspace,
    pub tools: bool,
    pub properties: bool,
    pub left: f32,
    pub right: f32,
    pub display: Settings,
    pub skeleton_open: bool,
    pub editing_tools_open: bool,
    pub snap_open: bool,
    pub selection_open: bool,
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            active: Workspace::Model,
            tools: true,
            properties: true,
            left: 260.0,
            right: 288.0,
            display: Settings::default(),
            skeleton_open: true,
            editing_tools_open: true,
            snap_open: true,
            selection_open: true,
        }
    }
}

impl Layout {
    fn path() -> Option<PathBuf> {
        if let Some(path) = std::env::var_os("KAF_UI_STATE") {
            return Some(path.into());
        }
        let root = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("XDG_CONFIG_HOME"))
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|home| PathBuf::from(home).join(".config").into_os_string())
            })?;
        Some(PathBuf::from(root).join("KAF").join("editor-layout.json"))
    }

    pub(super) fn load() -> Self {
        let Some(mut loaded): Option<Self> = Self::path()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        else {
            return Self::default();
        };
        loaded.left = loaded.left.clamp(172.0, 420.0);
        loaded.right = loaded.right.clamp(172.0, 420.0);
        loaded.display.opacity = loaded.display.opacity.clamp(0.0, 1.0);
        loaded
    }

    pub(super) fn store(self) {
        let Some(path) = Self::path() else {
            return;
        };
        let Some(parent) = path.parent() else {
            return;
        };
        let Ok(bytes) = serde_json::to_vec(&self) else {
            return;
        };
        if std::fs::create_dir_all(parent).is_ok() {
            let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
            if std::fs::write(&temporary, bytes).is_ok() {
                let _ = std::fs::rename(temporary, path);
            }
        }
    }

    pub(super) fn width(self, ctx: &egui::Context, right: bool) -> f32 {
        let desired = if right { self.right } else { self.left };
        desired.min((ctx.screen_rect().width() * 0.30).max(170.0))
    }

    pub(super) fn bar(&mut self, ctx: &egui::Context, has_model: bool, locked: bool) -> Workspace {
        let mut wanted = self.active;
        egui::TopBottomPanel::top("kaf_workspace").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("KAF");
                ui.separator();
                for (space, title) in [
                    (Workspace::Model, "Модель"),
                    (Workspace::Skeleton, "Скелет"),
                    (Workspace::Tissue, "Ткани"),
                    (Workspace::Diagnostics, "Диагностика"),
                ] {
                    let allowed = (has_model || space == Workspace::Model)
                        && (!locked || space == self.active);
                    if ui
                        .add_enabled(
                            allowed,
                            egui::Button::new(title).selected(self.active == space),
                        )
                        .on_disabled_hover_text("Завершите или сохраните текущую правку")
                        .clicked()
                    {
                        wanted = space;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.toggle_value(&mut self.properties, "Свойства");
                    ui.toggle_value(&mut self.tools, "Инструменты");
                });
            });
        });
        wanted
    }
}

pub(super) fn section(
    ui: &mut egui::Ui,
    open: &mut bool,
    title: &str,
    contents: impl FnOnce(&mut egui::Ui),
) {
    let id = ui.make_persistent_id(title);
    let mut state =
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, *open);
    state.set_open(*open);
    let header = state.show_header(ui, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(title).strong()).sense(egui::Sense::click()))
    });
    *open = header.is_open();
    let (_, label, _) = header.body_unindented(|ui| {
        ui.add_space(4.0);
        contents(ui);
    });
    if label.inner.clicked() {
        *open = !*open;
        ui.ctx().request_repaint();
    }
    ui.add_space(6.0);
}

pub(super) fn style(ctx: &egui::Context) {
    ctx.style_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 7.0);
        style.visuals.selection.bg_fill = egui::Color32::from_rgb(35, 91, 157);
        style.visuals.widgets.active.bg_fill = egui::Color32::from_rgb(31, 82, 143);
        style.visuals.panel_fill = egui::Color32::from_rgb(29, 35, 44);
        style.visuals.window_fill = egui::Color32::from_rgb(35, 43, 53);
    });
}

pub(super) struct PanelChanges {
    pub pose: bool,
    pub colors: bool,
    pub edit: bool,
}

impl super::Viewer {
    pub(super) fn workspace_panels(&mut self, ctx: &egui::Context) -> PanelChanges {
        use super::{TouchTool, Vec3};

        let mut changed = false;
        let mut refresh_colors = false;
        let mut enter_bone_edit = false;
        let space = self.layout.active;
        if self.layout.tools || self.skinning_audit {
            let panel = egui::SidePanel::left("import_controls")
            .default_width(self.layout.width(ctx, false))
            .min_width(170.0)
            .max_width((ctx.screen_rect().width() * 0.33).max(170.0))
            .show(ctx, |ui| {
                ui.set_min_width(ui.available_width());
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading(match space { Workspace::Model => "Модель", Workspace::Skeleton => "Скелет",
                        Workspace::Tissue => "Ткани", Workspace::Diagnostics => "Диагностика" });
                    if space == Workspace::Model || self.model.is_none() {
                    egui::CollapsingHeader::new("Открыть другой файл")
                        .default_open(self.model.is_none())
                        .show(ui, |ui| {
                            ui.label("Путь к FBX, GLB или glTF");
                            ui.text_edit_singleline(&mut self.path);
                            if ui.button("Открыть модель").clicked() {
                                self.open(ctx);
                            }
                        });
                    if self
                        .model
                        .as_ref()
                        .is_some_and(|m| !m.rig.appearance.author_faces.is_empty())
                    {
                        ui.horizontal(|ui| {
                            ui.label("Подразделение");
                            for level in 0..=1 {
                                if ui
                                    .selectable_label(self.level == level, level.to_string())
                                    .clicked()
                                    && self.level != level
                                {
                                    self.load_level(ctx, level, true);
                                }
                            }
                        });
                    }
                    }
                    if !self.error.is_empty() {
                        ui.colored_label(egui::Color32::LIGHT_RED, &self.error);
                    }
                    let Some(model) = &mut self.model else {
                        return;
                    };
                    ui.separator();
                    if space == Workspace::Model {
                        enter_bone_edit = ui.button("Редактирование костных опор").clicked();
                    }
                    if space == Workspace::Diagnostics {
                    ui.collapsing("Диагностика скиннинга", |ui| {
                        refresh_colors |= ui.checkbox(&mut self.show_joint_weights, "Веса выбранной кости").changed();
                        if let Some(strength) = model.rig.functional_girdle_strength() {
                            changed |= ui.add(egui::Slider::new(strength, 0. ..=1.).text("Помощь плечевого пояса")).changed();
                        }
                    });
                    }
                    if space == Workspace::Model {
                    ui.strong(&model.rig.name);
                    if !model.rig.appearance.author_faces.is_empty() {
                        let f = &model.rig.appearance.author_faces;
                        let q = f.iter().filter(|v| v.len() == 4).count();
                        ui.label(format!("Квадов: {q} · Других граней: {}", f.len() - q));
                    } else {
                        ui.label(format!(
                            "Костей: {} · Треугольников: {}",
                            model.rig.joint_ids.len(),
                            model.surface.body_faces.len()
                        ));
                    }
                    for warning in &model.rig.appearance.warnings {
                        ui.label(warning);
                    }
                    ui.separator();
                    }
                    if space == Workspace::Diagnostics {
                    refresh_colors |= ui
                        .checkbox(&mut self.show_polygon_strain, "Деформация полигонов")
                        .changed();
                    if self.show_polygon_strain {
                        ui.horizontal(|ui| {
                            ui.colored_label(egui::Color32::LIGHT_BLUE, "Сжатие");
                            ui.label("Без изменения");
                            ui.colored_label(egui::Color32::LIGHT_RED, "Растяжение");
                        });
                    }
                    let status = model.leg_contact.ipc_status.borrow();
                    if !status.is_empty() { ui.label(status.as_str()); }
                    let quality = model.leg_contact.contact_quality.get();
                    if quality.crossings > 0 || quality.surface_gap.is_some() || model.leg_contact.fallback_iterations.get() > 0 {
                        ui.label(format!("Пересечения в контактной зоне: {}", quality.crossings));
                    } else {
                        ui.label("Проверка пересечений для этой позы не выведена.");
                    }
                    }
                    if space == Workspace::Tissue {
                    ui.strong("Воздействие на поверхность");
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.tool, TouchTool::Camera, "Обзор");
                        ui.selectable_value(&mut self.tool, TouchTool::Pinch, "Щипок");
                        ui.selectable_value(&mut self.tool, TouchTool::Press, "Нажать");
                    });
                    ui.selectable_value(&mut self.tool, TouchTool::Driver, "Driver-кисть");
                    if self.tool == TouchTool::Driver {
                        if model.paint.panel(ui, true) {
                            if model.paint.relief {
                                model.refresh_published_mesh();
                                refresh_colors = true;
                            } else {
                                changed = true;
                            }
                        }
                    }
                    if matches!(self.tool, TouchTool::Pinch | TouchTool::Press) {
                        ui.label("ЛКМ — воздействие, ПКМ — поворот");
                        ui.add(egui::Slider::new(&mut self.radius, 0.08..=0.40).text("Радиус"));
                    }
                    }
                    if let Some(joint) = model.joint {
                        if space == Workspace::Tissue {
                        let experimental_ipc = crate::ipc_contact::enabled();
                        changed |= ui
                            .checkbox(&mut model.rig.preserve_volume, "Сохранение объёма")
                            .changed();
                        let mut enabled = model.skin.is_some();
                        if ui
                            .checkbox(&mut enabled, "Складки кожи при сгибе")
                            .changed()
                        {
                            model.set_skin(enabled);
                            model.refresh_published_mesh();
                            refresh_colors = true;
                        }
                        if model.breasts.iter().any(Option::is_some) {
                            changed |= ui.add_enabled(!experimental_ipc,
                                egui::Checkbox::new(&mut model.adaptive, "Адаптивные веса груди"))
                                .changed();
                        }
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut model.gravity.strength, 0.0..=1.0)
                                    .text("Провисание груди"),
                            )
                            .changed();
                        if model.gravity.weights.iter().any(|&w| w > 0.0) {
                            changed |= ui
                                .add_enabled(!experimental_ipc,
                                    egui::Slider::new(
                                        &mut model.leg_contact.chest_pressure,
                                        0.0..=2.0,
                                    )
                                    .text("Податливость груди"),
                                )
                                .changed();
                            ui.add_enabled_ui(!experimental_ipc, |ui| ui.horizontal(|ui| {
                                ui.label("Отталкивание");
                                for (value, label) in [(0.0, "0"), (0.2, "0,2"), (0.5, "0,5")] {
                                    changed |= ui.selectable_value(&mut model.leg_contact.repulsion, value, label)
                                        .on_hover_text("Сила дополнительной коррекции пересечений руки и груди")
                                        .changed();
                                }
                            }));
                            ui.checkbox(&mut self.show_chest_mask, "Показать маску груди");
                        }
                        }
                        if space == Workspace::Model {
                            if model.breasts.iter().any(Option::is_some) {
                            ui.horizontal(|ui| {
                                ui.label("Грудь");
                                for (name, id) in ["Правая", "Левая"].into_iter().zip(model.breasts)
                                {
                                    if ui
                                        .add_enabled(
                                            id.is_some(),
                                            egui::Button::new(name).selected(model.joint == id),
                                        )
                                        .clicked()
                                    {
                                        model.joint = id;
                                    }
                                }
                            });
                        }
                        for (side, ids) in [
                            ("Левая рука", &model.arms[..2]),
                            ("Правая рука", &model.arms[2..]),
                        ] {
                            ui.horizontal(|ui| {
                                ui.label(side);
                                for (label, &id) in ["Плечо", "Локоть"].into_iter().zip(ids)
                                {
                                    if ui
                                        .add_enabled(
                                            id.is_some(),
                                            egui::Button::new(label).selected(model.joint == id),
                                        )
                                        .clicked()
                                    {
                                        model.joint = id;
                                    }
                                }
                            });
                        }
                        egui::ComboBox::from_label("Кость")
                            .selected_text(model.rig.joint_label(model.joint.unwrap_or(joint)))
                            .show_ui(ui, |ui| {
                                for &id in &model.rig.joint_ids {
                                    ui.selectable_value(
                                        &mut model.joint,
                                        Some(id),
                                        model.rig.joint_label(id),
                                    );
                                }
                            });
                        let offset = &mut model.offsets[model.joint.unwrap()];
                        for (axis, value) in [
                            ("X", &mut offset.x),
                            ("Y", &mut offset.y),
                            ("Z", &mut offset.z),
                        ] {
                            changed |= ui
                                .add(
                                    egui::Slider::new(value, -180.0..=180.0)
                                        .text(axis)
                                        .suffix("°"),
                                )
                                .changed();
                        }
                        if ui.add_enabled(!self.core_reset_pending, egui::Button::new("Сбросить позу")).clicked() {
                            model.offsets.fill(Vec3::ZERO);
                            model.rig.clear_manual_arc_history();
                            if self.core.is_some() {
                                // A reset is an ordered step even if another pose arrives before submission.
                                self.core_reset_pending = true;
                                self.core_dirty = false;
                                changed = false;
                            } else {
                                changed = true;
                            }
                        }
                        }
                    }
                });
            });
            self.layout.left = panel.response.rect.width();
        }
        if self.layout.properties && !self.skinning_audit {
            let panel = egui::SidePanel::right("viewer_properties")
                .default_width(self.layout.width(ctx, true))
                .min_width(170.0)
                .max_width((ctx.screen_rect().width() * 0.33).max(170.0))
                .show(ctx, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.skeleton.panel(ui, &mut self.layout.skeleton_open);
                        if self.skeleton.polygonal {
                            egui::ComboBox::from_id_salt("display_bone_part")
                                .selected_text(self.skeleton_part.unwrap_or("Обычная кость"))
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.skeleton_part,
                                        None,
                                        "Обычная кость",
                                    );
                                    for bone in &self.geometric_bones {
                                        ui.selectable_value(
                                            &mut self.skeleton_part,
                                            Some(bone.name),
                                            bone.name,
                                        );
                                    }
                                });
                        }
                    });
                });
            self.layout.right = panel.response.rect.width();
        }
        PanelChanges {
            pose: changed,
            colors: refresh_colors,
            edit: enter_bone_edit,
        }
    }
}
