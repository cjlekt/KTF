use super::*;

impl Editor {
    fn header(&mut self, ctx: &egui::Context, anatomy: bool) -> Outcome {
        let mut outcome = Outcome::Stay;
        let dirty = self.dirty();
        let working = self.gesture.is_some();
        if (dirty || working) && ctx.input(|input| input.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if !working {
                self.exit_dialog = true;
            }
        }
        let shortcut = !working
            && !self.exit_dialog
            && ctx.input_mut(|input| input.consume_key(egui::Modifiers::COMMAND, egui::Key::S));
        egui::TopBottomPanel::top("bone_edit_header").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        !working,
                        egui::Button::new(if anatomy {
                            "К анатомии"
                        } else {
                            "К модели"
                        }),
                    )
                    .clicked()
                {
                    if dirty {
                        self.exit_dialog = true;
                    } else {
                        outcome = Outcome::Exit;
                    }
                }
                ui.separator();
                ui.heading("Костные опоры");
                if ui
                    .add_enabled(!working && dirty, egui::Button::new("Сохранить профиль"))
                    .on_hover_text("Записать опоры для этой модели · Ctrl+S")
                    .clicked()
                    || (shortcut && dirty)
                {
                    match self.save() {
                        Ok(profiles) => {
                            outcome = Outcome::Saved {
                                profiles,
                                leave: false,
                            }
                        }
                        Err(error) => self.status = format!("Ошибка записи · {error}"),
                    }
                }
                if ui
                    .add_enabled(
                        !working && !self.undo.is_empty(),
                        egui::Button::new("Отменить"),
                    )
                    .on_hover_text("Ctrl+Z")
                    .clicked()
                {
                    self.history(false);
                }
                if ui
                    .add_enabled(
                        !working && !self.redo.is_empty(),
                        egui::Button::new("Повторить"),
                    )
                    .on_hover_text("Ctrl+Y")
                    .clicked()
                {
                    self.history(true);
                }
                if self.dirty() {
                    ui.weak("Есть несохранённые изменения");
                }
            });
        });
        if self.exit_dialog {
            let dialog = egui::Modal::new(egui::Id::new("bone_edit_leave")).show(ctx, |ui| {
                ui.heading("Сохранить правки опор?");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Сохранить и выйти").clicked() {
                        match self.save() {
                            Ok(profiles) => {
                                outcome = Outcome::Saved {
                                    profiles,
                                    leave: true,
                                }
                            }
                            Err(error) => self.status = format!("Ошибка записи · {error}"),
                        }
                        self.exit_dialog = false;
                    }
                    if ui.button("Выйти без сохранения").clicked() {
                        self.restore(self.saved.clone());
                        self.undo.clear();
                        self.redo.clear();
                        self.status.clear();
                        self.exit_dialog = false;
                        outcome = Outcome::Exit;
                    }
                    if ui.button("Продолжить правку").clicked() {
                        self.exit_dialog = false;
                    }
                });
            });
            if dialog.should_close() {
                self.exit_dialog = false;
            }
        }
        outcome
    }

    fn panel(&mut self, ui: &mut egui::Ui) {
        let mut chosen = self.active;
        ui.weak("Исходная поза модели");
        ui.strong("Опора");
        egui::ComboBox::from_id_salt("bone_part")
            .selected_text(part_title(&self.parts[self.active].id))
            .show_ui(ui, |ui| {
                for (i, part) in self.parts.iter().enumerate() {
                    ui.selectable_value(&mut chosen, i, part_title(&part.id))
                        .on_hover_text(&part.id);
                }
            });
        if chosen != self.active {
            self.select_part(chosen);
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(self.element == Element::Bone, "Целиком")
                .on_hover_text("Tab")
                .clicked()
            {
                self.set_element(Element::Bone);
            }
            if ui
                .selectable_label(self.element != Element::Bone, "Правка формы")
                .on_hover_text("Tab")
                .clicked()
            {
                self.set_element(self.edit_element);
            }
        });
        if self.element != Element::Bone {
            ui.horizontal_wrapped(|ui| {
                for (mode, label) in [
                    (Element::Vertex, "Вершины"),
                    (Element::Edge, "Рёбра"),
                    (Element::Face, "Грани"),
                ] {
                    if ui.selectable_label(self.element == mode, label).clicked() {
                        self.set_element(mode);
                    }
                }
            });
        }
        let count = if self.element == Element::Bone {
            self.objects.iter().filter(|&&selected| selected).count()
        } else {
            self.marked.len()
        };
        ui.weak(if self.picking_region {
            "Щёлкните по телу там, куда нужно привязать опору.".to_owned()
        } else if count == 0 {
            "Щёлкните по нужной опоре или элементу.".to_owned()
        } else if self.show_gizmo {
            "Потяните за цветную ручку в сцене.".to_owned()
        } else {
            format!("Выделено: {count}. Выберите инструмент для правки.")
        });

        ui.separator();
        ui.strong("Инструмент");
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(!self.show_gizmo, "Выбор")
                .on_hover_text("Q")
                .clicked()
            {
                self.show_gizmo = false;
            }
            for (tool, label, key) in [
                (Transform::Move, "Переместить", "G"),
                (Transform::Rotate, "Повернуть", "R"),
                (Transform::Scale, "Масштаб", "S"),
            ] {
                if ui
                    .selectable_label(self.show_gizmo && self.tool == tool, label)
                    .on_hover_text(key)
                    .clicked()
                {
                    self.tool = tool;
                    self.show_gizmo = true;
                }
            }
        });
        ui.checkbox(&mut self.mirror, "Править симметричную опору")
            .on_hover_text("Повторяет правку на противоположной стороне тела");

        ui.separator();
        ui.strong("Поверхность");
        ui.add(egui::Slider::new(&mut self.display.opacity, 0.0..=1.0).text("Видимость тела"));
        if ui
            .add_enabled(count > 0, egui::Button::new("Привязать к поверхности"))
            .on_hover_text("Проецирует выделенную геометрию на тело одним действием")
            .clicked()
        {
            self.project_selection();
        }
        ui.checkbox(&mut self.snap.enabled, "Привязывать при перемещении")
            .on_hover_text("Shift+Tab");
        ui.collapsing("Точная настройка привязки", |ui| {
            self.snap_panel(ui)
        });

        if !self.status.is_empty() {
            ui.label(&self.status);
        }
        ui.separator();
        ui.collapsing("Вид сцены", |ui| {
            ui.checkbox(&mut self.display.ordinary, "Показать исходный скелет");
            ui.checkbox(&mut self.display.in_front, "Видеть опоры сквозь тело");
            ui.checkbox(&mut self.display.faces, "Заливка опор");
            ui.checkbox(&mut self.display.vertices, "Показать вершины");
            ui.checkbox(&mut self.display.names, "Подписать опоры");
            ui.checkbox(&mut self.display.isolate, "Только выделенные опоры");
            ui.checkbox(&mut self.display.pivots, "Суставы скелета");
            ui.checkbox(&mut self.display.axes, "Оси скелета");
        });
        ui.collapsing("Дополнительно", |ui| {
            ui.checkbox(&mut self.local_axes, "Локальные оси инструмента");
            ui.checkbox(&mut self.bone_pivot, "Использовать центр опоры");
            ui.horizontal_wrapped(|ui| {
                if ui.button("Рамка").on_hover_text("B").clicked() {
                    self.box_select = true;
                }
                if ui.button("Всё").on_hover_text("A").clicked() {
                    self.select_all(true);
                }
                if ui.button("Снять выделение").clicked() {
                    self.select_all(false);
                }
                if ui
                    .add_enabled(
                        self.element == Element::Bone,
                        egui::Button::new("Копировать опору"),
                    )
                    .on_hover_text("Shift+D")
                    .clicked()
                {
                    self.duplicate_objects();
                }
            });
            if ui.button("Восстановить исходную форму").clicked() {
                self.reset_part();
            }
            let part = &self.parts[self.active];
            ui.weak(format!(
                "{} · вершин {} · квадов {}",
                part.id,
                part.points.len(),
                part.profile.quads.len()
            ));
        });
    }

    fn snap_panel(&mut self, ui: &mut egui::Ui) {
        egui::ComboBox::from_id_salt("bone_projection")
            .selected_text(match self.snap.projection {
                Projection::Nearest => "Ближайшая поверхность",
                Projection::View => "По направлению камеры",
                Projection::Axis => "По выбранной оси",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.snap.projection,
                    Projection::Nearest,
                    "Ближайшая поверхность",
                );
                ui.selectable_value(
                    &mut self.snap.projection,
                    Projection::View,
                    "По направлению камеры",
                );
                ui.selectable_value(
                    &mut self.snap.projection,
                    Projection::Axis,
                    "По выбранной оси",
                );
            });
        if self.snap.projection == Projection::Axis {
            ui.horizontal(|ui| {
                for ax in Axis::ALL {
                    ui.selectable_value(&mut self.snap.axis, ax, ax.label());
                }
            });
        }
        ui.add(egui::Slider::new(&mut self.snap.strength, 0. ..=1.).text("Сила"));
        ui.add(egui::Slider::new(&mut self.snap.offset, -0.25 ..=0.25).text("Смещение"))
    .on_hover_text("Со знаком вдоль нормали. Для открытой сетки знак не определяет внутреннюю область.");
        ui.add(egui::Slider::new(&mut self.snap.distance, 0.01..=0.8).text("Макс. расстояние"));
        ui.add(egui::Slider::new(&mut self.snap.radius, 0.10..=1.50).text("Радиус участка"));
        ui.checkbox(&mut self.snap.align, "Выровнять по нормали");
        ui.checkbox(&mut self.snap.preserve, "Сохранить форму")
            .on_hover_text("При выключении каждая вершина проецируется независимо");
        ui.horizontal(|ui| {
            if ui
                .selectable_label(self.picking_region, "Выбрать участок")
                .clicked()
                && self.gesture.is_none()
            {
                self.picking_region = !self.picking_region;
                if self.picking_region {
                    self.status = "Щёлкните по телу в нужной области.".into();
                }
            }
            if ui.button("Авто").clicked() {
                self.chosen_region = None;
                self.picking_region = false;
            }
        });
    }

    pub(in crate::model_view) fn update(
        &mut self,
        ctx: &egui::Context,
        layout: &mut super::super::Layout,
        anatomy: bool,
    ) -> Outcome {
        let outcome = self.header(ctx, anatomy);
        if matches!(outcome, Outcome::Exit | Outcome::Saved { leave: true, .. }) {
            return outcome;
        }
        let column_max = (ctx.screen_rect().width() * 0.45).max(190.);
        let panel = egui::SidePanel::right("bone_edit_controls")
            .default_width(310.0_f32.min(column_max))
            .min_width(190.)
            .max_width(column_max)
            .resizable(self.gesture.is_none())
            .show(ctx, |ui| {
                ui.set_min_width(ui.available_width());
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_enabled_ui(self.gesture.is_none(), |ui| self.panel(ui));
                });
            });
        layout.right = panel.response.rect.width();
        egui::CentralPanel::default().show(ctx, |ui| self.viewport(ui));
        outcome
    }
}

fn part_title(id: &str) -> String {
    let copy = copy_id(id);
    let name = match copy.map_or(id, |(source, _)| source) {
        "clavicle.L" => "Левая ключица",
        "clavicle.R" => "Правая ключица",
        "scapula.L" => "Левая лопатка",
        "scapula.R" => "Правая лопатка",
        other => other,
    };
    copy.map_or_else(
        || name.into(),
        |(_, number)| format!("{name}, копия {number}"),
    )
}
