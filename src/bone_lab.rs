mod audit;
mod drawing;
mod library;
mod scene;

use std::{path::PathBuf, time::Instant};

use eframe::{
    egui::{self, Color32, Pos2, Rect, Stroke},
    egui_wgpu,
};
use glam::{Vec2, Vec3};
use library::{Guides, Kind, Template, ADAPTIVE, AFR, AFR_V2, AFR_V3};

use crate::{
    camera::{plane_intersection, Camera},
    render,
};
use scene::{Bone, Scene};

const TITLE: &str = "KAF — Anatomical Bone Lab";

pub fn run(audit: Option<PathBuf>, zonal_audit: bool) -> Result<(), Box<dyn std::error::Error>> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        depth_buffer: render::DEPTH_BITS,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 810.0])
            .with_min_inner_size([740., 480.]),
        ..Default::default()
    };
    eframe::run_native(
        TITLE,
        options,
        Box::new(move |cc| {
            let renderer = cc
                .wgpu_render_state
                .clone()
                .ok_or("Нет WGPU для лаборатории")?;
            Ok(Box::new(Lab::new(renderer, audit, zonal_audit)))
        }),
    )?;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Select,
    Move,
    Rotate,
    Scale,
    Vertex,
}

struct Drag {
    start: Pos2,
    bone: Bone,
    vertex: Option<usize>,
}

struct Lab {
    templates: Vec<Template>,
    scene: Scene,
    other_scene: Scene,
    adaptive_group: bool,
    other_file: String,
    selected: Option<u64>,
    isolated: bool,
    grid: bool,
    overlay: bool,
    deviations: bool,
    axes: bool,
    afr_axis: bool,
    afr_curve: bool,
    afr_sections: bool,
    afr_closed_curve: bool,
    afr_longitudinal: bool,
    afr_transverse: bool,
    afr_poles: bool,
    afr_resistance: bool,
    quad_layers: drawing::QuadLayers,
    quad_flow: bool,
    joints: bool,
    tool: Tool,
    vertex: Option<usize>,
    drag: Option<Drag>,
    camera: Camera,
    renderer: egui_wgpu::RenderState,
    mesh: drawing::Cache,
    dirty: bool,
    file: String,
    status: String,
    audit: Option<audit::Audit>,
}

impl Lab {
    fn new(renderer: egui_wgpu::RenderState, audit: Option<PathBuf>, zonal_audit: bool) -> Self {
        let templates = library::templates();
        let scene = Scene::assembly(&templates, ADAPTIVE);
        let other_scene = Scene::assembly(&templates, 1);
        let audit = audit.map(|path| audit::Audit::new(path, &templates, zonal_audit));
        let mut lab = Self {
            templates,
            scene,
            other_scene,
            adaptive_group: true,
            other_file: "shoulder".into(),
            selected: Some(1),
            isolated: false,
            grid: false,
            overlay: false,
            deviations: false,
            axes: false,
            afr_axis: false,
            afr_curve: false,
            afr_sections: false,
            afr_closed_curve: false,
            afr_longitudinal: false,
            afr_transverse: false,
            afr_poles: false,
            afr_resistance: false,
            quad_layers: drawing::QuadLayers::default(),
            quad_flow: false,
            joints: false,
            tool: Tool::Select,
            vertex: None,
            drag: None,
            camera: Camera::default(),
            renderer,
            mesh: drawing::Cache::default(),
            dirty: true,
            file: "shoulder-adaptive".into(),
            status: String::new(),
            audit,
        };
        lab.view(0.38, 0.12, false);
        lab.frame_scene();
        lab
    }

    fn template(&self, bone: &Bone) -> &Template {
        self.templates
            .iter()
            .find(|t| t.id == bone.template && t.lod == bone.lod)
            .expect("scene references library")
    }

    fn guides(&self, bone: &Bone) -> Option<&Guides> {
        self.templates
            .iter()
            .find(|t| t.id == bone.template && t.lod == AFR)?
            .guides
            .as_ref()
    }

    fn view(&mut self, yaw: f32, pitch: f32, ortho: bool) {
        self.camera.orient(yaw, pitch);
        self.camera.orthographic = ortho;
    }

    fn choose(&mut self, id: Option<u64>) {
        if self.selected != id {
            self.vertex = None;
            self.selected = id;
            self.dirty |= self.isolated
                || self.overlay
                || self.afr_resistance
                || self.quad_layers != drawing::QuadLayers::default()
                || self.deviations;
        }
    }

    fn selection(&self) -> Option<usize> {
        self.scene
            .bones
            .iter()
            .position(|b| Some(b.id) == self.selected)
    }

    fn frame_scene(&mut self) {
        let points = self
            .scene
            .bones
            .iter()
            .filter(|b| !self.isolated || Some(b.id) == self.selected)
            .flat_map(|b| b.shape(self.template(b)).map(|p| b.transform(p)));
        let bounds = points.fold(None, |bounds: Option<(Vec3, Vec3)>, p| {
            Some(bounds.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))))
        });
        if let Some((lo, hi)) = bounds {
            self.camera
                .frame((lo + hi) * 0.5, (hi - lo).max_element() * 0.49);
        }
    }

    fn result(&mut self, result: Result<u64, &str>) {
        match result {
            Ok(id) => {
                self.choose(Some(id));
                self.dirty = true;
                self.status.clear();
            }
            Err(msg) => self.status = msg.into(),
        }
    }

    fn properties(&mut self, ui: &mut egui::Ui) {
        ui.heading("Экземпляр");
        let Some(i) = self.selection() else {
            return;
        };
        let b = &self.scene.bones[i];
        let t = self.template(b);
        ui.strong(t.kind.name());
        ui.label(t.id);
        ui.small(if t.kind.bilateral() {
            if b.mirrored {
                "Правая"
            } else {
                "Левая"
            }
        } else if t.kind == Kind::Rib {
            "Правая"
        } else {
            "Центральная"
        });
        ui.label(format!(
            "{} вершин · {} рёбер",
            t.points.len(),
            t.edge_count
        ));
        ui.label(format!(
            "{} квадов · {} треугольных граней",
            t.quads.len(),
            t.stats.triangle_faces
        ));
        ui.label(format!("{} треугольников в рендере", t.triangles.len()));
        let size = t.size * Vec3::from(b.scale) * 1000.0;
        ui.label(format!(
            "Габариты шаблона, мм: {:.0} × {:.0} × {:.0}",
            size.x, size.y, size.z
        ));
        let can_mirror = t.kind.bilateral();
        let id = b.id;
        let points = self.vertex.and_then(|v| b.shape(t).nth(v));
        let current_lod = b.lod;
        let mut lod = current_lod;
        let original = self
            .templates
            .iter()
            .find(|other| other.id == t.id && other.lod == 0)
            .unwrap();
        ui.horizontal_wrapped(|ui| {
            for other in self.templates.iter().filter(|other| other.id == t.id) {
                let name = match other.lod {
                    0 => "Исходная",
                    1 => "Предыдущая LOD 1",
                    2 => "Предыдущая LOD 2",
                    ADAPTIVE => "Адаптивная",
                    AFR => "AFR V1",
                    AFR_V2 => "AFR V2",
                    AFR_V3 => "AFR V3",
                    _ => unreachable!(),
                };
                ui.selectable_value(&mut lod, other.lod, name);
            }
        });
        if current_lod > 0 {
            ui.small(format!(
                "Отклонение, мм: среднее {:.3} · P95 {:.3} · макс. выборки {:.3}",
                t.stats.mean_mm, t.stats.p95_mm, t.stats.max_sample_mm
            ));
            let area = (t.stats.area_m2 / original.stats.area_m2 - 1.0) * 100.0;
            let volume =
                (t.stats.sum_closed_volume_m3 / original.stats.sum_closed_volume_m3 - 1.0) * 100.0;
            ui.small(format!("Площадь {area:+.2} % · объём {volume:+.2} %"));
            ui.small(format!(
                "Замкнуто компонентов: {}/{}",
                t.stats.closed_components, t.stats.source_components
            ));
            if b.is_edited() {
                ui.small("Метрики исходного LOD · карта после правки скрыта");
            }
        }
        if lod != current_lod {
            self.scene.bones[i].lod = lod;
            self.vertex = None;
            self.dirty = true;
            return;
        }
        ui.separator();
        let b = &mut self.scene.bones[i];
        let vector = |ui: &mut egui::Ui,
                      label: &str,
                      values: &mut [f32; 3],
                      speed: f32,
                      min: f32,
                      max: f32| {
            ui.label(label);
            ui.horizontal(|ui| {
                values
                    .iter_mut()
                    .zip(["X ", "Y ", "Z "])
                    .fold(false, |dirty, (value, axis)| {
                        ui.add(
                            egui::DragValue::new(value)
                                .speed(speed)
                                .range(min..=max)
                                .prefix(axis),
                        )
                        .changed()
                            || dirty
                    })
            })
            .inner
        };
        self.dirty |= vector(ui, "Положение, м", &mut b.position, 0.001, -10.0, 10.0);
        self.dirty |= vector(ui, "Вращение, °", &mut b.rotation_deg, 0.5, -360.0, 360.0);
        self.dirty |= vector(ui, "Масштаб", &mut b.scale, 0.01, 0.01, 20.0);
        if let (Some(vertex), Some(point)) = (self.vertex, points) {
            let mut xyz = point.to_array();
            if vector(
                ui,
                &format!("Вершина {vertex}, м"),
                &mut xyz,
                0.0005,
                -1.0,
                1.0,
            ) {
                let t = self.template(&self.scene.bones[i]);
                let mut candidate: Vec<_> = self.scene.bones[i].shape(t).collect();
                candidate[vertex] = xyz.into();
                if library::valid(t, &candidate) {
                    let bone = &mut self.scene.bones[i];
                    let id = self
                        .templates
                        .iter()
                        .position(|t| t.id == bone.template && t.lod == bone.lod)
                        .unwrap();
                    bone.set_vertex(&self.templates[id], vertex, xyz.into());
                    self.status.clear();
                    self.dirty = true;
                } else {
                    self.status = "Положение нарушает геометрию.".into();
                }
            }
        }
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            if ui.button("Копия").clicked() {
                let r = self.scene.copy(id, false);
                self.result(r);
            }
            if ui
                .add_enabled(can_mirror, egui::Button::new("Зеркальная копия"))
                .clicked()
            {
                let r = self.scene.copy(id, true);
                self.result(r);
            }
            if ui.button("Удалить").clicked() {
                self.scene.bones.remove(i);
                self.choose(self.scene.bones.last().map(|b| b.id));
                self.dirty = true;
            }
        });
        if let Some(t) = self
            .selection()
            .map(|i| self.template(&self.scene.bones[i]))
        {
            ui.separator();
            ui.collapsing("Суставные площадки", |ui| {
                for j in &t.landmarks {
                    ui.label(&j.name);
                    ui.small(format!("{} → {}", j.surface, j.connects));
                }
            });
        }
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        ui.heading("Библиотека костей");
        ui.hyperlink_to(
            "BodyParts3D 4.0 · CC BY 4.0",
            "https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html",
        );
        let mut adaptive = self.adaptive_group;
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut adaptive, true, "Рабочая группа");
            ui.selectable_value(&mut adaptive, false, "Библиотека");
        });
        if adaptive != self.adaptive_group {
            self.adaptive_group = adaptive;
            std::mem::swap(&mut self.scene, &mut self.other_scene);
            std::mem::swap(&mut self.file, &mut self.other_file);
            self.selected = self.scene.bones.first().map(|b| b.id);
            self.vertex = None;
            self.drag = None;
            self.isolated = false;
            self.dirty = true;
            self.status.clear();
            self.frame_scene();
        }
        let lod = if self.adaptive_group { ADAPTIVE } else { 1 };
        for i in 0..self.templates.len() {
            if self.templates[i].lod != lod || self.templates[i].kind == Kind::Rib {
                continue;
            }
            if ui
                .button(self.templates[i].kind.name())
                .on_hover_text("Добавить шаблон в сцену")
                .clicked()
            {
                let center = self.scene.bones.is_empty();
                let r = self.scene.add(&self.templates[i]);
                self.result(r);
                if center || self.isolated {
                    self.frame_scene();
                }
            }
        }
        if ui.button("Правое VII ребро · AFR").clicked() {
            let rib = self
                .templates
                .iter()
                .find(|t| t.kind == Kind::Rib && t.lod == AFR_V3)
                .unwrap();
            let result = self.scene.add(rib);
            if result.is_ok() {
                self.isolated = true;
            }
            self.result(result);
            self.frame_scene();
        }
        ui.separator();
        ui.heading("Сцена");
        if ui.button("Собрать плечевой пояс").clicked() {
            self.scene = Scene::assembly(&self.templates, lod);
            self.choose(Some(1));
            self.vertex = None;
            self.isolated = false;
            self.dirty = true;
            self.frame_scene();
        }
        if ui.button("Пустая сцена").clicked() {
            self.scene = Scene::default();
            self.choose(None);
            self.isolated = false;
            self.dirty = true;
        }
        let mut selected = self.selected;
        for b in &self.scene.bones {
            let t = self.template(b);
            let name = format!(
                "{}{}  #{:02}",
                t.kind.name(),
                if t.kind.bilateral() {
                    if b.mirrored {
                        " · R"
                    } else {
                        " · L"
                    }
                } else {
                    ""
                },
                b.id
            );
            ui.selectable_value(&mut selected, Some(b.id), name);
        }
        self.choose(selected);
        ui.separator();
        ui.label("Путь к сцене");
        ui.text_edit_singleline(&mut self.file);
        ui.horizontal(|ui| {
            if ui.button("Сохранить").clicked() {
                let path = PathBuf::from(self.file.trim().trim_matches('"'));
                let result = if path.as_os_str().is_empty() {
                    Err("Укажите имя файла.".into())
                } else {
                    self.scene.save(&path)
                };
                self.status = result.map_or_else(|e| e, |()| "Конфигурация сохранена.".into());
            }
            if ui.button("Открыть").clicked() {
                match Scene::load(
                    &PathBuf::from(self.file.trim().trim_matches('"')),
                    &self.templates,
                ) {
                    Ok(scene) => {
                        self.scene = scene;
                        self.choose(self.scene.bones.first().map(|b| b.id));
                        self.vertex = None;
                        self.dirty = true;
                        self.frame_scene();
                        self.status = "Конфигурация открыта.".into();
                    }
                    Err(error) => self.status = error,
                }
            }
        });
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            for (name, yaw, pitch) in [
                ("Спереди", 0., 0.),
                ("Сзади", std::f32::consts::PI, 0.),
                ("Сбоку", std::f32::consts::FRAC_PI_2, 0.),
            ] {
                if ui.button(name).clicked() {
                    self.view(yaw, pitch, true);
                }
            }
            if ui.button("Перспектива").clicked() {
                self.view(0.66, 0.25, false);
            }
            if ui.button("К объектам").clicked() {
                self.frame_scene();
            }
        });
        ui.horizontal_wrapped(|ui| {
            for (tool, name) in [
                (Tool::Select, "Выбор"),
                (Tool::Move, "Сдвиг"),
                (Tool::Rotate, "Вращение"),
                (Tool::Scale, "Масштаб"),
                (Tool::Vertex, "Вершины"),
            ] {
                if ui.selectable_value(&mut self.tool, tool, name).changed() && tool != Tool::Vertex
                {
                    self.vertex = None;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.grid, "Сетка");
            if ui.checkbox(&mut self.overlay, "Контур LOD 0").changed() {
                self.dirty = true;
            }
            if ui.checkbox(&mut self.deviations, "Отклонения").changed() {
                self.dirty = true;
            }
            ui.checkbox(&mut self.axes, "Оси XYZ");
            ui.checkbox(&mut self.joints, "Суставы");
            if ui.checkbox(&mut self.isolated, "Изолировать").changed() {
                self.dirty = true;
                self.frame_scene();
            }
        });
        let bone = self.selection().map(|i| &self.scene.bones[i]);
        if bone.is_some_and(|b| matches!(b.lod, AFR_V2 | AFR_V3)) {
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.afr_axis, "Главная ось AFR");
                ui.checkbox(&mut self.afr_closed_curve, "Замкнутая направляющая");
                ui.checkbox(&mut self.afr_longitudinal, "Продольные");
                ui.checkbox(&mut self.afr_transverse, "Поперечные");
                ui.checkbox(&mut self.afr_poles, "Полюса");
                if ui
                    .checkbox(&mut self.afr_resistance, "Карта сопротивления")
                    .changed()
                {
                    self.dirty = true;
                }
            });
        } else if bone.and_then(|b| self.guides(b)).is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.afr_axis, "Главная ось AFR");
                ui.checkbox(&mut self.afr_curve, "Центральная кривая AFR");
                ui.checkbox(&mut self.afr_sections, "Сечения AFR");
            });
        }
        if self
            .selection()
            .is_some_and(|i| self.scene.bones[i].lod == AFR_V3)
        {
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.quad_flow, "Ряды полигонов");
                for (value, label) in [
                    (&mut self.quad_layers.zones, "Зоны"),
                    (&mut self.quad_layers.faces, "Квады и треугольники"),
                    (&mut self.quad_layers.conflicts, "Конфликты"),
                    (&mut self.quad_layers.diffusion, "Диффузия"),
                    (&mut self.quad_layers.smoothness, "Плавность"),
                ] {
                    if ui.checkbox(value, label).changed() {
                        self.dirty = true;
                    }
                }
            });
        }
    }

    fn rebuild(&mut self) {
        let selected = self.selected;
        let isolated = self.isolated;
        let templates = &self.templates;
        let mut quad = self.quad_layers;
        quad.deviation = self.deviations && quad != drawing::QuadLayers::default();
        self.mesh.update(
            self.scene
                .bones
                .iter()
                .enumerate()
                .filter(|(_, b)| !isolated || selected == Some(b.id))
                .map(|(i, b)| {
                    (
                        i,
                        b,
                        templates
                            .iter()
                            .find(|t| t.id == b.template && t.lod == b.lod)
                            .unwrap(),
                    )
                }),
            self.scene.bones.len(),
            self.deviations,
            if self.afr_resistance { selected } else { None },
            selected.map(|id| (id, quad)),
        );
        if self.overlay {
            if let Some(b) = self
                .scene
                .bones
                .iter()
                .find(|b| Some(b.id) == self.selected && b.lod != 0)
            {
                let t = self
                    .templates
                    .iter()
                    .find(|t| t.id == b.template && t.lod == 0)
                    .unwrap();
                self.mesh.append_reference(b, t);
            }
        }
        self.dirty = false;
        let len = self.mesh.vertices.len();
        if len == 0 {
            return;
        }
        if self.mesh.uploaded != len {
            let indices: Vec<_> = (0..len as u32).collect();
            render::init(&self.renderer, &self.mesh.vertices, &indices);
            self.mesh.uploaded = len;
        } else {
            render::upload(&self.renderer, &self.mesh.vertices, false);
        }
    }

    fn pick(&mut self, rect: Rect, p: Pos2) {
        if self.tool == Tool::Vertex {
            let Some(i) = self.selection() else {
                return;
            };
            let matrix = self.camera.view_projection(rect.aspect_ratio());
            self.vertex = self
                .mesh
                .points(i)
                .iter()
                .enumerate()
                .filter_map(|(id, &v)| {
                    let distance = drawing::screen(matrix, rect, v)?.distance(p);
                    (distance <= 10.0).then_some((
                        id,
                        distance,
                        v.distance_squared(self.camera.position()),
                    ))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2)))
                .map(|(id, _, _)| id);
        } else {
            let (origin, dir) = drawing::ray(&self.camera, rect, p);
            let hit = self
                .scene
                .bones
                .iter()
                .enumerate()
                .map(|(i, b)| (b, self.mesh.points(i)))
                .filter(|(_, points)| !points.is_empty())
                .flat_map(|(b, points)| {
                    self.template(b).triangles.iter().filter_map(move |ids| {
                        let [a, b0, c] = ids.map(|i| points[i]);
                        crate::physics::ray_triangle(origin, dir, a, b0, c).map(|(d, _)| (d, b.id))
                    })
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, id)| id);
            if hit.is_some() || !self.isolated {
                self.choose(hit);
            }
        }
    }

    fn start_drag(&mut self, rect: Rect, pointer: Pos2) {
        self.pick(rect, pointer);
        if let Some(i) = self.selection().filter(|_| {
            self.tool != Tool::Select && (self.tool != Tool::Vertex || self.vertex.is_some())
        }) {
            self.drag = Some(Drag {
                start: pointer,
                bone: self.scene.bones[i].clone(),
                vertex: self.vertex,
            });
        }
    }

    fn drag(&mut self, rect: Rect, pointer: Pos2) {
        let Some(drag) = &self.drag else {
            return;
        };
        let Some(i) = self.selection() else {
            return;
        };
        let mut next = drag.bone.clone();
        let anchor = Vec3::from(next.position);
        let normal = (self.camera.position() - self.camera.target).normalize();
        let pan = |p| {
            let (o, d) = drawing::ray(&self.camera, rect, p);
            plane_intersection(o, d, anchor, normal)
        };
        let offset = pan(pointer)
            .zip(pan(drag.start))
            .map_or(Vec3::ZERO, |(b, a)| b - a);
        let delta = pointer - drag.start;
        match self.tool {
            Tool::Move => {
                next.position = (anchor + offset)
                    .clamp(Vec3::splat(-10.), Vec3::splat(10.))
                    .into()
            }
            Tool::Rotate => {
                next.rotation_deg[1] = (next.rotation_deg[1] + delta.x * 0.6).rem_euclid(360.);
                next.rotation_deg[0] = (next.rotation_deg[0] + delta.y * 0.6).rem_euclid(360.);
            }
            Tool::Scale => {
                next.scale = next
                    .scale
                    .map(|s| (s * (delta.x * 0.012).clamp(-5., 5.).exp()).clamp(0.01, 20.))
            }
            Tool::Vertex => {
                if let Some(vertex) = drag.vertex {
                    let t = self.template(&next);
                    let point = next.shape(t).nth(vertex);
                    if let Some(point) = point {
                        let p = point + next.inverse_vector(offset);
                        next.set_vertex(t, vertex, p);
                    }
                }
            }
            Tool::Select => {}
        }
        self.scene.bones[i] = next;
        self.dirty = true;
    }

    fn finish_drag(&mut self, cancel: bool) {
        let Some(drag) = self.drag.take() else {
            return;
        };
        if let Some(i) = self.selection() {
            let b = &self.scene.bones[i];
            let t = self.template(b);
            if cancel
                || (drag.vertex.is_some() && !library::valid(t, &b.shape(t).collect::<Vec<_>>()))
            {
                self.scene.bones[i] = drag.bone;
                self.dirty = true;
                self.status = if cancel {
                    "Жест отменён."
                } else {
                    "Правка отклонена: недопустимая геометрия."
                }
                .into();
            } else {
                self.status.clear();
            }
        }
    }

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let size = ui.available_size() - egui::vec2(0., 24.);
        let (rect, response) = ui.allocate_exact_size(
            size.max(egui::Vec2::splat(1.0)),
            egui::Sense::click_and_drag(),
        );
        if self.dirty {
            self.rebuild();
        }
        let delta = ui.input(|i| i.pointer.delta());
        if response.dragged_by(egui::PointerButton::Middle) && self.drag.is_none() {
            if ui.input(|i| i.modifiers.shift) {
                self.camera.pan(Vec2::new(delta.x, delta.y), rect.height());
            } else {
                self.camera.orbit(Vec2::new(delta.x, delta.y));
            }
        }
        if response.hovered() && self.drag.is_none() {
            self.camera.zoom(ui.input(|i| i.raw_scroll_delta.y));
        }
        if response.drag_started_by(egui::PointerButton::Primary) {
            if let Some(p) = ui.input(|i| i.pointer.press_origin()) {
                self.start_drag(rect, p);
            }
        }
        if let Some(p) = response
            .interact_pointer_pos()
            .filter(|_| response.dragged_by(egui::PointerButton::Primary))
        {
            self.drag(rect, p);
        }
        if response.drag_stopped_by(egui::PointerButton::Primary)
            || ui.input(|i| i.key_pressed(egui::Key::Escape) || !i.focused)
        {
            self.finish_drag(ui.input(|i| i.key_pressed(egui::Key::Escape) || !i.focused));
        }
        if let Some(p) = response
            .interact_pointer_pos()
            .filter(|_| response.clicked_by(egui::PointerButton::Primary))
        {
            self.pick(rect, p);
        }
        if self.dirty {
            self.rebuild();
        }
        let matrix = self.camera.view_projection(rect.aspect_ratio());
        ui.painter()
            .rect_filled(rect, 6., Color32::from_rgb(19, 24, 32));
        if !self.mesh.vertices.is_empty() {
            render::draw(
                ui.painter(),
                rect,
                matrix,
                self.camera.position(),
                render::Display {
                    body: true,
                    opacity: 1.,
                    grid: self.grid,
                    polygon_strain: true,
                    mask: false,
                    joint_weights: false,
                    clay: false,
                    topology: Default::default(),
                    relief: false,
                    normal_map: false,
                    animated_folds: false,
                    folds_only: false,
                    dsn: false,
                    strain: false,
                    lighting: render::SkinLighting {
                        scattering: false,
                        ..Default::default()
                    },
                },
            );
        }
        let painter = ui.painter().with_clip_rect(rect);
        for (i, bone) in self
            .scene
            .bones
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.mesh.points(*i).is_empty())
        {
            let active = self.selected == Some(bone.id);
            let t = self.template(bone);
            if active {
                let draw = |points: &[[f32; 3]], stroke| {
                    for pair in points.windows(2) {
                        let screen = |point: [f32; 3]| {
                            drawing::screen(matrix, rect, bone.transform(point.into()))
                        };
                        if let Some((a, b)) = screen(pair[0]).zip(screen(pair[1])) {
                            painter.line_segment([a, b], stroke);
                        }
                    }
                };
                if self.quad_flow {
                    if let Some(data) = &t.quad_diagnostics {
                        let points = self.mesh.points(i);
                        for (edges, color) in [
                            (&data.along, Color32::from_rgb(113, 250, 168)),
                            (&data.around, Color32::from_rgb(105, 181, 255)),
                        ] {
                            for &[a, b] in edges {
                                let pair = drawing::screen(matrix, rect, points[a])
                                    .zip(drawing::screen(matrix, rect, points[b]));
                                if let Some((a, b)) = pair {
                                    painter.line_segment([a, b], Stroke::new(1.0_f32, color));
                                }
                            }
                        }
                    }
                }
                if let Some(guides) = &t.closed_guides {
                    if self.afr_axis {
                        draw(&guides.axis, Stroke::new(1.5_f32, Color32::LIGHT_RED));
                    }
                    if self.afr_closed_curve {
                        draw(&guides.main, Stroke::new(2.0_f32, Color32::YELLOW));
                    }
                    if self.afr_longitudinal {
                        for line in &guides.longitudinal {
                            draw(line, Stroke::new(1.0_f32, Color32::LIGHT_GREEN));
                        }
                    }
                    if self.afr_transverse {
                        for line in &guides.transverse {
                            draw(line, Stroke::new(1.0_f32, Color32::LIGHT_BLUE));
                        }
                    }
                    if self.afr_poles {
                        for pole in guides.poles {
                            if let Some(at) =
                                drawing::screen(matrix, rect, bone.transform(pole.into()))
                            {
                                painter.circle_filled(at, 4.0, Color32::from_rgb(255, 164, 87));
                            }
                        }
                    }
                } else if let Some(guides) = self.guides(bone) {
                    if self.afr_sections {
                        for section in &guides.sections {
                            draw(section, Stroke::new(1.0_f32, Color32::LIGHT_BLUE));
                        }
                    }
                    if self.afr_axis {
                        draw(&guides.axis, Stroke::new(1.5_f32, Color32::LIGHT_RED));
                    }
                    if self.afr_curve {
                        draw(&guides.curve, Stroke::new(2.0_f32, Color32::YELLOW));
                    }
                }
            }
            if active && self.axes {
                let origin = Vec3::from(bone.position);
                if let Some(p) = drawing::screen(matrix, rect, origin) {
                    for (axis, name, color) in [
                        (Vec3::X, "X", Color32::LIGHT_RED),
                        (Vec3::Y, "Y", Color32::LIGHT_GREEN),
                        (Vec3::Z, "Z", Color32::LIGHT_BLUE),
                    ] {
                        let tip = origin
                            + bone.orientation() * (bone.handed_scale().signum() * axis) * 0.030;
                        if let Some(q) = drawing::screen(matrix, rect, tip) {
                            painter.line_segment([p, q], Stroke::new(1.5_f32, color));
                            painter.text(
                                q,
                                egui::Align2::CENTER_CENTER,
                                name,
                                egui::FontId::proportional(11.),
                                color,
                            );
                        }
                    }
                }
            }
            if self.joints {
                for joint in &t.landmarks {
                    for &face in &joint.faces {
                        let tri = t.triangles[face];
                        for j in 0..3 {
                            let a = drawing::screen(matrix, rect, self.mesh.points(i)[tri[j]]);
                            let b = drawing::screen(
                                matrix,
                                rect,
                                self.mesh.points(i)[tri[(j + 1) % 3]],
                            );
                            if let Some((a, b)) = a.zip(b) {
                                painter.line_segment(
                                    [a, b],
                                    Stroke::new(0.9_f32, Color32::LIGHT_BLUE),
                                );
                            }
                        }
                    }
                    if let Some(p) =
                        drawing::screen(matrix, rect, bone.transform(joint.center.into()))
                    {
                        painter.circle_filled(p, 4.0, Color32::LIGHT_BLUE);
                        if active {
                            painter.text(
                                p + egui::vec2(6., -3.),
                                egui::Align2::LEFT_BOTTOM,
                                &joint.name,
                                egui::FontId::proportional(11.),
                                Color32::LIGHT_BLUE,
                            );
                        }
                    }
                }
            }
            if active && self.tool == Tool::Vertex {
                for (id, &v) in self.mesh.points(i).iter().enumerate() {
                    if let Some(p) = drawing::screen(matrix, rect, v) {
                        painter.circle_filled(
                            p,
                            if Some(id) == self.vertex { 4.0 } else { 2.2 },
                            if Some(id) == self.vertex {
                                Color32::YELLOW
                            } else {
                                Color32::from_rgb(80, 210, 182)
                            },
                        );
                    }
                }
            }
        }
        let resistance = self
            .selection()
            .filter(|_| self.afr_resistance)
            .and_then(|i| {
                let bone = &self.scene.bones[i];
                (!bone.is_edited())
                    .then(|| self.template(bone).closed_guides.as_ref())
                    .flatten()
            });
        let zonal = self.selection().is_some_and(|i| {
            let bone = &self.scene.bones[i];
            bone.lod == AFR_V3 && !bone.is_edited()
        }) && self.quad_layers != drawing::QuadLayers::default();
        if zonal {
            if self.quad_layers.zones {
                ui.horizontal_wrapped(|ui| {
                    for (name, color) in [
                        "Ствол",
                        "Округлая",
                        "Сужение",
                        "Вогнутая",
                        "Выступ",
                        "Переход",
                        "Риск",
                        "Суставная",
                    ]
                    .into_iter()
                    .zip(drawing::ZONE_COLORS)
                    {
                        let [r, g, b] = color.map(|x| (x.sqrt() * 255.) as u8);
                        ui.colored_label(Color32::from_rgb(r, g, b), name);
                    }
                });
            }
            let mut labels = Vec::new();
            if self.quad_layers.faces {
                labels.push("Квады бирюзовые, треугольники оранжевые");
            }
            if self.quad_layers.conflicts {
                labels.push("Конфликты пурпурные");
            }
            if self.quad_layers.diffusion {
                labels.push("Диффузия зелёная");
            }
            if self.quad_layers.smoothness {
                labels.push("Синий 0°, красный 45° и выше");
            }
            if self.deviations {
                labels.push("Отклонение 0–2 мм");
            }
            if !labels.is_empty() {
                ui.small(labels.join(" · "));
            }
        } else if let Some(guide) = resistance {
            ui.small(format!(
                "Безразмерное сопротивление · серый 0 → красный {:.3} и выше (P95)",
                guide.resistance_limit
            ));
        } else if self.deviations {
            ui.small("Отклонение вершин от LOD 0 · серый 0 мм → красный 2 мм и больше");
        } else {
            ui.small("СКМ — вращение · Shift+СКМ — панорама · Колесо — масштаб камеры");
        }
    }
}

impl eframe::App for Lab {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        // The lab owns its state and only asks for continuous frames in the measured audit.
        let now = Instant::now();
        if let Some(mut audit) = self.audit.take() {
            if let Err(error) = audit.advance(self, ctx) {
                eprintln!("{error}");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            self.audit = Some(audit);
        }
        egui::TopBottomPanel::top("lab_title").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Anatomical Bone Lab");
                ui.separator();
                ui.label("Шаблоны плечевого пояса");
            });
        });
        egui::SidePanel::left("lab_library")
            .default_width(228.)
            .width_range(181.0..=320.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_enabled_ui(self.drag.is_none(), |ui| self.sidebar(ui));
                });
            });
        egui::SidePanel::right("lab_properties")
            .default_width(260.)
            .width_range(225.0..=340.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_enabled_ui(self.drag.is_none(), |ui| self.properties(ui));
                });
            });
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.add_enabled_ui(self.drag.is_none(), |ui| self.toolbar(ui));
            if !self.status.is_empty() {
                ui.label(&self.status);
            }
            self.viewport(ui);
        });
        if let Some(audit) = &mut self.audit {
            audit.cpu_frame(now.elapsed());
        }
    }
}
