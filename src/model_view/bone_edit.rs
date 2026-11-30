use std::{path::PathBuf, time::Instant};

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};
use glam::{Mat4, Quat, Vec2, Vec3};

use super::skeleton_display::{self, Overlay, Settings};

use crate::{
    body_mesh::BodyMesh,
    camera::{plane_intersection, Camera},
    data::Surface,
    geometric_bones::{self, MeshBone, Profile, Profiles},
    imported_rig::ImportedRig,
    render,
    surface_snap::{self, Hit, Index, Patch},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Element {
    Bone,
    Vertex,
    Edge,
    Face,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    Nearest,
    View,
    Axis,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Transform {
    Move,
    Rotate,
    Scale,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];
    fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }
    fn vector(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }
}

struct Snap {
    enabled: bool,
    projection: Projection,
    axis: Axis,
    distance: f32,
    radius: f32,
    offset: f32,
    strength: f32,
    align: bool,
    preserve: bool,
}

struct Part {
    bone: MeshBone,
    profile: Profile,
    to_world: Mat4,
    to_profile: Mat4,
    points: Vec<Vec3>,
    original: Option<Vec<Vec3>>,
}

type Snapshot = Vec<Vec<Vec3>>;

struct Gesture {
    before: Snapshot,
    pivot: Vec3,
    start: Pos2,
    transform: Transform,
    axis: Option<Axis>,
    patch: Option<Patch>,
    button_drag: bool,
    last_query: Option<(Pos2, Option<Axis>, bool)>,
}

pub(super) struct Editor {
    surface: Index,
    pub(super) display: Settings,
    rest_joints: Vec<([Vec3; 4], Vec3, String, usize)>,
    local_axes: bool,
    parts: Vec<Part>,
    rest: BodyMesh,
    path: PathBuf,
    profiles: Profiles,
    saved: Snapshot,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    gesture: Option<Gesture>,
    active: usize,
    selected: Vec<bool>,
    element: Element,
    tool: Transform,
    snap: Snap,
    chosen_region: Option<Hit>,
    picking_region: bool,
    mirror: bool,
    camera: Camera,
    status: String,
    pub(super) active_mode: bool,
}

pub(super) enum Outcome {
    Stay,
    Exit,
    Saved(Profiles),
}

impl Editor {
    pub(super) fn new(rig: &ImportedRig, body: &Surface) -> Result<Self, String> {
        let start = Instant::now();
        let blades =
            Profile::read("KAF_SCAPULA_PROFILE", Profile::scapula).map_err(|e| e.to_string())?;
        let clavicles =
            Profile::read("KAF_CLAVICLE_PROFILE", Profile::clavicle).map_err(|e| e.to_string())?;
        let bind_frame = rig.bone_bind_frames();
        let parts: Vec<_> = rig
            .clavicular_supports(&clavicles)
            .into_iter()
            .chain(rig.scapular_supports(&blades))
            .map(|bone| {
                let frame = bind_frame(bone.anchor);
                let to_world = frame * bone.profile_to_local;
                let default = if bone.name.starts_with("clavicle") {
                    &clavicles
                } else {
                    &blades
                };
                let profile = rig.bone_profiles.get(bone.name).unwrap_or(default).clone();
                let points = bone
                    .vertices
                    .iter()
                    .map(|&p| frame.transform_point3(Vec3::from(p)))
                    .collect();
                let original = (profile.triangles == default.triangles
                    && profile.quads == default.quads
                    && profile.vertices.len() == default.vertices.len())
                .then(|| {
                    default
                        .vertices
                        .iter()
                        .map(|&point| to_world.transform_point3(Vec3::from(point)))
                        .collect()
                });
                Part {
                    bone,
                    profile,
                    to_world,
                    to_profile: to_world.inverse(),
                    points,
                    original,
                }
            })
            .collect();
        let first = parts
            .first()
            .ok_or("В модели нет распознанных костных опор.")?;
        let selected = vec![false; first.points.len()];
        let saved = parts.iter().map(|p| p.points.clone()).collect();
        let mask = vec![0.; body.rest.len()];
        let mut rest = BodyMesh::new(body, &mask);
        rest.set_imported_uv(&rig.appearance.face_uv);
        rest.update(body, &body.rest, &mask, false);
        let mut camera = Camera::for_body();
        camera.target.y = body
            .rest
            .iter()
            .map(|p| p.y)
            .fold(f32::NEG_INFINITY, f32::max)
            - 0.48;
        camera.zoom(590.);
        let surface = Index::new(body);
        let rest_joints = rig
            .display_joint_parents()
            .map(|(id, parent)| {
                let frame = bind_frame(id);
                let origin = frame.w_axis.truncate();
                let start = parent.map_or(origin, |parent| bind_frame(parent).w_axis.truncate());
                (
                    [
                        origin,
                        frame.x_axis.truncate(),
                        frame.y_axis.truncate(),
                        frame.z_axis.truncate(),
                    ],
                    start,
                    rig.joint_label(id),
                    id,
                )
            })
            .collect();
        let path = rig
            .bone_profile_path
            .clone()
            .ok_or("Файл модели не задан.")?;
        Ok(Self {
            surface,
            display: Settings::default(),
            rest_joints,
            local_axes: false,
            parts,
            rest,
            path,
            profiles: rig.bone_profiles.clone(),
            saved,
            undo: Vec::new(),
            redo: Vec::new(),
            gesture: None,
            active: 0,
            selected,
            element: Element::Bone,
            tool: Transform::Move,
            snap: Snap {
                enabled: false,
                projection: Projection::Nearest,
                axis: Axis::Z,
                distance: 0.30,
                radius: 0.62,
                offset: 0.,
                strength: 1.,
                align: false,
                preserve: false,
            },
            chosen_region: None,
            picking_region: false,
            mirror: false,
            camera,
            status: format!(
                "Rest Pose · индекс {:.0} мс",
                start.elapsed().as_secs_f64() * 1000.
            ),
            active_mode: true,
        })
    }

    pub(super) fn upload(&self, renderer: &eframe::egui_wgpu::RenderState) {
        render::init(renderer, &self.rest.vertices, &self.rest.indices);
    }

    fn snapshot(&self) -> Snapshot {
        self.parts.iter().map(|p| p.points.clone()).collect()
    }
    fn restore(&mut self, state: Snapshot) {
        for (part, points) in self.parts.iter_mut().zip(state) {
            part.points = points;
        }
    }
    fn commit(&mut self, before: Snapshot) {
        if self.parts.iter().zip(&before).all(|(p, a)| p.points == *a) {
            return;
        }
        if self.undo.len() == 32 {
            self.undo.remove(0);
        }
        self.undo.push(before);
        self.redo.clear();
    }
    fn history(&mut self, redo: bool) {
        let old = if redo {
            self.redo.pop()
        } else {
            self.undo.pop()
        };
        if let Some(old) = old {
            let current = self.snapshot();
            if redo {
                self.undo.push(current);
            } else {
                self.redo.push(current);
            }
            self.restore(old);
        }
    }
    fn dirty(&self) -> bool {
        self.parts
            .iter()
            .zip(&self.saved)
            .any(|(p, old)| p.points != *old)
    }
    fn save(&mut self) -> Result<Profiles, String> {
        let mut profiles = self.profiles.clone();
        for (part, saved) in self.parts.iter().zip(&self.saved) {
            if part.points == *saved {
                continue;
            }
            let mut profile = part.profile.clone();
            profile.vertices = part
                .points
                .iter()
                .map(|&p| part.to_profile.transform_point3(p).to_array())
                .collect();
            profiles.insert(part.bone.name.into(), profile);
        }
        geometric_bones::save_sidecar(&self.path, &profiles)?;
        self.profiles = profiles.clone();
        self.saved = self.snapshot();
        self.status = format!("Сохранено · {}", self.path.display());
        Ok(profiles)
    }

    fn select_part(&mut self, index: usize) {
        self.active = index;
        self.selected = vec![false; self.parts[index].points.len()];
        self.chosen_region = None;
        if self.element == Element::Bone {
            self.selected.fill(true);
        }
    }

    fn direction(&self, axis: Axis) -> Vec3 {
        if self.local_axes {
            self.parts[self.active]
                .to_world
                .transform_vector3(axis.vector())
                .normalize_or_zero()
        } else {
            axis.vector()
        }
    }

    fn mirror_part(&self) -> Option<usize> {
        let name = self.parts[self.active].bone.name;
        let (stem, side) = name.rsplit_once('.')?;
        let side = match side {
            "L" => "R",
            "R" => "L",
            _ => return None,
        };
        self.parts
            .iter()
            .position(|part| part.bone.name.rsplit_once('.') == Some((stem, side)))
    }

    fn reset_part(&mut self) {
        let before = self.snapshot();
        let indices = [
            Some(self.active),
            if self.mirror {
                self.mirror_part()
            } else {
                None
            },
        ];
        let originals: Option<Vec<_>> = indices
            .into_iter()
            .flatten()
            .map(|id| {
                let part = &self.parts[id];
                part.original
                    .as_ref()
                    .filter(|points| surface_snap::valid_geometry(points, &part.bone.triangles))
                    .map(|points| (id, points.clone()))
            })
            .collect();
        let Some(originals) = originals else {
            self.status = "Исходная форма несовместима с топологией профиля.".into();
            return;
        };
        for (index, points) in originals {
            self.parts[index].points = points;
        }
        self.commit(before);
        self.status = "Исходная форма восстановлена.".into();
    }

    fn pivot(&self, points: &[Vec3]) -> Option<Vec3> {
        let count = self.selected.iter().filter(|&&s| s).count();
        (count != 0).then(|| {
            points
                .iter()
                .zip(&self.selected)
                .filter_map(|(&p, &s)| s.then_some(p))
                .sum::<Vec3>()
                / count as f32
        })
    }
    fn capture_patch(&self, pivot: Vec3) -> Option<Patch> {
        let seed = self
            .chosen_region
            .or_else(|| self.surface.nearest(pivot, self.snap.distance, None))?;
        Some(self.surface.patch(seed, self.snap.radius))
    }

    fn project(&self, points: &mut [Vec3], patch: &Patch) -> Result<(), &'static str> {
        let pivot = self.pivot(points).ok_or("Выделите геометрию.")?;
        if self.snap.strength == 0.0 {
            return Ok(());
        }
        let direction = match self.snap.projection {
            Projection::Nearest => None,
            Projection::View => Some((self.camera.target - self.camera.position()).normalize()),
            Projection::Axis => Some(self.snap.axis.vector()),
        };
        let cast = |p: Vec3| {
            self.surface
                .project(p, direction, self.snap.distance, patch)
        };
        let no_hit = "В выбранном участке нет точки в пределах расстояния.";
        let mut rotation = Quat::IDENTITY;
        let mut translate = Vec3::ZERO;
        if self.snap.align || self.snap.preserve {
            let hit = cast(pivot).ok_or(no_hit)?;
            if self.snap.align {
                let triangles = &self.parts[self.active].bone.triangles;
                // A closed support has a zero summed normal. Use the face closest to
                // the projection target, limited to faces touching the selection.
                let average = triangles
                    .iter()
                    .filter(|ids| ids.iter().any(|&i| self.selected[i]))
                    .filter_map(|ids| {
                        let [a, b, c] = ids.map(|i| points[i]);
                        let normal = (b - a).cross(c - a).try_normalize()?;
                        let distance = crate::data::closest_on_face(hit.point, a, b, c, normal)
                            .distance_squared(hit.point);
                        Some((distance, normal))
                    })
                    .min_by(|(a, _), (b, _)| a.total_cmp(b))
                    .map_or(Vec3::ZERO, |(_, normal)| normal);
                if average != Vec3::ZERO {
                    let normal = if average.dot(hit.normal) < 0. {
                        -hit.normal
                    } else {
                        hit.normal
                    };
                    rotation = Quat::IDENTITY
                        .slerp(Quat::from_rotation_arc(average, normal), self.snap.strength);
                }
            }
            if self.snap.preserve {
                translate =
                    (hit.point + hit.normal * self.snap.offset - pivot) * self.snap.strength;
            }
        }
        for (p, &selected) in points.iter_mut().zip(&self.selected) {
            if !selected {
                continue;
            }
            if self.snap.preserve {
                *p = pivot + rotation * (*p - pivot) + translate;
            } else {
                let rotated = pivot + rotation * (*p - pivot);
                let hit = cast(rotated).ok_or(no_hit)?;
                *p = rotated.lerp(
                    hit.point + hit.normal * self.snap.offset,
                    self.snap.strength,
                );
            }
        }
        Ok(())
    }

    fn apply(&mut self, before: &Snapshot, candidate: Vec<Vec3>) -> Result<(), &'static str> {
        let part = &self.parts[self.active];
        if !surface_snap::valid_geometry(&candidate, &part.bone.triangles)
            || candidate
                .iter()
                .any(|&p| part.to_profile.transform_point3(p).abs().max_element() > 2.)
        {
            return Err("Изменение отклонено: грани пересекаются, вырождаются или выходят за пределы профиля.");
        }
        let mirror = if self.mirror {
            let index = self.mirror_part().ok_or("Зеркальная опора отсутствует.")?;
            let other = &self.parts[index];
            if other.profile.triangles != part.profile.triangles
                || other.profile.quads != part.profile.quads
                || other.points.len() != candidate.len()
            {
                return Err("Топология зеркальной опоры отличается.");
            }
            let matrix = other.to_world * part.to_profile;
            let points: Vec<_> = before[index]
                .iter()
                .zip(candidate.iter().zip(&before[self.active]))
                .map(|(&p, (&now, &old))| p + matrix.transform_vector3(now - old))
                .collect();
            if !surface_snap::valid_geometry(&points, &other.bone.triangles)
                || points
                    .iter()
                    .any(|&p| other.to_profile.transform_point3(p).abs().max_element() > 2.)
            {
                return Err("Изменение отклонено: зеркальная опора стала недопустимой.");
            }
            Some((index, points))
        } else {
            None
        };
        self.parts[self.active].points = candidate;
        if let Some((i, points)) = mirror {
            self.parts[i].points = points;
        }
        Ok(())
    }

    fn project_selection(&mut self) {
        let before = self.snapshot();
        let mut target = before[self.active].clone();
        let result = (|| {
            let pivot = self.pivot(&target).ok_or("Выделите геометрию.")?;
            let patch = self
                .capture_patch(pivot)
                .ok_or("Выберите участок на поверхности или увеличьте расстояние.")?;
            self.project(&mut target, &patch)?;
            self.apply(&before, target)
        })();
        match result {
            Ok(()) => {
                self.commit(before);
                self.status = "Выделение спроецировано.".into();
            }
            Err(e) => self.status = e.into(),
        }
    }

    fn start(&mut self, start: Pos2, transform: Transform, axis: Option<Axis>, button_drag: bool) {
        if let Some(pivot) = self.pivot(&self.parts[self.active].points) {
            self.gesture = Some(Gesture {
                before: self.snapshot(),
                pivot,
                start,
                transform,
                axis,
                patch: self.capture_patch(pivot),
                button_drag,
                last_query: None,
            });
            self.status = "X/Y/Z — ось · Enter — применить · Esc — отменить".into();
        } else {
            self.status = "Выделите вершины, рёбра или полигоны.".into();
        }
    }

    fn update_gesture(&mut self, rect: Rect, pointer: Pos2) {
        let Some(mut gesture) = self.gesture.take() else {
            return;
        };
        let query = (pointer, gesture.axis, self.snap.enabled);
        if gesture.last_query == Some(query) {
            self.gesture = Some(gesture);
            return;
        }
        gesture.last_query = Some(query);
        let mut candidate = gesture.before[self.active].clone();
        let axis = gesture.axis.map(|axis| self.direction(axis));
        let origin = self.camera.position();
        let view = (origin - self.camera.target).normalize();
        let ray = |p: Pos2| self.ray(rect, p);
        let plane = |p: Pos2| plane_intersection(origin, ray(p), gesture.pivot, view);
        let delta = plane(gesture.start)
            .zip(plane(pointer))
            .map_or(Vec3::ZERO, |(a, b)| b - a);
        let moved = if let Some(a) = axis {
            let basis = screen(&self.camera, rect, gesture.pivot + a * 0.18).zip(screen(
                &self.camera,
                rect,
                gesture.pivot,
            ));
            basis.map_or(Vec3::ZERO, |(p, q)| {
                let direction = p - q;
                if direction.length_sq() < 4. {
                    let units = plane(gesture.start)
                        .zip(plane(gesture.start + egui::vec2(0., 1.)))
                        .map_or(0., |(a, b)| a.distance(b));
                    a * ((gesture.start.y - pointer.y) * units)
                } else {
                    a * ((pointer - gesture.start).dot(direction) / direction.length_sq() * 0.18)
                }
            })
        } else {
            delta
        };
        let distance = (pointer.x - gesture.start.x) - 0.45 * (pointer.y - gesture.start.y);
        let rotation = Quat::from_axis_angle(axis.unwrap_or(view), distance * 0.013);
        let scale = (distance * 0.009).exp().clamp(0.05, 20.);
        for (p, &selected) in candidate.iter_mut().zip(&self.selected) {
            if !selected {
                continue;
            }
            let v = *p - gesture.pivot;
            *p = match gesture.transform {
                Transform::Move => *p + moved,
                Transform::Rotate => gesture.pivot + rotation * v,
                Transform::Scale => {
                    gesture.pivot + axis.map_or(v * scale, |a| v + a * (a.dot(v) * (scale - 1.)))
                }
            };
        }
        let result = (|| {
            if self.snap.enabled {
                self.project(
                    &mut candidate,
                    gesture
                        .patch
                        .as_ref()
                        .ok_or("Нет исходного участка для привязки.")?,
                )?;
            }
            self.apply(&gesture.before, candidate)
        })();
        if let Err(error) = result {
            self.status = error.into();
        }
        self.gesture = Some(gesture);
    }

    fn ray(&self, rect: Rect, p: Pos2) -> Vec3 {
        self.camera.ray(
            Vec2::new(
                (p.x - rect.left()) / rect.width(),
                (p.y - rect.top()) / rect.height(),
            ),
            rect.aspect_ratio(),
        )
    }

    fn panel(&mut self, ui: &mut egui::Ui) -> Outcome {
        ui.heading("Bone Edit Mode");
        ui.label("Нейтральная поза");
        if self.gesture.is_some() {
            ui.label("Enter — применить · Esc — отменить · X/Y/Z — ось");
            ui.label(&self.status);
            return Outcome::Stay;
        }
        if ui
            .add_enabled(
                self.gesture.is_none() && !self.dirty(),
                egui::Button::new("Выйти из редактирования"),
            )
            .clicked()
        {
            return Outcome::Exit;
        }
        ui.separator();
        self.display.panel(ui);
        let mut chosen = self.active;
        egui::ComboBox::from_id_salt("bone_part")
            .selected_text(self.parts[self.active].bone.name)
            .show_ui(ui, |ui| {
                for (i, part) in self.parts.iter().enumerate() {
                    ui.selectable_value(&mut chosen, i, part.bone.name);
                }
            });
        if chosen != self.active && self.gesture.is_none() {
            self.select_part(chosen);
        }
        ui.horizontal(|ui| {
            for (mode, label) in [
                (Element::Bone, "Кость"),
                (Element::Vertex, "Вершины"),
                (Element::Edge, "Рёбра"),
                (Element::Face, "Полигоны"),
            ] {
                if ui
                    .selectable_value(&mut self.element, mode, label)
                    .changed()
                    && mode == Element::Bone
                {
                    self.selected.fill(true);
                }
            }
        });
        ui.horizontal(|ui| {
            for (tool, label) in [
                (Transform::Move, "G"),
                (Transform::Rotate, "R"),
                (Transform::Scale, "S"),
            ] {
                ui.selectable_value(&mut self.tool, tool, label);
            }
            ui.checkbox(&mut self.mirror, "Зеркало");
            ui.checkbox(&mut self.local_axes, "Локальные оси");
        });
        ui.horizontal(|ui| {
            if ui.button("Выделить всё").clicked() && self.gesture.is_none() {
                self.selected.fill(true);
            }
            if ui.button("Снять").clicked() && self.gesture.is_none() {
                self.selected.fill(false);
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            let (rect, icon) = ui.allocate_exact_size(egui::vec2(16.0, 17.0), egui::Sense::click());
            let center = rect.center();
            let color = if self.snap.enabled {
                skeleton_display::ACTIVE
            } else {
                ui.visuals().text_color()
            };
            // Draw the magnet in egui so the control is independent of emoji font coverage.
            ui.painter().add(egui::Shape::line(
                [
                    (-5., -4.),
                    (-5., 1.),
                    (-3., 4.),
                    (3., 4.),
                    (5., 1.),
                    (5., -4.),
                ]
                .map(|(x, y)| center + egui::vec2(x, y))
                .to_vec(),
                Stroke::new(2.2_f32, color),
            ));
            let button = ui.selectable_label(self.snap.enabled, "Surface Snap");
            if icon.union(button).on_hover_text("Shift+Tab").clicked() {
                self.snap.enabled = !self.snap.enabled;
            }
        });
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
        if ui
            .add_enabled(
                self.gesture.is_none(),
                egui::Button::new("Проецировать выделение"),
            )
            .clicked()
        {
            self.project_selection();
        }
        ui.separator();
        if ui.button("Сбросить форму кости").clicked() {
            self.reset_part();
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    self.gesture.is_none() && !self.undo.is_empty(),
                    egui::Button::new("Отменить"),
                )
                .clicked()
            {
                self.history(false);
            }
            if ui
                .add_enabled(
                    self.gesture.is_none() && !self.redo.is_empty(),
                    egui::Button::new("Повторить"),
                )
                .clicked()
            {
                self.history(true);
            }
        });
        if ui
            .add_enabled(
                self.gesture.is_none() && self.dirty(),
                egui::Button::new("Сохранить профиль"),
            )
            .clicked()
        {
            match self.save() {
                Ok(profiles) => return Outcome::Saved(profiles),
                Err(error) => self.status = format!("Ошибка записи · {error}"),
            }
        }
        if self.gesture.is_none() && self.dirty() && ui.button("Отбросить черновик").clicked()
        {
            self.restore(self.saved.clone());
            self.undo.clear();
            self.redo.clear();
        }
        ui.small("ЛКМ — выбор · Shift — добавить · ПКМ — вращение камеры");
        ui.small("1 — спереди · Shift+1 — сзади · 3 — сбоку");
        ui.label(&self.status);
        Outcome::Stay
    }

    pub(super) fn update(&mut self, ctx: &egui::Context) -> Outcome {
        let mut outcome = Outcome::Stay;
        egui::SidePanel::left("bone_edit")
            .default_width(318.)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    outcome = self.panel(ui);
                });
            });
        egui::CentralPanel::default().show(ctx, |ui| {
            let (rect, view) =
                ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
            if rect.width() < 1. || rect.height() < 1. {
                return;
            }
            let mouse_delta = ctx.input(|i| i.pointer.delta());
            if self.gesture.is_none() && view.dragged_by(egui::PointerButton::Secondary) {
                self.camera.orbit(Vec2::new(mouse_delta.x, mouse_delta.y));
            }
            if self.gesture.is_none() && view.dragged_by(egui::PointerButton::Middle) {
                self.camera
                    .pan(Vec2::new(mouse_delta.x, mouse_delta.y), rect.height());
            }
            if self.gesture.is_none() && view.hovered() {
                self.camera.zoom(ui.input(|i| i.raw_scroll_delta.y));
            }
            let pointer = ctx.pointer_latest_pos();
            if !ctx.wants_keyboard_input() {
                if ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::Tab)) {
                    self.snap.enabled = !self.snap.enabled;
                }
                let key = |key| ctx.input(|i| i.key_pressed(key));
                if let Some(gesture) = &mut self.gesture {
                    for (axis, k) in [
                        (Axis::X, egui::Key::X),
                        (Axis::Y, egui::Key::Y),
                        (Axis::Z, egui::Key::Z),
                    ] {
                        if key(k) {
                            gesture.axis = if gesture.axis == Some(axis) {
                                None
                            } else {
                                Some(axis)
                            };
                        }
                    }
                } else {
                    let modified = ctx.input(|i| i.modifiers.command || i.modifiers.alt);
                    if modified && key(egui::Key::Z) {
                        self.history(ctx.input(|i| i.modifiers.shift));
                    }
                    if modified && key(egui::Key::Y) {
                        self.history(true);
                    }
                    if !modified && key(egui::Key::A) {
                        self.selected.fill(true);
                    }
                    if !modified {
                        let rear = ctx.input(|i| i.modifiers.shift);
                        if key(egui::Key::Num1) {
                            self.camera
                                .orient(if rear { std::f32::consts::PI } else { 0.0 }, 0.0);
                        }
                        if key(egui::Key::Num3) {
                            self.camera.orient(std::f32::consts::FRAC_PI_2, 0.0);
                        }
                    }
                    if !modified {
                        for (transform, k) in [
                            (Transform::Move, egui::Key::G),
                            (Transform::Rotate, egui::Key::R),
                            (Transform::Scale, egui::Key::S),
                        ] {
                            if key(k) {
                                self.start(
                                    pointer.unwrap_or(rect.center()),
                                    transform,
                                    None,
                                    false,
                                );
                                self.tool = transform;
                            }
                        }
                    }
                }
            }
            if self.gesture.is_none()
                && ctx.input(|i| i.pointer.primary_pressed())
                && view.hovered()
                && !self.picking_region
            {
                if let Some(p) = pointer {
                    if let Some(axis) = self.gizmo_axis(rect, p) {
                        self.start(p, self.tool, Some(axis), true);
                    }
                }
            }
            if self.gesture.is_some() {
                let cancel = ctx.input(|i| i.key_pressed(egui::Key::Escape) || !i.focused);
                if cancel {
                    let previous = self.gesture.take().unwrap().before;
                    self.restore(previous);
                    self.status = "Операция отменена.".into();
                } else {
                    if let Some(p) = pointer {
                        self.update_gesture(rect, p);
                    }
                    let accept = ctx.input(|i| {
                        i.key_pressed(egui::Key::Enter)
                            || (self.gesture.as_ref().unwrap().button_drag
                                && i.pointer.primary_released())
                            || (!self.gesture.as_ref().unwrap().button_drag
                                && view.hovered()
                                && i.pointer.primary_pressed())
                    });
                    if accept {
                        let previous = self.gesture.take().unwrap().before;
                        self.commit(previous);
                    }
                }
            } else if view.clicked_by(egui::PointerButton::Primary) {
                if let Some(p) = pointer {
                    if self.picking_region {
                        let r = self.ray(rect, p);
                        self.chosen_region = self.surface.ray(self.camera.position(), r, 50., None);
                        self.picking_region = false;
                        self.status = if self.chosen_region.is_some() {
                            "Участок зафиксирован."
                        } else {
                            "Луч не попал в поверхность."
                        }
                        .into();
                    } else {
                        self.pick(rect, p, ctx.input(|i| i.modifiers.shift));
                    }
                }
            }
            self.draw(ui, rect);
        });
        outcome
    }

    fn gizmo_axis(&self, rect: Rect, pointer: Pos2) -> Option<Axis> {
        let pivot = self.pivot(&self.parts[self.active].points)?;
        Axis::ALL.into_iter().find(|a| {
            screen(&self.camera, rect, pivot + self.direction(*a) * 0.18)
                .is_some_and(|p| p.distance(pointer) <= 9.)
        })
    }

    fn pick(&mut self, rect: Rect, pointer: Pos2, add: bool) {
        if !self.display.polygonal {
            return;
        }
        let eye = self.camera.position();
        let ray = self.ray(rect, pointer);
        let depth = (!self.display.in_front && self.display.opacity > 0.0).then_some(&self.surface);
        if self.element == Element::Bone {
            let hit = self
                .parts
                .iter()
                .enumerate()
                .filter(|(i, _)| !self.display.isolate || *i == self.active)
                .filter_map(|(i, part)| {
                    part.bone
                        .triangles
                        .iter()
                        .filter_map(|triangle| {
                            let [a, b, c] = triangle.map(|index| part.points[index]);
                            let (t, _) = crate::physics::ray_triangle(eye, ray, a, b, c)?;
                            skeleton_display::visible(eye, eye + ray * t, depth).then_some(t)
                        })
                        .min_by(f32::total_cmp)
                        .map(|t| (i, t))
                })
                .min_by(|(_, a), (_, b)| a.total_cmp(b));
            if let Some((index, _)) = hit {
                self.select_part(index);
            } else if !add {
                self.selected.fill(false);
            }
            return;
        }
        let part = &self.parts[self.active];
        let coords: Vec<_> = part
            .points
            .iter()
            .map(|&p| {
                screen(&self.camera, rect, p).filter(|_| skeleton_display::visible(eye, p, depth))
            })
            .collect();
        let closest = match self.element {
            Element::Bone => unreachable!("handled above"),
            Element::Vertex => coords
                .iter()
                .enumerate()
                .filter_map(|(i, p)| p.map(|p| (p.distance(pointer), vec![i])))
                .filter(|(d, _)| *d < 12.)
                .min_by(|a, b| a.0.total_cmp(&b.0)),
            Element::Edge => part
                .bone
                .edges
                .iter()
                .filter_map(|&[a, b]| {
                    let (p, q) = coords[a].zip(coords[b])?;
                    let edge = q - p;
                    let t = ((pointer - p).dot(edge) / edge.length_sq().max(1e-5)).clamp(0., 1.);
                    Some((pointer.distance(p + edge * t), vec![a, b]))
                })
                .filter(|(d, _)| *d < 11.)
                .min_by(|a, b| a.0.total_cmp(&b.0)),
            Element::Face => part
                .bone
                .quads
                .iter()
                .map(|q| &q[..])
                .chain(part.profile.triangles.iter().map(|q| &q[..]))
                .filter_map(|ids| {
                    let dist = ids[1..]
                        .windows(2)
                        .filter_map(|pair| {
                            crate::physics::ray_triangle(
                                self.camera.position(),
                                ray,
                                part.points[ids[0]],
                                part.points[pair[0]],
                                part.points[pair[1]],
                            )
                            .filter(|(d, _)| skeleton_display::visible(eye, eye + ray * *d, depth))
                            .map(|(d, _)| d)
                        })
                        .min_by(f32::total_cmp)?;
                    Some((dist, ids.to_vec()))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0)),
        };
        if !add {
            self.selected.fill(false);
        }
        if let Some((_, ids)) = closest {
            let selected = !add || !ids.iter().all(|&i| self.selected[i]);
            for i in ids {
                self.selected[i] = selected;
            }
        }
    }

    fn draw(&self, ui: &egui::Ui, rect: Rect) {
        render::draw(
            ui.painter(),
            rect,
            self.camera.view_projection(rect.aspect_ratio()),
            self.camera.position(),
            render::Display {
                body: true,
                opacity: self.display.opacity,
                grid: false,
                mask: false,
                relief: false,
                normal_map: false,
                animated_folds: false,
                folds_only: false,
                dsn: false,
                strain: false,
                polygon_strain: false,
                lighting: render::SkinLighting {
                    scattering: false,
                    ..Default::default()
                },
            },
        );
        let painter = ui.painter().with_clip_rect(rect);
        let display = self.display;
        let depth = (!display.in_front && display.opacity > 0.0).then_some(&self.surface);
        let overlay = Overlay::new(ui, rect, &self.camera, depth);
        if display.ordinary && !display.isolate {
            for &(axes, parent, ref name, id) in &self.rest_joints {
                let origin = axes[0];
                let active = self.parts[self.active].bone.anchor == id;
                let color = if active {
                    skeleton_display::ACTIVE
                } else {
                    skeleton_display::JOINT
                };
                overlay.line(parent, origin, 1.4, color);
                if display.pivots {
                    overlay.point(origin, if active { 4.0 } else { 2.5 }, color);
                }
                if display.axes {
                    overlay.axes(axes, if active { 0.13 } else { 0.07 });
                }
                if display.names {
                    overlay.label(origin, name, color);
                }
            }
        }
        if display.polygonal {
            for (index, part) in self.parts.iter().enumerate() {
                let active = index == self.active;
                if display.isolate && !active {
                    continue;
                }
                let color = if active {
                    skeleton_display::ACTIVE
                } else {
                    Color32::GOLD
                };
                if display.edges {
                    for &[a, b] in &part.bone.edges {
                        let selected = active && self.selected[a] && self.selected[b];
                        overlay.line(
                            part.points[a],
                            part.points[b],
                            if selected { 2.6 } else { 1.5 },
                            if selected { Color32::YELLOW } else { color },
                        );
                    }
                }
                if display.vertices {
                    for (i, &point) in part.points.iter().enumerate() {
                        let selected = active && self.selected[i];
                        overlay.point(
                            point,
                            if selected { 4.0 } else { 2.7 },
                            if selected { Color32::YELLOW } else { color },
                        );
                    }
                }
                if display.names {
                    let center = part.points.iter().sum::<Vec3>() / part.points.len() as f32;
                    overlay.label(center, part.bone.name, color);
                }
            }
        }
        if let Some(hit) = self.chosen_region {
            if let Some(p) = screen(&self.camera, rect, hit.point) {
                painter.circle_stroke(p, 6., Stroke::new(2_f32, Color32::LIGHT_BLUE));
            }
        }
        if let Some(p) = self.pivot(&self.parts[self.active].points) {
            if let Some(start) = screen(&self.camera, rect, p) {
                for (axis, color) in Axis::ALL.into_iter().zip([
                    Color32::LIGHT_RED,
                    Color32::LIGHT_GREEN,
                    Color32::LIGHT_BLUE,
                ]) {
                    if let Some(end) = screen(&self.camera, rect, p + self.direction(axis) * 0.18) {
                        painter.line_segment([start, end], Stroke::new(2_f32, color));
                        painter.circle_filled(end, 4., color);
                        painter.text(
                            end + egui::vec2(7., -7.),
                            egui::Align2::CENTER_CENTER,
                            axis.label(),
                            egui::FontId::monospace(12.),
                            color,
                        );
                    }
                }
            }
        }
    }
}

fn screen(camera: &Camera, rect: Rect, point: Vec3) -> Option<Pos2> {
    skeleton_display::screen(camera.view_projection(rect.aspect_ratio()), rect, point)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL and a fresh KAF_SNAP_TEST_OUTPUT folder"]
    fn bone_editor_roundtrip_preserves_the_body_and_mirrors_an_atomic_snap() {
        let path = PathBuf::from(std::env::var_os("KTF_CONTACT_MODEL").unwrap());
        let output = PathBuf::from(std::env::var_os("KAF_SNAP_TEST_OUTPUT").unwrap());
        std::fs::create_dir(&output).unwrap();
        let (rig, body) = ImportedRig::load(&path).unwrap();
        let original_body = body.rest.clone();
        let original_uv = rig.appearance.face_uv.clone();
        let originals = |rig: &ImportedRig| {
            let frame = rig.bone_bind_frames();
            rig.joint_ids
                .iter()
                .map(|&id| frame(id).to_cols_array())
                .collect::<Vec<_>>()
        };
        let original_bind = originals(&rig);
        let mut editor = Editor::new(&rig, &body).unwrap();
        editor.path = output.join("fixture.ktf-bones.json");
        assert_eq!(editor.parts[0].bone.name, "clavicle.L");
        assert_eq!(editor.parts[0].profile.quads.len(), 6);
        let before = editor.snapshot();
        assert!(editor
            .parts
            .iter()
            .all(|p| surface_snap::valid_geometry(&p.points, &p.bone.triangles)));
        editor.selected.fill(true);
        editor.snap.preserve = true;
        editor.snap.offset = -0.01;
        editor.mirror = true;
        let clock = Instant::now();
        editor.project_selection();
        println!(
            "{} · {:.3} ms",
            editor.status,
            clock.elapsed().as_secs_f64() * 1000.
        );
        let after = editor.snapshot();
        assert_eq!(editor.rest_joints.len(), rig.joint_ids.len());
        let target =
            editor.parts[0].points.iter().sum::<Vec3>() / editor.parts[0].points.len() as f32;
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(1000.0, 770.0));
        let mut camera = Camera::for_body();
        camera.target = target;
        let mut occluded = 0;
        for _ in 0..4 {
            assert!(screen(&camera, rect, target).is_some_and(|p| p.distance(rect.center()) < 0.1));
            if !skeleton_display::visible(camera.position(), target, Some(&editor.surface)) {
                occluded += 1;
            }
            camera.orbit(Vec2::new(175.0, 0.0));
        }
        assert!(occluded > 0, "test must exercise body depth");
        println!(
            "Rest Pose: {} суставов, {} опоры, перекрытие в {occluded}/4 ракурсах",
            editor.rest_joints.len(),
            editor.parts.len()
        );
        assert_ne!(after[0], before[0]);
        assert_ne!(after[1], before[1]);
        assert_eq!(after[2..], before[2..]);
        for &[a, b] in &editor.parts[0].bone.edges {
            assert!(
                (after[0][a].distance(after[0][b]) - before[0][a].distance(before[0][b])).abs()
                    < 1e-5
            );
        }
        editor.history(false);
        assert_eq!(editor.snapshot(), before);
        editor.history(true);
        assert_eq!(editor.snapshot(), after);
        let saved = editor.save().unwrap();
        let reloaded = geometric_bones::read_for_model(&output.join("fixture.glb")).unwrap();
        assert_eq!(saved.len(), reloaded.len());
        for key in ["clavicle.L", "clavicle.R"] {
            assert_eq!(saved[key].quads, reloaded[key].quads);
            assert_eq!(saved[key].vertices, reloaded[key].vertices);
        }
        let report_model = output.join("fixture.glb");
        std::fs::copy(&path, &report_model).unwrap();
        let (mut reopened, reopened_body) = ImportedRig::load(&report_model).unwrap();
        assert_eq!(reopened_body.rest, original_body);
        assert_eq!(reopened.appearance.face_uv, original_uv);
        assert_eq!(originals(&reopened), original_bind);
        let reopened_editor = Editor::new(&reopened, &reopened_body).unwrap();
        for (loaded, expected) in reopened_editor.parts.iter().zip(&after) {
            assert!(loaded
                .points
                .iter()
                .zip(expected)
                .all(|(a, b)| a.distance(*b) < 1e-5));
        }
        for &id in &rig.joint_ids {
            assert_eq!(rig.joint_weights(id), reopened.joint_weights(id));
        }
        let mut original_rig = rig;
        let offsets = vec![Vec3::ZERO; original_rig.node_count()];
        assert_eq!(
            original_rig.evaluate(None, 0.0, &offsets),
            reopened.evaluate(None, 0.0, &offsets)
        );
        if !original_rig.clips.is_empty() {
            assert_eq!(
                original_rig.evaluate(Some(0), 0.2, &offsets),
                reopened.evaluate(Some(0), 0.2, &offsets)
            );
        }
        println!("Клипов в тестовой модели: {}", original_rig.clips.len());
        let bindings = reopened.girdle_metrics();
        if std::env::var("KAF_GIRDLE_BINDINGS").as_deref() == Ok("1") {
            let counts: Vec<_> = bindings["chains"]
                .as_array()
                .unwrap()
                .iter()
                .map(|chain| chain["attachment_count"].as_u64().unwrap())
                .collect();
            assert_eq!(counts.len(), 2);
            assert!(counts.iter().all(|&count| count > 0));
            println!("Пересобранные прикрепления: {counts:?}");
        }
        editor.reset_part();
        for (a, b) in editor
            .snapshot()
            .iter()
            .zip(&before)
            .flat_map(|(a, b)| a.iter().zip(b))
        {
            assert!(a.distance(*b) < 1e-5);
        }
        editor
            .save()
            .expect("replace the existing sidecar atomically");
        assert_eq!(body.rest, original_body);
    }
}
