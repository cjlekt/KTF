use std::{path::PathBuf, time::Instant};

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};
use glam::{Mat4, Quat, Vec2, Vec3};

use super::skeleton_display::{self, Overlay, Settings};

mod gizmo;
mod interaction;

use gizmo::Handle;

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

#[derive(Clone)]
struct Part {
    id: String,
    bone: MeshBone,
    profile: Profile,
    to_world: Mat4,
    to_profile: Mat4,
    points: Vec<Vec3>,
    original: Option<Vec<Vec3>>,
}

#[derive(Clone)]
struct Snapshot {
    points: Vec<Vec<Vec3>>,
    copies: Vec<Part>,
}
impl std::ops::Deref for Snapshot {
    type Target = [Vec<Vec3>];
    fn deref(&self) -> &Self::Target {
        &self.points
    }
}
#[cfg(test)]
impl PartialEq for Snapshot {
    fn eq(&self, other: &Self) -> bool {
        self.points == other.points
            && self
                .copies
                .iter()
                .map(|part| &part.id)
                .eq(other.copies.iter().map(|part| &part.id))
    }
}
#[cfg(test)]
impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.points.fmt(f)
    }
}

struct Gesture {
    before: Snapshot,
    pivot: Vec3,
    start: Pos2,
    transform: Transform,
    axis: Option<Axis>,
    plane: Option<Axis>,
    number: String,
    duplicate_move: bool,
    patches: Vec<Option<Patch>>,
    button_drag: bool,
    last_query: Option<(Pos2, Option<Axis>, Option<Axis>, bool, bool, Option<f32>)>,
}

pub(super) struct Editor {
    surface: Index,
    pub(super) display: Settings,
    rest_joints: Vec<([Vec3; 4], Vec3, String, usize)>,
    local_axes: bool,
    bone_pivot: bool,
    show_gizmo: bool,
    parts: Vec<Part>,
    rest: BodyMesh,
    path: PathBuf,
    profiles: Profiles,
    saved: Snapshot,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    gesture: Option<Gesture>,
    active: usize,
    built_in_count: usize,
    objects: Vec<bool>,
    edit_element: Element,
    box_select: bool,
    drag_box: Option<Pos2>,
    selected: Vec<bool>,
    marked: Vec<usize>,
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
        let mut parts: Vec<_> = rig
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
                    id: bone.name.to_owned(),
                    bone,
                    profile,
                    to_world,
                    to_profile: to_world.inverse(),
                    points,
                    original,
                }
            })
            .collect();
        let built_in_count = parts.len();
        if built_in_count == 0 {
            return Err("В модели нет распознанных костных опор.".into());
        }
        for (id, profile) in &rig.bone_profiles {
            if parts.len() >= built_in_count + 64 {
                break;
            }
            let Some((source, _)) = copy_id(id) else {
                continue;
            };
            let Some(part) = parts[..built_in_count]
                .iter()
                .find(|part| part.id == source)
            else {
                continue;
            };
            // Copies have the same topology and anchor as their source; only their shape is stored.
            if profile.quads != part.profile.quads
                || profile.triangles != part.profile.triangles
                || profile.vertices.len() != part.points.len()
            {
                continue;
            }
            let mut part = part.clone();
            part.id.clone_from(id);
            part.points = profile
                .vertices
                .iter()
                .map(|&point| part.to_world.transform_point3(Vec3::from(point)))
                .collect();
            part.profile = profile.clone();
            part.original = Some(part.points.clone());
            parts.push(part);
        }
        let selected = vec![false; parts[0].points.len()];
        let saved = Snapshot {
            points: parts.iter().map(|p| p.points.clone()).collect(),
            copies: parts[built_in_count..].to_vec(),
        };
        let mut objects = vec![false; parts.len()];
        objects[0] = true;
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
            bone_pivot: false,
            show_gizmo: false,
            parts,
            rest,
            path,
            profiles: rig.bone_profiles.clone(),
            saved,
            undo: Vec::new(),
            redo: Vec::new(),
            gesture: None,
            active: 0,
            built_in_count,
            objects,
            edit_element: Element::Vertex,
            box_select: false,
            drag_box: None,
            selected,
            marked: Vec::new(),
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
        Snapshot {
            points: self.parts.iter().map(|p| p.points.clone()).collect(),
            copies: self.parts[self.built_in_count..].to_vec(),
        }
    }

    fn restore(&mut self, state: Snapshot) {
        let topology_changed = !self.parts[self.built_in_count..]
            .iter()
            .map(|p| &p.id)
            .eq(state.copies.iter().map(|p| &p.id));
        if topology_changed {
            self.parts.truncate(self.built_in_count);
            self.parts.extend(state.copies);
            self.objects.resize(self.parts.len(), false);
            self.select_part(self.active.min(self.parts.len() - 1));
        }
        for (part, points) in self.parts.iter_mut().zip(state.points) {
            part.points = points;
        }
    }

    fn matches_snapshot(&self, state: &Snapshot) -> bool {
        self.parts.len() == state.len()
            && self.parts[self.built_in_count..]
                .iter()
                .map(|p| &p.id)
                .eq(state.copies.iter().map(|p| &p.id))
            && self
                .parts
                .iter()
                .zip(state.iter())
                .all(|(p, old)| p.points == *old)
    }

    fn commit(&mut self, before: Snapshot) {
        if self.matches_snapshot(&before) {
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
    pub(super) fn has_draft(&self) -> bool {
        self.gesture.is_some() || self.dirty()
    }

    fn dirty(&self) -> bool {
        !self.matches_snapshot(&self.saved)
    }

    fn save(&mut self) -> Result<Profiles, String> {
        let mut profiles = self.profiles.clone();
        profiles.retain(|id, _| {
            let Some((source, _)) = copy_id(id) else {
                return true;
            };
            !self.parts[..self.built_in_count]
                .iter()
                .any(|part| part.id == source)
                || self.parts.iter().any(|part| &part.id == id)
        });
        for (i, part) in self.parts.iter().enumerate() {
            if i < self.built_in_count && part.points == self.saved[i] {
                continue;
            }
            let mut profile = part.profile.clone();
            profile.vertices = part
                .points
                .iter()
                .map(|&p| part.to_profile.transform_point3(p).to_array())
                .collect();
            profiles.insert(part.id.clone(), profile);
        }
        geometric_bones::save_sidecar(&self.path, &profiles)?;
        self.profiles = profiles.clone();
        self.saved = self.snapshot();
        self.status = format!("Сохранено · {}", self.path.display());
        Ok(profiles)
    }

    fn activate(&mut self, index: usize) {
        if index != self.active {
            self.chosen_region = None;
            self.selected = vec![false; self.parts[index].points.len()];
            self.marked.clear();
        }
        self.active = index;
    }

    fn select_part(&mut self, index: usize) {
        self.activate(index);
        self.objects.fill(false);
        self.objects[index] = true;
        self.selected.fill(false);
        self.marked.clear();
    }

    fn set_element(&mut self, element: Element) {
        self.element = element;
        self.selected.fill(false);
        self.marked.clear();
        if element != Element::Bone {
            self.edit_element = element;
        }
    }

    fn duplicate_objects(&mut self) -> bool {
        if self.element != Element::Bone {
            self.status = "Переключитесь в режим объектов, чтобы создать копию опоры.".into();
            return false;
        }
        let originals: Vec<_> = self
            .parts
            .iter()
            .zip(&self.objects)
            .filter(|(_, chosen)| **chosen)
            .map(|(part, _)| part.clone())
            .collect();
        if originals.is_empty() || self.parts.len() + originals.len() > self.built_in_count + 64 {
            self.status = "Выберите опоры. Профиль поддерживает до 64 копий.".into();
            return false;
        }
        let before = self.snapshot();
        let first = self.parts.len();
        for mut part in originals {
            let source = part.bone.name;
            let number = (1..)
                .find(|number| {
                    !self
                        .parts
                        .iter()
                        .any(|p| copy_id(&p.id) == Some((source, *number)))
                })
                .unwrap();
            part.id = format!("{source}.copy.{number}");
            part.original = Some(part.points.clone());
            self.parts.push(part);
        }
        self.objects.fill(false);
        self.objects.resize(self.parts.len(), true);
        self.activate(first);
        self.commit(before);
        self.status = "Созданы копии выбранных опор.".into();
        true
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
        self.mirror_of(self.active)
    }

    fn mirror_of(&self, index: usize) -> Option<usize> {
        if index >= self.built_in_count {
            return None;
        }
        let name = self.parts[index].bone.name;
        let (stem, side) = name.rsplit_once('.')?;
        let side = match side {
            "L" => "R",
            "R" => "L",
            _ => return None,
        };
        self.parts[..self.built_in_count]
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
    fn capture_patch_for(&self, index: usize, pivot: Vec3) -> Option<Patch> {
        let seed = (index == self.active)
            .then_some(self.chosen_region)
            .flatten()
            .or_else(|| self.surface.nearest(pivot, self.snap.distance, None))?;
        Some(self.surface.patch(seed, self.snap.radius))
    }

    fn project(
        &self,
        index: usize,
        points: &mut [Vec3],
        patch: &Patch,
    ) -> Result<(), &'static str> {
        let pivot = self
            .part_pivot(index, points)
            .ok_or("Выделите геометрию.")?;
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
                let triangles = &self.parts[index].bone.triangles;
                // A closed support has a zero summed normal. Use the face closest to
                // the projection target, limited to faces touching the selection.
                let average = triangles
                    .iter()
                    .filter(|ids| ids.iter().any(|&i| self.is_selected(index, i)))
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
        for (i, p) in points.iter_mut().enumerate() {
            if !self.is_selected(index, i) {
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

    fn is_selected(&self, part: usize, point: usize) -> bool {
        if self.element == Element::Bone {
            self.objects[part]
        } else {
            part == self.active && self.selected[point]
        }
    }

    fn part_pivot(&self, part: usize, points: &[Vec3]) -> Option<Vec3> {
        if self.element == Element::Bone {
            self.objects[part].then(|| points.iter().sum::<Vec3>() / points.len() as f32)
        } else if part == self.active {
            self.pivot(points)
        } else {
            None
        }
    }

    fn selection_center(&self) -> Option<Vec3> {
        if self.element != Element::Bone {
            return self.pivot(&self.parts[self.active].points);
        }
        let (sum, count) = self
            .parts
            .iter()
            .zip(&self.objects)
            .filter(|(_, chosen)| **chosen)
            .fold((Vec3::ZERO, 0), |(sum, count), (part, _)| {
                (
                    sum + part.points.iter().sum::<Vec3>(),
                    count + part.points.len(),
                )
            });
        (count > 0).then(|| sum / count as f32)
    }

    fn transform_pivot(&self) -> Option<Vec3> {
        let selection = self.selection_center()?;
        let points = &self.parts[self.active].points;
        Some(if self.bone_pivot {
            points.iter().sum::<Vec3>() / points.len() as f32
        } else {
            selection
        })
    }

    fn apply(
        &mut self,
        before: &Snapshot,
        mut candidates: Vec<Option<Vec<Vec3>>>,
    ) -> Result<(), &'static str> {
        if self.mirror {
            for index in 0..self.built_in_count {
                let Some(other_id) = self.mirror_of(index) else {
                    continue;
                };
                // Both explicitly selected objects already receive the common transform.
                let directly_selected = if self.element == Element::Bone {
                    self.objects[index]
                } else {
                    index == self.active
                };
                if !directly_selected || candidates[other_id].is_some() {
                    continue;
                }
                let Some(candidate) = &candidates[index] else {
                    continue;
                };
                let part = &self.parts[index];
                let other = &self.parts[other_id];
                if other.profile.triangles != part.profile.triangles
                    || other.profile.quads != part.profile.quads
                    || other.points.len() != candidate.len()
                {
                    return Err("Топология зеркальной опоры отличается.");
                }
                let matrix = other.to_world * part.to_profile;
                candidates[other_id] = Some(
                    before[other_id]
                        .iter()
                        .zip(candidate.iter().zip(&before[index]))
                        .map(|(&p, (&now, &old))| p + matrix.transform_vector3(now - old))
                        .collect(),
                );
            }
        }
        for (part, candidate) in self.parts.iter().zip(&candidates) {
            if let Some(points) = candidate {
                if !surface_snap::valid_geometry(points, &part.bone.triangles)
                    || points
                        .iter()
                        .any(|&p| part.to_profile.transform_point3(p).abs().max_element() > 2.0)
                {
                    return Err("Изменение отклонено: пересечение, вырождение или выход за пределы профиля.");
                }
            }
        }
        for (i, (part, candidate)) in self.parts.iter_mut().zip(candidates).enumerate() {
            if let Some(points) = candidate {
                part.points = points;
            } else if part.points != before[i] {
                part.points.clone_from(&before[i]);
            }
        }
        Ok(())
    }

    fn project_selection(&mut self) {
        let before = self.snapshot();
        let result = (|| {
            if self.selection_center().is_none() {
                return Err("Выделите геометрию.");
            }
            let mut targets = vec![None; self.parts.len()];
            for (i, target) in targets.iter_mut().enumerate() {
                let Some(pivot) = self.part_pivot(i, &before[i]) else {
                    continue;
                };
                let patch = self
                    .capture_patch_for(i, pivot)
                    .ok_or("Выберите участок или увеличьте расстояние привязки.")?;
                let mut points = before[i].clone();
                self.project(i, &mut points, &patch)?;
                *target = Some(points);
            }
            self.apply(&before, targets)
        })();
        match result {
            Ok(()) => {
                self.commit(before);
                self.status = "Выделение спроецировано.".into();
            }
            Err(error) => self.status = error.into(),
        }
    }

    fn start(&mut self, start: Pos2, transform: Transform, axis: Option<Axis>, button_drag: bool) {
        if let Some(pivot) = self.transform_pivot() {
            self.gesture = Some(Gesture {
                before: self.snapshot(),
                pivot,
                start,
                transform,
                axis,
                plane: None,
                number: String::new(),
                duplicate_move: false,
                patches: self
                    .parts
                    .iter()
                    .enumerate()
                    .map(|(i, part)| {
                        self.part_pivot(i, &part.points)
                            .and_then(|pivot| self.capture_patch_for(i, pivot))
                    })
                    .collect(),
                button_drag,
                last_query: None,
            });
            self.status = "X/Y/Z — ось · Enter — применить · Esc — отменить".into();
        } else {
            self.status = "Выделите вершины, рёбра или полигоны.".into();
        }
    }

    fn update_gesture(&mut self, rect: Rect, pointer: Pos2, precise: bool) {
        let Some(mut gesture) = self.gesture.take() else {
            return;
        };
        let numeric = gesture
            .number
            .replace(',', ".")
            .parse::<f32>()
            .ok()
            .filter(|n| n.is_finite());
        let query = (
            pointer,
            gesture.axis,
            gesture.plane,
            self.snap.enabled,
            precise,
            numeric,
        );
        if gesture.last_query == Some(query) {
            self.gesture = Some(gesture);
            return;
        }
        gesture.last_query = Some(query);
        let axis = gesture.axis.map(|axis| self.direction(axis));
        let origin = self.camera.position();
        let view = (origin - self.camera.target).normalize();
        let plane = |p: Pos2| {
            let (origin, ray) = self.ray(rect, p);
            plane_intersection(origin, ray, gesture.pivot, view)
        };
        let delta = plane(gesture.start)
            .zip(plane(pointer))
            .map_or(Vec3::ZERO, |(a, b)| b - a);
        let mut moved = if let Some(a) = axis {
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
        let speed = if precise { 0.1 } else { 1.0 };
        let plane_normal = gesture.plane.map(|plane| self.direction(plane));
        if let Some(n) = plane_normal {
            let at = |p| {
                let (origin, ray) = self.ray(rect, p);
                plane_intersection(origin, ray, gesture.pivot, n)
            };
            moved = at(gesture.start)
                .zip(at(pointer))
                .map_or(delta - n * n.dot(delta), |(a, b)| b - a);
        }
        let move_direction = axis.unwrap_or_else(|| {
            moved
                .try_normalize()
                .unwrap_or_else(|| view.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X))
        });
        moved = numeric.map_or_else(|| moved * speed, |n| move_direction * n);
        let distance =
            ((pointer.x - gesture.start.x) - 0.45 * (pointer.y - gesture.start.y)) * speed;
        let rotation_axis = axis.unwrap_or(view);
        let signed_angle = if gesture.button_drag && gesture.transform == Transform::Rotate {
            let at = |p| {
                let (origin, ray) = self.ray(rect, p);
                plane_intersection(origin, ray, gesture.pivot, rotation_axis)
            };
            at(gesture.start)
                .zip(at(pointer))
                .and_then(|(a, b)| {
                    let a = (a - gesture.pivot).try_normalize()?;
                    let b = (b - gesture.pivot).try_normalize()?;
                    Some(rotation_axis.dot(a.cross(b)).atan2(a.dot(b)) * speed)
                })
                .unwrap_or(distance * 0.013)
        } else {
            distance * 0.013
        };
        let rotation =
            Quat::from_axis_angle(rotation_axis, numeric.map_or(signed_angle, f32::to_radians));
        let scale = numeric
            .unwrap_or_else(|| (distance * 0.009).exp())
            .clamp(0.01, 20.0);
        let result = (|| {
            let mut targets = vec![None; self.parts.len()];
            for (i, target) in targets.iter_mut().enumerate() {
                if self.part_pivot(i, &gesture.before[i]).is_none() {
                    continue;
                }
                let mut points = gesture.before[i].clone();
                for (j, point) in points.iter_mut().enumerate() {
                    if !self.is_selected(i, j) {
                        continue;
                    }
                    let v = *point - gesture.pivot;
                    *point = match gesture.transform {
                        Transform::Move => *point + moved,
                        Transform::Rotate => gesture.pivot + rotation * v,
                        Transform::Scale => {
                            gesture.pivot
                                + axis.map_or(v * scale, |a| v + a * (a.dot(v) * (scale - 1.)))
                        }
                    };
                }
                if self.snap.enabled {
                    self.project(
                        i,
                        &mut points,
                        gesture.patches[i]
                            .as_ref()
                            .ok_or("Нет исходного участка для привязки.")?,
                    )?;
                }
                *target = Some(points);
            }
            self.apply(&gesture.before, targets)
        })();
        if let Err(error) = result {
            self.status = error.into();
        }
        self.gesture = Some(gesture);
    }

    fn ray(&self, rect: Rect, p: Pos2) -> (Vec3, Vec3) {
        self.camera.picking_ray(
            Vec2::new(
                (p.x - rect.left()) / rect.width(),
                (p.y - rect.top()) / rect.height(),
            ),
            rect.aspect_ratio(),
        )
    }

    fn panel(&mut self, ui: &mut egui::Ui, layout: &mut super::Layout) -> Outcome {
        ui.heading("Bone Edit Mode");
        ui.label("Нейтральная поза");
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
        let mut chosen = self.active;
        egui::ComboBox::from_id_salt("bone_part")
            .selected_text(&self.parts[self.active].id)
            .show_ui(ui, |ui| {
                for (i, part) in self.parts.iter().enumerate() {
                    ui.selectable_value(&mut chosen, i, &part.id);
                }
            });
        if chosen != self.active && self.gesture.is_none() {
            self.select_part(chosen);
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(self.element == Element::Bone, "Объекты")
                .on_hover_text("Tab")
                .clicked()
            {
                self.set_element(Element::Bone);
            }
            if ui
                .selectable_label(self.element != Element::Bone, "Редактирование")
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
        super::workspace::section(
            ui,
            &mut layout.editing_tools_open,
            "Инструменты",
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .selectable_label(!self.show_gizmo, "Выбор")
                        .on_hover_text("Q")
                        .clicked()
                    {
                        self.show_gizmo = false;
                    }
                    for (tool, label) in [
                        (Transform::Move, "G"),
                        (Transform::Rotate, "R"),
                        (Transform::Scale, "S"),
                    ] {
                        if ui
                            .selectable_label(self.show_gizmo && self.tool == tool, label)
                            .clicked()
                        {
                            self.tool = tool;
                            self.show_gizmo = true;
                        }
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.toggle_value(&mut self.local_axes, "Локальные оси");
                    ui.toggle_value(&mut self.bone_pivot, "Центр опоры");
                    ui.checkbox(&mut self.mirror, "Зеркало");
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Рамка").on_hover_text("B").clicked() {
                        self.box_select = true;
                    }
                    if ui.button("Всё").on_hover_text("A").clicked() {
                        self.select_all(true);
                    }
                    if ui.button("Снять").clicked() {
                        self.select_all(false);
                    }
                    if ui
                        .add_enabled(self.element == Element::Bone, egui::Button::new("Копия"))
                        .on_hover_text("Shift+D")
                        .clicked()
                    {
                        self.duplicate_objects();
                    }
                });
            },
        );
        super::workspace::section(
            ui,
            &mut layout.snap_open,
            "Привязка к поверхности",
            |ui| {
                ui.separator();
                ui.horizontal(|ui| {
                    let (rect, icon) =
                        ui.allocate_exact_size(egui::vec2(16.0, 17.0), egui::Sense::click());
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
                ui.add(
                    egui::Slider::new(&mut self.snap.distance, 0.01..=0.8).text("Макс. расстояние"),
                );
                ui.add(
                    egui::Slider::new(&mut self.snap.radius, 0.10..=1.50).text("Радиус участка"),
                );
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
            },
        );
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
        ui.small("Нейтральная поза · правка анатомических опор");
        ui.label(&self.status);
        Outcome::Stay
    }

    pub(super) fn update(&mut self, ctx: &egui::Context, layout: &mut super::Layout) -> Outcome {
        let mut outcome = Outcome::Stay;
        if layout.tools {
            let panel = egui::SidePanel::left("bone_edit")
                .default_width(layout.width(ctx, false))
                .min_width(170.0)
                .max_width((ctx.screen_rect().width() * 0.33).max(170.0))
                .resizable(self.gesture.is_none())
                .show(ctx, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.add_enabled_ui(self.gesture.is_none(), |ui| {
                            outcome = self.panel(ui, layout);
                        });
                    });
                });
            layout.left = panel.response.rect.width();
        }
        if layout.properties {
            let panel = egui::SidePanel::right("bone_properties")
                .default_width(layout.width(ctx, true))
                .min_width(170.0)
                .max_width((ctx.screen_rect().width() * 0.33).max(170.0))
                .resizable(self.gesture.is_none())
                .show(ctx, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.display.panel(ui, &mut layout.skeleton_open);
                        super::workspace::section(
                            ui,
                            &mut layout.selection_open,
                            "Выбранная опора",
                            |ui| {
                                let part = &self.parts[self.active];
                                ui.strong(&part.id);
                                ui.label(format!(
                                    "Вершины: {} · Квады: {}",
                                    part.points.len(),
                                    part.profile.quads.len()
                                ));
                                if self.element == Element::Bone {
                                    ui.label(format!(
                                        "Выбрано опор: {}",
                                        self.objects.iter().filter(|&&s| s).count()
                                    ));
                                } else {
                                    ui.label(format!("Выделено элементов: {}", self.marked.len()));
                                }
                            },
                        );
                    });
                });
            layout.right = panel.response.rect.width();
        }
        egui::CentralPanel::default().show(ctx, |ui| self.viewport(ui));
        outcome
    }

    fn pick(&mut self, rect: Rect, pointer: Pos2, add: bool) {
        if !self.display.polygonal {
            return;
        }
        let (eye, ray) = self.ray(rect, pointer);
        let depth = (!self.display.in_front && self.display.opacity > 0.0).then_some(&self.surface);
        if self.element == Element::Bone {
            let hit = self
                .parts
                .iter()
                .enumerate()
                .filter(|(i, _)| !self.display.isolate || self.objects[*i])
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
                if add {
                    self.objects[index] = !self.objects[index];
                    if self.objects[index] {
                        self.activate(index);
                    } else if let Some(other) = self.objects.iter().position(|&selected| selected) {
                        self.activate(other);
                    }
                } else {
                    self.select_part(index);
                }
            } else if !add {
                self.objects.fill(false);
            }
            return;
        }
        let part = &self.parts[self.active];
        let coords: Vec<_> = part
            .points
            .iter()
            .map(|&p| {
                screen(&self.camera, rect, p)
                    .filter(|_| skeleton_display::visible(self.camera.visibility_eye(p), p, depth))
            })
            .collect();
        let closest = self
            .elements()
            .into_iter()
            .enumerate()
            .filter_map(|(id, points)| {
                let distance = match self.element {
                    Element::Bone => unreachable!(),
                    Element::Vertex => coords[points[0]]?.distance(pointer),
                    Element::Edge => {
                        let start = coords[points[0]]?;
                        let end = coords[points[1]]?;
                        let edge = end - start;
                        let fraction = ((pointer - start).dot(edge) / edge.length_sq().max(1e-5))
                            .clamp(0.0, 1.0);
                        (start + edge * fraction).distance(pointer)
                    }
                    Element::Face => points[1..]
                        .windows(2)
                        .filter_map(|pair| {
                            let (t, _) = crate::physics::ray_triangle(
                                eye,
                                ray,
                                part.points[points[0]],
                                part.points[pair[0]],
                                part.points[pair[1]],
                            )?;
                            skeleton_display::visible(eye, eye + ray * t, depth).then_some(t)
                        })
                        .min_by(f32::total_cmp)?,
                };
                (self.element == Element::Face || distance <= 11.0).then_some((id, distance))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if !add {
            self.marked.clear();
        }
        if let Some((id, _)) = closest {
            if let Some(existing) = self.marked.iter().position(|&old| old == id) {
                self.marked.swap_remove(existing);
            } else {
                self.marked.push(id);
            }
        }
        self.update_selected_points();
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
                joint_weights: false,
                clay: false,
                topology: Default::default(),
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
                let active = if self.element == Element::Bone {
                    self.objects[index]
                } else {
                    index == self.active
                };
                if display.isolate && !active {
                    continue;
                }
                let color = if active {
                    skeleton_display::ACTIVE
                } else {
                    Color32::GOLD
                };
                if display.faces {
                    for &ids in &part.bone.triangles {
                        let color = if ids.iter().all(|&id| self.is_selected(index, id)) {
                            Color32::from_rgba_unmultiplied(240, 197, 50, 105)
                        } else {
                            Color32::from_rgba_unmultiplied(89, 205, 190, 58)
                        };
                        overlay.face(ids.map(|i| part.points[i]), color);
                    }
                }
                if display.edges {
                    for &[a, b] in &part.bone.edges {
                        let selected = self.is_selected(index, a) && self.is_selected(index, b);
                        overlay.line(
                            part.points[a],
                            part.points[b],
                            if selected { 2.6 } else { 1.5 },
                            if selected && self.element != Element::Bone {
                                Color32::YELLOW
                            } else {
                                color
                            },
                        );
                    }
                }
                if display.vertices {
                    for (i, &point) in part.points.iter().enumerate() {
                        let selected = self.is_selected(index, i);
                        overlay.point(
                            point,
                            if selected { 4.0 } else { 2.7 },
                            if selected && self.element != Element::Bone {
                                Color32::YELLOW
                            } else {
                                color
                            },
                        );
                    }
                }
                if display.names {
                    let center = part.points.iter().sum::<Vec3>() / part.points.len() as f32;
                    overlay.label(center, &part.id, color);
                }
            }
        }
        if let Some(hit) = self.chosen_region {
            if let Some(p) = screen(&self.camera, rect, hit.point) {
                painter.circle_stroke(p, 6., Stroke::new(2_f32, Color32::LIGHT_BLUE));
            }
        }
        if let (Some(a), Some(b)) = (self.drag_box, ui.ctx().pointer_latest_pos()) {
            let area = Rect::from_two_pos(a, b);
            painter.rect_filled(area, 0.0, Color32::from_rgba_unmultiplied(78, 162, 245, 35));
            painter.rect_stroke(
                area,
                0.0,
                Stroke::new(1.0_f32, Color32::LIGHT_BLUE),
                egui::StrokeKind::Inside,
            );
        }
        self.draw_gizmo(&painter, rect);
    }
}

fn copy_id(id: &str) -> Option<(&str, usize)> {
    let (source, number) = id.rsplit_once(".copy.")?;
    Some((source, number.parse().ok()?))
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
        for (loaded, expected) in reopened_editor.parts.iter().zip(after.iter()) {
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
            .zip(before.iter())
            .flat_map(|(a, b)| a.iter().zip(b))
        {
            assert!(a.distance(*b) < 1e-5);
        }
        editor
            .save()
            .expect("replace the existing sidecar atomically");
        let neutral = editor.snapshot();
        editor.snap.enabled = false;
        editor.mirror = false;
        editor.objects[1] = true;
        editor.start(rect.center(), Transform::Move, Some(Axis::X), false);
        editor.gesture.as_mut().unwrap().number = "0.025".into();
        let pointer = rect.center() + egui::vec2(13.0, 0.0);
        editor.update_gesture(rect, pointer, false);
        for id in 0..2 {
            assert!(editor.parts[id]
                .points
                .iter()
                .zip(&neutral[id])
                .all(|(moved, base)| (*moved - *base - 0.025 * Vec3::X).length() < 1e-5));
        }
        let gesture = editor.gesture.take().unwrap();
        editor.commit(gesture.before);
        editor.history(false);
        assert_eq!(editor.snapshot(), neutral);

        editor.set_element(Element::Face);
        editor.marked.extend([0, 1]);
        editor.update_selected_points();
        let shared = editor.parts[0].bone.quads[0]
            .iter()
            .copied()
            .find(|i| editor.parts[0].bone.quads[1].contains(i))
            .unwrap();
        editor.marked.remove(0);
        editor.update_selected_points();
        assert!(editor.selected[shared]);
        editor.set_element(Element::Vertex);
        editor.select_box(rect, rect, false);
        assert!(editor.selected.iter().any(|&selected| selected));
        editor.set_element(Element::Bone);

        editor.select_part(0);
        assert!(editor.duplicate_objects());
        assert_eq!(editor.parts.last().unwrap().id, "clavicle.L.copy.1");
        editor.history(false);
        assert_eq!(editor.parts.len(), neutral.len());
        editor.history(true);
        assert_eq!(editor.parts.last().unwrap().id, "clavicle.L.copy.1");
        editor.save().unwrap();
        let (with_copy, copy_body) = ImportedRig::load(&report_model).unwrap();
        let roundtripped = Editor::new(&with_copy, &copy_body).unwrap();
        assert_eq!(roundtripped.parts.last().unwrap().profile.quads.len(), 6);
        assert_eq!(roundtripped.parts.last().unwrap().id, "clavicle.L.copy.1");
        assert_eq!(with_copy.joint_ids.len(), original_rig.joint_ids.len());

        editor.select_part(0);
        editor.start(rect.center(), Transform::Move, Some(Axis::X), false);
        let mut times = Vec::new();
        for i in 1..=240 {
            let start = Instant::now();
            editor.update_gesture(
                rect,
                rect.center() + egui::vec2((i % 20 + 1) as f32, 0.0),
                false,
            );
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "Preview CPU, 240 updates · median {:.4} ms · P95 {:.4} ms · max {:.4} ms",
            times[120], times[227], times[239]
        );
        assert_eq!(body.rest, original_body);
    }
}
