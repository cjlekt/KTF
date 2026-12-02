use super::{library::Template, scene::Bone};
use crate::{camera::Camera, microstructure::Vertex};
use bytemuck::Zeroable;
use eframe::egui::{self, Pos2, Rect};
use glam::{Mat4, Vec2, Vec3};

pub(super) fn screen(matrix: Mat4, rect: Rect, point: Vec3) -> Option<Pos2> {
    let v = matrix * point.extend(1.0);
    (v.is_finite() && v.w > 0.0 && v.z >= 0.0 && v.z <= v.w)
        .then(|| rect.center() + egui::vec2(rect.width() * v.x, -rect.height() * v.y) * (0.5 / v.w))
}

pub(super) fn ray(camera: &Camera, rect: Rect, pointer: Pos2) -> (Vec3, Vec3) {
    camera.picking_ray(
        Vec2::new(
            (pointer.x - rect.left()) / rect.width(),
            (pointer.y - rect.top()) / rect.height(),
        ),
        rect.aspect_ratio(),
    )
}

#[derive(Default)]
struct Part {
    state: Option<Bone>,
    points: Vec<Vec3>,
    vertices: Vec<Vertex>,
    local_normals: Vec<Vec3>,
    visible: bool,
    coloring: Coloring,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Coloring {
    #[default]
    Plain,
    Deviation,
    Resistance,
}

#[derive(Default)]
pub(super) struct Cache {
    pub vertices: Vec<Vertex>,
    parts: Vec<Part>,
    pub uploaded: usize,
}

impl Cache {
    pub fn points(&self, index: usize) -> &[Vec3] {
        let part = &self.parts[index];
        if part.visible {
            &part.points
        } else {
            &[]
        }
    }

    pub fn update<'a>(
        &mut self,
        meshes: impl Iterator<Item = (usize, &'a Bone, &'a Template)>,
        count: usize,
        deviation_view: bool,
        resistance_view: Option<u64>,
    ) {
        self.vertices.clear();
        self.parts.resize_with(count, Part::default);
        for part in &mut self.parts {
            part.visible = false;
        }
        for (i, bone, t) in meshes {
            let part = &mut self.parts[i];
            part.visible = true;
            let coloring = if resistance_view == Some(bone.id)
                && t.closed_guides.is_some()
                && !bone.is_edited()
            {
                Coloring::Resistance
            } else if deviation_view {
                Coloring::Deviation
            } else {
                Coloring::Plain
            };
            if part.state.as_ref() != Some(bone) || part.coloring != coloring {
                part.update(bone, t, coloring);
            }
            self.vertices.extend_from_slice(&part.vertices);
        }
    }
    pub fn append_reference(&mut self, bone: &Bone, source: &Template) {
        let mut reference = bone.clone();
        reference.lod = 0;
        reference.edited.clear();
        let mut part = Part::default();
        part.update(&reference, source, Coloring::Plain);
        for vertex in &mut part.vertices {
            vertex.edge_and_mask[0] = -1.0;
        }
        self.vertices.extend(part.vertices);
    }
}

impl Part {
    fn update(&mut self, bone: &Bone, t: &Template, coloring: Coloring) {
        // KTF-DESIGN: immutable topology resides in Template. Object transforms
        // reuse local normals, with the inverse-transpose of the object scale.
        if self.state.as_ref().is_none_or(|old| {
            old.template != bone.template || old.lod != bone.lod || old.edited != bone.edited
        }) {
            let local: Vec<_> = bone.shape(t).collect();
            self.local_normals.clear();
            self.local_normals.extend(t.triangles.iter().map(|ids| {
                let [a, b, c] = ids.map(|id| local[id]);
                (b - a).cross(c - a)
            }));
        }
        let orientation = bone.orientation();
        let scale = bone.handed_scale();
        let offset = Vec3::from(bone.position);
        self.points.clear();
        self.points
            .extend(bone.shape(t).map(|p| offset + orientation * (scale * p)));
        self.vertices.clear();
        for (face, &tri) in t.triangles.iter().enumerate() {
            let mut ids = tri;
            let mut wire = if face >= 2 * t.quads.len() {
                [1.0; 3]
            } else if face % 2 == 0 {
                [1., 0., 1.]
            } else {
                [1., 1., 0.]
            };
            if bone.mirrored {
                ids.swap(1, 2);
                wire.swap(1, 2);
            }
            let normal = orientation * (self.local_normals[face] / scale).normalize_or_zero();
            for (corner, id) in ids.into_iter().enumerate() {
                let mut v = Vertex::zeroed();
                v.position = self.points[id].to_array();
                v.normal = normal.into();
                v.edge_and_mask[1] = match coloring {
                    Coloring::Resistance => {
                        let guide = t.closed_guides.as_ref().unwrap();
                        0.5 + 0.5 * (guide.resistance[id] / guide.resistance_limit).clamp(0., 1.)
                    }
                    Coloring::Deviation if !bone.is_edited() => {
                        0.5 + 0.5 * (t.deviation[id] / 0.002).clamp(0., 1.)
                    }
                    _ => 0.5,
                };
                v.dsn.rest_position = wire;
                v.optics[corner] = 1.0;
                self.vertices.push(v);
            }
        }
        self.coloring = coloring;
        self.state = Some(bone.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bone_lab::{library, scene::Scene};

    #[test]
    fn resistance_coloring_uses_the_bundled_energy_samples() {
        let templates = library::templates();
        let mesh = templates.iter().find(|t| t.lod == library::AFR_V2).unwrap();
        let guide = mesh.closed_guides.as_ref().unwrap();
        let mut scene = Scene::default();
        let id = scene.add(mesh).unwrap();
        let bone = &scene.bones[0];
        let mut cache = Cache::default();
        cache.update(std::iter::once((0, bone, mesh)), 1, false, Some(id));
        for (&idx, v) in mesh.triangles.iter().flatten().zip(&cache.vertices) {
            let intensity =
                0.5 + 0.5 * (guide.resistance[idx] / guide.resistance_limit).clamp(0., 1.);
            assert_eq!(v.edge_and_mask[1], intensity);
        }
        cache.update(std::iter::once((0, bone, mesh)), 1, false, None);
        assert!(cache.vertices.iter().all(|v| v.edge_and_mask[1] == 0.5));
    }

    #[test]
    fn reflected_draw_normals_match_winding_after_nonuniform_scale() {
        let ts = library::templates();
        let mut scene = Scene::default();
        let id = scene.add(&ts[0]).unwrap();
        scene.bones[0].scale = [0.6, 1.3, 1.6];
        scene.bones[0].rotation_deg = [30.0, -56.0, 12.0];
        scene.copy(id, true).unwrap();
        let mut cache = Cache::default();
        cache.update(
            scene.bones.iter().enumerate().map(|(i, b)| (i, b, &ts[0])),
            2,
            false,
            None,
        );
        for tri in cache.vertices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(tri[i].position));
            assert!(
                (b - a)
                    .cross(c - a)
                    .normalize()
                    .dot(Vec3::from(tri[0].normal))
                    > 0.999
            );
        }
    }
}
