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
    ) {
        self.vertices.clear();
        self.parts.resize_with(count, Part::default);
        for part in &mut self.parts {
            part.visible = false;
        }
        for (i, bone, t) in meshes {
            let part = &mut self.parts[i];
            part.visible = true;
            if part.state.as_ref() != Some(bone) {
                part.update(bone, t);
            }
            self.vertices.extend_from_slice(&part.vertices);
        }
    }
}

impl Part {
    fn update(&mut self, bone: &Bone, t: &Template) {
        // KTF-DESIGN: immutable topology resides in Template. Object transforms
        // reuse local normals, with the inverse-transpose of the object scale.
        if self
            .state
            .as_ref()
            .is_none_or(|old| old.template != bone.template || old.edited != bone.edited)
        {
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
        for (i, &quad) in t.quads.iter().enumerate() {
            let [a, b, c, d] = if bone.mirrored {
                [quad[0], quad[3], quad[2], quad[1]]
            } else {
                quad
            };
            for (j, (indices, wire)) in [([a, b, c], [1., 0., 1.]), ([a, c, d], [1., 1., 0.])]
                .into_iter()
                .enumerate()
            {
                let at = 2 * i + if bone.mirrored { 1 - j } else { j };
                let normal = orientation * (self.local_normals[at] / scale).normalize_or_zero();
                for (corner, position) in indices.map(|i| self.points[i]).into_iter().enumerate() {
                    let mut v = Vertex::zeroed();
                    v.position = position.into();
                    v.normal = normal.into();
                    v.edge_and_mask[1] = 0.5;
                    v.dsn.rest_position = wire;
                    v.optics[corner] = 1.0;
                    self.vertices.push(v);
                }
            }
        }
        self.state = Some(bone.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bone_lab::{library, scene::Scene};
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
