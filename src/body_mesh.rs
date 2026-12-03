use bytemuck::Zeroable;
use glam::{Vec2, Vec3};

use crate::{
    data::Surface,
    dynamic_normals::{DsnVertex, Sample},
    microstructure::{groove, Vertex},
};

pub struct BodyMesh {
    normals: Vec<Vec3>,
    baked_uv: Option<Vec<[f32; 2]>>,
    dsn_corners: Vec<DsnVertex>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl BodyMesh {
    pub(crate) fn triangle_positions(&self, face: usize) -> Option<[Vec3; 3]> {
        let indices = self.indices.chunks_exact(3).nth(face)?;
        Some([0, 1, 2].map(|i| Vec3::from_array(self.vertices[indices[i] as usize].position)))
    }

    pub fn new(surface: &Surface, mask: &[f32]) -> Self {
        let mut offset = 0;
        let mut indices = Vec::new();
        for face in surface.faces() {
            for i in 0..face.len() as u32 {
                indices.extend([
                    offset + i,
                    offset + (i + 1) % face.len() as u32,
                    offset + face.len() as u32,
                ]);
            }
            offset += face.len() as u32 + 1;
        }
        let mut mesh = Self {
            normals: vec![Vec3::ZERO; surface.rest.len()],
            baked_uv: None,
            dsn_corners: vec![DsnVertex::zeroed(); surface.rest.len()],
            vertices: vec![Vertex::zeroed(); offset as usize],
            indices,
        };
        mesh.update(surface, &surface.rest, mask, true);
        mesh
    }

    pub fn enable_demo_uv(&mut self, surface: &Surface) {
        let mut bytes = include_bytes!("../assets/body.ktfuv").chunks_exact(8);
        let mut uv = vec![[0.0; 2]; self.vertices.len()];
        let mut offset = 0;
        for face in surface.faces() {
            let mut center = Vec2::ZERO;
            for slot in &mut uv[offset..offset + face.len()] {
                let point = bytes.next().expect("bundled UV corner");
                *slot = [
                    f32::from_le_bytes(point[..4].try_into().unwrap()),
                    f32::from_le_bytes(point[4..].try_into().unwrap()),
                ];
                center += Vec2::from_array(*slot);
            }
            uv[offset + face.len()] = (center / face.len() as f32).to_array();
            offset += face.len() + 1;
        }
        assert!(bytes.next().is_none() && bytes.remainder().is_empty());
        for (vertex, uv) in self.vertices.iter_mut().zip(&uv) {
            vertex.uv = *uv;
        }
        self.baked_uv = Some(uv);
    }

    pub fn set_imported_uv(&mut self, corners: &[[[f32; 2]; 3]]) {
        if self.vertices.len() != corners.len() * 4 {
            return;
        }
        let uv: Vec<_> = corners
            .iter()
            .flat_map(|face| {
                let center = face.iter().map(|p| Vec2::from_array(*p)).sum::<Vec2>() / 3.0;
                [face[0], face[1], face[2], center.to_array()]
            })
            .collect();
        for (vertex, tex) in self.vertices.iter_mut().zip(&uv) {
            vertex.uv = *tex;
        }
        self.baked_uv = Some(uv);
    }

    pub fn update(&mut self, surface: &Surface, positions: &[Vec3], mask: &[f32], relief: bool) {
        surface.normals(positions, &mut self.normals);

        let mut offset = 0;
        for face in surface.faces() {
            let mut center = Vec3::ZERO;
            let mut center_normal = Vec3::ZERO;
            let mut center_mask = 0.0;
            for (j, &i) in face.iter().enumerate() {
                self.vertices[offset + j] = vertex(positions[i], self.normals[i], 0.0, mask[i]);
                center += positions[i];
                center_normal += self.normals[i];
                center_mask += mask[i];
            }
            center /= face.len() as f32;
            center_normal = center_normal.normalize_or_zero();

            // Displace just the interior sample; shared polygon borders stay coincident.
            if relief {
                if let [a, b, c, d] = *face {
                    let rest_center =
                        (surface.rest[a] + surface.rest[b] + surface.rest[c] + surface.rest[d])
                            * 0.25;
                    let rest_spans = spans([a, b, c, d], &surface.rest);
                    let stretch =
                        spans([a, b, c, d], positions) / rest_spans.max(Vec2::splat(1.0e-6));
                    let depth = rest_spans.min_element().min(0.045) * 0.055;
                    let phase_u = rest_center.dot(Vec3::new(192.0, 91.0, 127.0));
                    let phase_v = rest_center.dot(Vec3::new(-62.0, 226.0, 141.0));
                    let height = 0.6 * groove(phase_u, stretch.x, stretch.y)
                        + 0.4 * groove(phase_v, stretch.y, stretch.x);
                    center += center_normal * (height * depth);
                }
            }
            self.vertices[offset + face.len()] =
                vertex(center, center_normal, 1.0, center_mask / face.len() as f32);
            offset += face.len() + 1;
        }
        if let Some(uv) = &self.baked_uv {
            for (vertex, uv) in self.vertices.iter_mut().zip(uv) {
                vertex.uv = *uv;
            }
        }
    }

    pub fn apply_skin_shading(
        &mut self,
        surface: &Surface,
        base: &[Vec3],
        driver: Option<&[Vec3]>,
        simulated: Option<&[Vec3]>,
    ) {
        let mut shaded = self.normals.clone();
        if let Some(driver) = driver {
            surface.normals(driver, &mut shaded);
        }
        if let Some(simulated) = simulated {
            // Only a bounded change of normal crosses from the physical skin to the surface.
            let proxy: Vec<_> = base
                .iter()
                .zip(simulated)
                .map(|(&p, &s)| p + ((s - p) * 0.55).clamp_length_max(0.008))
                .collect();
            let mut skin_normals = vec![Vec3::ZERO; shaded.len()];
            surface.normals(&proxy, &mut skin_normals);
            for ((normal, &skin), &base) in shaded.iter_mut().zip(&skin_normals).zip(&self.normals)
            {
                let tilt = (skin - base).clamp_length_max(0.16);
                if tilt.length_squared() > 1.0e-10 {
                    *normal = (*normal + tilt).normalize_or_zero();
                }
            }
        }
        let mut offset = 0;
        for face in surface.faces() {
            let mut center = Vec3::ZERO;
            for (j, &index) in face.iter().enumerate() {
                self.vertices[offset + j].normal = shaded[index].to_array();
                center += shaded[index];
            }
            self.vertices[offset + face.len()].normal = center.normalize_or_zero().to_array();
            offset += face.len() + 1;
        }
    }

    pub fn apply_optics(&mut self, surface: &Surface, optics: &[Vec3]) {
        let mut offset = 0;
        for face in surface.faces() {
            let mut center = Vec3::ZERO;
            for (j, &i) in face.iter().enumerate() {
                self.vertices[offset + j].optics = optics[i].to_array();
                center += optics[i];
            }
            self.vertices[offset + face.len()].optics = (center / face.len() as f32).to_array();
            offset += face.len() + 1;
        }
    }

    pub fn apply_dsn(&mut self, surface: &Surface, samples: &[Sample]) {
        for (i, packed) in self.dsn_corners.iter_mut().enumerate() {
            *packed = samples[i].pack(surface.rest[i]);
        }
        let mut offset = 0;
        for face in surface.faces() {
            let mut rest_center = Vec3::ZERO;
            for (j, &i) in face.iter().enumerate() {
                rest_center += surface.rest[i];
                self.vertices[offset + j].dsn = self.dsn_corners[i];
            }
            let center = Sample::average(face.iter().map(|&i| samples[i]));
            self.vertices[offset + face.len()].dsn = center.pack(rest_center / face.len() as f32);
            offset += face.len() + 1;
        }
    }
}

fn vertex(position: Vec3, normal: Vec3, edge: f32, mask: f32) -> Vertex {
    Vertex {
        position: position.to_array(),
        normal: normal.to_array(),
        uv: [0.0; 2],
        edge_and_mask: [edge, mask],
        dsn: DsnVertex::zeroed(),
        optics: [0.36, 0.0, 0.0],
    }
}

fn spans([a, b, c, d]: [usize; 4], p: &[Vec3]) -> Vec2 {
    Vec2::new(
        0.5 * (p[a].distance(p[b]) + p[d].distance(p[c])),
        0.5 * (p[a].distance(p[d]) + p[b].distance(p[c])),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn animated_skin_perturbs_shading_on_a_fixed_body_surface() {
        let surface = Surface::body();
        let mask = vec![1.0; surface.rest.len()];
        let mut mesh = BodyMesh::new(&surface, &mask);
        mesh.update(&surface, &surface.rest, &mask, false);
        let before = mesh.vertices.clone();
        let mut simulated = surface.rest.clone();
        simulated[0] += Vec3::splat(5.0);
        mesh.apply_skin_shading(&surface, &surface.rest, None, Some(&simulated));
        assert!(mesh
            .vertices
            .iter()
            .zip(&before)
            .all(|(a, b)| a.position == b.position));
        assert!(mesh
            .vertices
            .iter()
            .zip(&before)
            .any(|(a, b)| a.normal != b.normal));
        assert!(mesh
            .vertices
            .iter()
            .zip(&before)
            .all(|(a, b)| { Vec3::from(a.normal).distance(Vec3::from(b.normal)) <= 0.18 }));
    }

    #[test]
    fn painted_driver_changes_normals_without_moving_render_vertices() {
        let surface = Surface::body();
        let mask = vec![1.0; surface.rest.len()];
        let mut mesh = BodyMesh::new(&surface, &mask);
        let before = mesh.vertices.clone();
        let mut painted = surface.rest.clone();
        painted[0] += Vec3::splat(0.03);
        mesh.apply_skin_shading(&surface, &surface.rest, Some(&painted), None);
        assert!(mesh
            .vertices
            .iter()
            .zip(&before)
            .all(|(a, b)| a.position == b.position));
        assert!(mesh
            .vertices
            .iter()
            .zip(&before)
            .any(|(a, b)| a.normal != b.normal));
    }

    #[test]
    fn body_relief_changes_geometry_and_preserves_polygon_borders() {
        let surface = Surface::body();
        let mask = vec![1.0; surface.rest.len()];
        let mut mesh = BodyMesh::new(&surface, &mask);
        let original = mesh.vertices.clone();
        mesh.update(&surface, &surface.rest, &mask, false);
        assert!(mesh
            .indices
            .iter()
            .all(|&i| (i as usize) < mesh.vertices.len()));
        assert!(original
            .iter()
            .zip(&mesh.vertices)
            .any(|(a, b)| a.position != b.position));
        assert!(original
            .iter()
            .zip(&mesh.vertices)
            .filter(|(a, _)| a.edge_and_mask[0] == 0.0)
            .all(|(a, b)| a.position == b.position));
    }

    #[test]
    fn dsn_is_identical_for_shared_polygon_corners() {
        let surface = Surface::body();
        let mask = vec![1.0; surface.rest.len()];
        let mut mesh = BodyMesh::new(&surface, &mask);
        let mut dsn = crate::dynamic_normals::DynamicNormals::new(&surface);
        let compressed: Vec<_> = surface
            .rest
            .iter()
            .map(|p| *p * Vec3::new(1.0, 0.80, 1.0))
            .collect();
        let material = crate::physics::Material::default();
        dsn.measure(&surface, &compressed, &material, &mask, 1.0);
        dsn.advance(&material, &mask, 0.05);
        let index_count = mesh.indices.len();
        mesh.apply_dsn(&surface, &dsn.samples);
        let mut seen = vec![None; surface.rest.len()];
        let mut offset = 0;
        for face in surface.faces() {
            for (j, &i) in face.iter().enumerate() {
                let data = bytemuck::bytes_of(&mesh.vertices[offset + j].dsn);
                if let Some(before) = seen[i] {
                    assert_eq!(before, data);
                }
                seen[i] = Some(data);
            }
            offset += face.len() + 1;
        }
        assert_eq!(mesh.indices.len(), index_count);
    }
}
