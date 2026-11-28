use std::{collections::BTreeMap, ops::Range};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3, Vec4};

use crate::{data::Surface, physics::Material, strain::PrincipalStrain};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DsnVertex {
    pub rest_position: [f32; 3],
    pub strain: [[i16; 4]; 2],
    pub rotation: [i16; 4],
    pub raw_metric: [[i16; 4]; 2],
}

#[derive(Clone, Copy)]
pub struct Sample {
    a: Vec4,
    b: Vec4,
    rotation: Vec4,
    raw_a: Vec4,
    raw_b: Vec4,
}

impl Default for Sample {
    fn default() -> Self {
        Self {
            a: Vec4::ZERO,
            b: Vec4::W * 0.5,
            rotation: Vec4::W,
            raw_a: Vec4::ZERO,
            raw_b: Vec4::ZERO,
        }
    }
}

impl Sample {
    pub fn pack(self, rest: Vec3) -> DsnVertex {
        DsnVertex {
            rest_position: rest.to_array(),
            strain: [snorm(self.a), snorm(self.b)],
            rotation: snorm(self.rotation.normalize_or_zero()),
            raw_metric: [snorm(self.raw_a * 0.5), snorm(self.raw_b * 0.5)],
        }
    }

    pub fn average(samples: impl Iterator<Item = Self>) -> Self {
        let mut count = 0.0;
        let mut a = Vec4::ZERO;
        let mut b = Vec4::ZERO;
        let mut rotation = Vec4::ZERO;
        let mut raw_a = Vec4::ZERO;
        let mut raw_b = Vec4::ZERO;
        for sample in samples {
            a += sample.a;
            b += sample.b;
            raw_a += sample.raw_a;
            raw_b += sample.raw_b;
            rotation += same_hemisphere(rotation, sample.rotation);
            count += 1.0;
        }
        Self {
            a: a / count,
            b: b / count,
            raw_a: raw_a / count,
            raw_b: raw_b / count,
            rotation: rotation.normalize_or_zero(),
        }
    }

    pub fn lerp(self, other: Self, amount: f32) -> Self {
        Self {
            a: self.a.lerp(other.a, amount),
            b: self.b.lerp(other.b, amount),
            raw_a: self.raw_a.lerp(other.raw_a, amount),
            raw_b: self.raw_b.lerp(other.raw_b, amount),
            rotation: self
                .rotation
                .lerp(same_hemisphere(self.rotation, other.rotation), amount)
                .normalize_or_zero(),
        }
    }
}

fn snorm(value: Vec4) -> [i16; 4] {
    value
        .clamp(-Vec4::ONE, Vec4::ONE)
        .to_array()
        .map(|x| (x * 32767.0).round() as i16)
}

fn same_hemisphere(reference: Vec4, rotation: Vec4) -> Vec4 {
    if reference.dot(rotation) < 0.0 {
        -rotation
    } else {
        rotation
    }
}

struct Triangle {
    vertices: [usize; 3],
    basis: Mat3,
    rest_orientation: Quat,
    inverse_length: f32,
    shear: f32,
    inverse_height: f32,
    area: f32,
}

impl Triangle {
    fn new(rest: &[Vec3], vertices: [usize; 3]) -> Option<Self> {
        let [a, b, c] = vertices.map(|i| rest[i]);
        let ab = b - a;
        let ac = c - a;
        let cross = ab.cross(ac);
        let area = cross.length();
        if area < 1.0e-10 {
            return None;
        }
        let u = ab.normalize();
        let normal = cross / area;
        let v = normal.cross(u);
        let basis = Mat3::from_cols(u, v, normal);
        Some(Self {
            vertices,
            basis,
            rest_orientation: Quat::from_mat3(&basis),
            inverse_length: 1.0 / ab.length(),
            shear: ac.dot(u),
            inverse_height: 1.0 / ac.dot(v),
            area,
        })
    }

    fn measure(&self, positions: &[Vec3]) -> (Vec4, Vec4, Vec4, Vec3) {
        let [a, b, c] = self.vertices.map(|i| positions[i]);
        let u = (b - a) * self.inverse_length;
        let v = ((c - a) - u * self.shear) * self.inverse_height;
        let cross = (b - a).cross(c - a);
        let normal = cross.normalize_or_zero();
        // Polar rotation of the two tangent columns, separated from strain.
        let ru = (u + v.cross(normal)).normalize_or_zero();
        let mut rotation = Vec4::W;
        if normal != Vec3::ZERO && ru != Vec3::ZERO {
            let basis = Mat3::from_cols(ru, normal.cross(ru), normal);
            rotation = Vec4::from(
                (Quat::from_mat3(&basis) * self.rest_orientation.conjugate()).to_array(),
            );
        }
        let euu = 0.5 * (u.length_squared() - 1.0);
        let evv = 0.5 * (v.length_squared() - 1.0);
        let euv = 0.5 * u.dot(v);
        let tx = self.basis.x_axis;
        let ty = self.basis.y_axis;
        let tensor =
            outer(tx, tx) * euu + outer(ty, ty) * evv + (outer(tx, ty) + outer(ty, tx)) * euv;
        let (s, t) = components(tensor);
        (s, t, same_hemisphere(Vec4::W, rotation), cross)
    }
}

fn outer(u: Vec3, v: Vec3) -> Mat3 {
    Mat3::from_cols(u * v.x, u * v.y, u * v.z)
}

fn components(m: Mat3) -> (Vec4, Vec4) {
    (
        Vec4::new(m.x_axis.x, m.y_axis.y, m.z_axis.z, m.x_axis.y),
        Vec4::new(m.x_axis.z, m.y_axis.z, 0.0, 0.0),
    )
}

struct Hinge {
    vertices: [usize; 2],
    faces: [usize; 2],
    rest_sine: f32,
    rest_cosine: f32,
    across: Vec3,
    area: f32,
}

#[derive(Default, Clone, Copy)]
struct Node {
    a: Vec4,
    b: Vec4,
    rotation: Vec4,
    area: f32,
    bend_area: f32,
    bend_a: Vec4,
    bend_b: Vec4,
}

pub struct DynamicNormals {
    triangles: Vec<Triangle>,
    faces: Vec<Range<usize>>,
    hinges: Vec<Hinge>,
    face_normals: Vec<Vec3>,
    rest_vertex_normals: Vec<Vec3>,
    nodes: Vec<Node>,
    targets: Vec<Sample>,
    pub samples: Vec<Sample>,
    pub pending: bool,
}

impl DynamicNormals {
    pub fn new(surface: &Surface) -> Self {
        let mut triangles = Vec::new();
        let mut faces = Vec::new();
        let mut rest_normals = Vec::new();
        let mut rest_areas = Vec::new();
        let mut edges: BTreeMap<[usize; 2], ([usize; 2], usize)> = BTreeMap::new();
        let mut hinges = Vec::new();
        for (face_index, face) in surface.faces().enumerate() {
            let start = triangles.len();
            let mut rest_normal = Vec3::ZERO;
            let mut area = 0.0;
            for pair in face[1..].windows(2) {
                if let Some(triangle) = Triangle::new(&surface.rest, [face[0], pair[0], pair[1]]) {
                    rest_normal += triangle.basis.z_axis * triangle.area;
                    area += triangle.area;
                    triangles.push(triangle);
                }
            }
            faces.push(start..triangles.len());
            rest_normals.push(rest_normal.normalize_or_zero());
            rest_areas.push(area);
            for (a, b) in face
                .iter()
                .copied()
                .zip(face.iter().copied().cycle().skip(1))
            {
                let key = [a.min(b), a.max(b)];
                if let Some(([p, q], first)) = edges.remove(&key) {
                    let n0: Vec3 = rest_normals[first];
                    let n1 = rest_normals[face_index];
                    let edge = (surface.rest[q] - surface.rest[p]).normalize_or_zero();
                    let across = (n0 + n1).cross(edge).normalize_or_zero();
                    if across != Vec3::ZERO && n0 != Vec3::ZERO && n1 != Vec3::ZERO {
                        hinges.push(Hinge {
                            vertices: [p, q],
                            faces: [first, face_index],
                            rest_sine: n0.cross(n1).dot(edge),
                            rest_cosine: n0.dot(n1),
                            across,
                            area: rest_areas[first].min(area),
                        });
                    }
                } else {
                    edges.insert(key, ([a, b], face_index));
                }
            }
        }

        let nodes = vec![Node::default(); surface.rest.len()];
        let mut rest_vertex_normals = vec![Vec3::ZERO; surface.rest.len()];
        surface.normals(&surface.rest, &mut rest_vertex_normals);
        let samples = vec![Sample::default(); surface.rest.len()];
        Self {
            triangles,
            face_normals: vec![Vec3::ZERO; faces.len()],
            faces,
            hinges,
            nodes,
            rest_vertex_normals,
            targets: samples.clone(),
            samples,
            pending: false,
        }
    }

    pub fn reset_history(&mut self) {
        self.samples.fill(Sample::default());
        self.targets.fill(Sample::default());
        self.pending = false;
    }

    pub fn measure(
        &mut self,
        surface: &Surface,
        positions: &[Vec3],
        material: &Material,
        mask: &[f32],
        elasticity: f32,
    ) {
        self.nodes.fill(Node::default());
        for (index, face) in surface.faces().enumerate() {
            let mut frame = Node::default();
            let mut face_normal = Vec3::ZERO;
            for triangle in &self.triangles[self.faces[index].clone()] {
                let (a, b, rotation, normal) = triangle.measure(positions);
                frame.a += a * triangle.area;
                frame.b += b * triangle.area;
                frame.rotation += same_hemisphere(frame.rotation, rotation) * triangle.area;
                frame.area += triangle.area;
                face_normal += normal;
            }
            self.face_normals[index] = face_normal.normalize_or_zero();
            for &index in face {
                let node = &mut self.nodes[index];
                node.a += frame.a;
                node.b += frame.b;
                node.rotation += same_hemisphere(node.rotation, frame.rotation);
                node.area += frame.area;
            }
        }

        for hinge in &self.hinges {
            let [a, b] = hinge.vertices;
            let [n0, n1] = hinge.faces.map(|i| self.face_normals[i]);
            let edge = (positions[b] - positions[a]).normalize_or_zero();
            if edge == Vec3::ZERO || n0 == Vec3::ZERO || n1 == Vec3::ZERO {
                continue;
            }
            let sine = n0.cross(n1).dot(edge);
            let bend = sine * hinge.rest_cosine - n0.dot(n1) * hinge.rest_sine;
            let curvature = bend * if bend < 0.0 { 0.30 } else { 0.08 };
            let (strain_a, mut strain_b) =
                components(outer(hinge.across, hinge.across) * curvature);
            strain_b.z = bend;
            for &i in &hinge.vertices {
                let node = &mut self.nodes[i];
                node.bend_a += strain_a * hinge.area;
                node.bend_b += strain_b * hinge.area;
                node.bend_area += hinge.area;
            }
        }

        for (i, (node, target)) in self.nodes.iter().zip(&mut self.targets).enumerate() {
            let area = node.area.max(1.0e-12);
            let bend_area = node.bend_area.max(1.0e-12);
            let stiffness = 1.0 + mask[i] * (material.stiffness - 1.0);
            let elastic = 1.0 + mask[i] * (elasticity - 1.0);
            let a = node.a / area + node.bend_a / bend_area;
            let mut b = node.b / area + node.bend_b / bend_area;
            b.w = (0.5 * elastic / stiffness.sqrt()).clamp(0.05, 1.0);
            let rotation = node.rotation.normalize_or_zero();
            *target = Sample {
                a,
                b,
                raw_a: node.a / area,
                raw_b: node.b / area,
                rotation: if rotation == Vec4::ZERO {
                    Vec4::W
                } else {
                    same_hemisphere(Vec4::W, rotation)
                },
            };
        }
    }

    pub fn restrict_animated_folds(&mut self, zones: &[f32]) {
        // KTF-BUG KTF-022: keep the filtered sample continuous when a bend band leaves
        // a vertex. advance() relaxes the fold to its new target using material recovery.
        for (target, &zone) in self.targets.iter_mut().zip(zones) {
            let scale = zone * 0.68;
            target.a *= scale;
            target.b *= Vec4::new(scale, scale, scale, 1.0);
        }
    }

    /// Green–Lagrange principal strains from geometry, before visual curvature and history.
    pub fn principal_strains(&self) -> impl Iterator<Item = PrincipalStrain> + '_ {
        self.nodes
            .iter()
            .zip(&self.rest_vertex_normals)
            .map(|(node, &normal)| {
                if normal == Vec3::ZERO || node.area <= 1.0e-12 {
                    PrincipalStrain::default()
                } else {
                    let [xx, yy, zz, xy] = (node.a / node.area).to_array();
                    let [xz, yz, _, _] = (node.b / node.area).to_array();
                    let tensor = Mat3::from_cols(
                        Vec3::new(xx, xy, xz),
                        Vec3::new(xy, yy, yz),
                        Vec3::new(xz, yz, zz),
                    );
                    PrincipalStrain::from_tensor(normal, tensor)
                }
            })
    }

    pub fn advance(&mut self, material: &Material, mask: &[f32], elapsed: f32) -> bool {
        let dt = if elapsed.is_finite() {
            elapsed.clamp(0.0, 0.05)
        } else {
            0.0
        };
        let mut changed = false;
        self.pending = false;
        for (i, (sample, target)) in self.samples.iter_mut().zip(&self.targets).enumerate() {
            let delta = (sample.a - target.a)
                .abs()
                .max((sample.b - target.b).abs())
                .max_element();
            if delta > 0.0006 {
                let damping = 1.0 + mask[i] * (material.damping - 1.0);
                let recovery = 1.0 + mask[i] * (material.recovery - 1.0);
                let unloading = target.a.length_squared() + target.b.truncate().length_squared()
                    < sample.a.length_squared() + sample.b.truncate().length_squared();
                let rate = if unloading {
                    13.0 * recovery.sqrt()
                } else {
                    25.0
                };
                let smoothing = 1.0 - (-rate * dt / damping.sqrt()).exp();
                sample.a = sample.a.lerp(target.a, smoothing);
                sample.b = sample.b.lerp(target.b, smoothing);
                self.pending = true;
                changed = true;
            } else if delta > 0.0 {
                sample.a = target.a;
                sample.b = target.b;
                changed = true;
            }
            if sample.raw_a != target.raw_a || sample.raw_b != target.raw_b {
                sample.raw_a = target.raw_a;
                sample.raw_b = target.raw_b;
                changed = true;
            }
            if sample.rotation != target.rotation {
                // Material directions follow the posed orientation immediately; strength is filtered.
                sample.rotation = target.rotation;
                changed = true;
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sheet() -> Surface {
        Surface {
            rest: vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::X + Vec3::Y,
                Vec3::Y,
                -Vec3::Y,
                Vec3::X - Vec3::Y,
            ],
            quads: vec![[0, 1, 2, 3], [1, 0, 4, 5]],
            body_faces: Vec::new(),
        }
    }

    #[test]
    fn animated_folds_leave_open_skin_and_raw_strain_alone() {
        let surface = crate::data::Surface::patch();
        let mut normals = DynamicNormals::new(&surface);
        let mut zones = vec![0.0; surface.rest.len()];
        zones[1] = 1.0;
        for item in normals.targets.iter_mut().chain(&mut normals.samples) {
            item.a = Vec4::splat(-0.20);
            item.b = Vec4::splat(0.50);
            item.raw_a = item.a;
            item.raw_b = item.b;
        }
        normals.restrict_animated_folds(&zones);
        assert_eq!(normals.targets[0].a, Vec4::ZERO);
        assert_eq!(normals.samples[0].a, Vec4::splat(-0.20));
        let material = Material::default();
        let mask = vec![1.0; surface.rest.len()];
        assert!(normals.advance(&material, &mask, 1.0 / 60.0));
        assert!(normals.samples[0].a.x > -0.20 && normals.samples[0].a.x < 0.0);
        for _ in 0..120 {
            normals.advance(&material, &mask, 1.0 / 60.0);
        }
        assert_eq!(normals.samples[0].a, Vec4::ZERO);
        assert!(normals.targets[1].a.x < -0.1);
        assert_eq!(normals.targets[0].b.w, 0.5);
        assert_eq!(normals.targets[0].raw_a, Vec4::splat(-0.20));
        assert_eq!(normals.samples[0].raw_b, Vec4::splat(0.50));
    }

    #[test]
    fn strain_tracks_compression_and_stretch_in_material_axes() {
        let surface = sheet();
        let deformed: Vec<_> = surface
            .rest
            .iter()
            .map(|p| *p * Vec3::new(1.15, 0.78, 1.0))
            .collect();
        let mut dsn = DynamicNormals::new(&surface);
        dsn.measure(&surface, &deformed, &Material::default(), &[1.0; 6], 1.0);
        for node in &dsn.targets {
            assert!((node.a.x - (1.15_f32.powi(2) - 1.0) * 0.5).abs() < 1.0e-6);
            assert!((node.a.y - (0.78_f32.powi(2) - 1.0) * 0.5).abs() < 1.0e-6);
            assert!(node.a.w.abs() < 1.0e-6);
        }
    }

    #[test]
    fn an_isometric_hinge_adds_fold_direction_without_edge_stretch() {
        let surface = sheet();
        let mut posed = surface.rest.clone();
        let fold = Quat::from_rotation_x(-0.65);
        posed[4] = fold * posed[4];
        posed[5] = fold * posed[5];
        for face in &surface.quads {
            for (a, b) in face.iter().zip(face.iter().cycle().skip(1)) {
                assert!(
                    (posed[*a].distance(posed[*b]) - surface.rest[*a].distance(surface.rest[*b]))
                        .abs()
                        < 1e-6
                );
            }
        }

        let mut dsn = DynamicNormals::new(&surface);
        dsn.measure(&surface, &posed, &Material::default(), &[1.0; 6], 1.0);
        assert!(dsn.targets[0].b.z < -0.5);
        assert!(dsn.targets[0].a.y < -0.10);
        assert!(dsn.targets[0].a.x.abs() < 1e-6);
        assert!(dsn.targets[4].a.abs().max_element() < 1e-6);
    }

    #[test]
    fn rigid_rotation_keeps_rest_strain_and_transports_the_pattern() {
        let surface = sheet();
        let rotation = Quat::from_rotation_z(1.4) * Quat::from_rotation_x(0.6);
        let posed: Vec<_> = surface
            .rest
            .iter()
            .map(|&p| rotation * p + Vec3::splat(4.0))
            .collect();
        let mut dsn = DynamicNormals::new(&surface);
        dsn.measure(&surface, &posed, &Material::default(), &[1.0; 6], 1.0);
        for node in &dsn.targets {
            assert!(node.a.abs().max_element() < 2e-6);
            let frame = Quat::from_array(node.rotation.to_array());
            assert!((frame * Vec3::Y).distance(rotation * Vec3::Y) < 1e-6);
        }
    }

    #[test]
    fn unloading_is_filtered_and_recovers_at_the_masked_material_rate() {
        let surface = sheet();
        let mut dsn = DynamicNormals::new(&surface);
        let compressed: Vec<_> = surface
            .rest
            .iter()
            .map(|p| *p * Vec3::new(1.0, 0.75, 1.0))
            .collect();
        let material = Material {
            stiffness: 2.0,
            damping: 2.0,
            recovery: 0.25,
        };
        let mask = [1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        dsn.measure(&surface, &compressed, &material, &mask, 1.8);
        assert!(dsn.targets[0].b.w > dsn.targets[1].b.w);
        for _ in 0..150 {
            dsn.advance(&material, &mask, 0.016);
        }
        let loaded = dsn.samples[0].a.y;
        dsn.measure(&surface, &surface.rest, &material, &mask, 1.8);
        dsn.advance(&material, &mask, 0.016);
        assert!(dsn.samples[0].a.y > loaded && dsn.samples[0].a.y < -0.1);
        assert!(dsn.samples[0].a.y < dsn.samples[1].a.y);
        for _ in 0..150 {
            dsn.advance(&material, &mask, 0.016);
        }
        assert!(dsn.samples[0].a.y.abs() < 1e-6 && !dsn.pending);
    }
}
