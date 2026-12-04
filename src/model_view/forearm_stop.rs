use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    time::Instant,
};

use glam::{EulerRot, IVec2, Quat, Vec2, Vec3};

use super::{
    anatomy_project::{MarkedSurfacePoint, SurfacePoint},
    Model,
};
use crate::{imported_rig::ImportedRig, motion::JointRole};

// The imported mesh is normalized to an extent of 4.3 model units.
const MARK_REACH: f32 = 0.15;
const CELL: f32 = 0.10;
const TOLERANCE: f32 = 0.0004;

pub(super) struct ForearmStop {
    attachments: Vec<SurfacePoint>,
    patch: Vec<[usize; 3]>,
    probes: Vec<usize>,
    upper: usize,
    lower: usize,
    torso: usize,
    bind_rotation: Quat,
    bind_axes: [Vec3; 3],
    pub(super) marks: usize,
    pub(super) last: StopStats,
}

#[derive(Clone, Copy, Default)]
pub(super) struct StopStats {
    pub(super) ms: f64,
    #[cfg(test)]
    pub(super) skinning_ms: f64,
    pub(super) before: f32,
    pub(super) after: f32,
    pub(super) corrected: bool,
}

impl ForearmStop {
    pub(super) fn patch_faces(&self) -> &[[usize; 3]] {
        &self.patch
    }

    #[cfg(test)]
    pub(super) fn axes_for_audit(&self) -> [Vec3; 3] {
        self.bind_axes
    }

    #[cfg(test)]
    pub(super) fn coverage_for_audit(&self) -> (usize, usize, usize) {
        (self.marks, self.patch.len(), self.probes.len())
    }

    pub(super) fn new(model: &Model, marked: &[MarkedSurfacePoint]) -> Option<Self> {
        if marked.is_empty()
            || !model.surface.quads.is_empty()
            || model.surface.body_faces.iter().any(|face| face.len() != 3)
        {
            return None;
        }
        let rig = &model.rig;
        let rest = &model.surface.rest;
        let [Some(upper), Some(lower), Some(right), _] = model.arms else {
            return None;
        };
        let map = rig.retarget();
        let torso = map.joints[JointRole::Hips as usize]?;
        let bind: HashMap<_, _> = rig
            .anatomy_bind()
            .map(|(id, points, _)| (id, points[0]))
            .collect();
        let origin = *bind.get(&torso)?;
        let left = *bind.get(&upper)?;
        let right = *bind.get(&right)?;
        let top = (left + right) * 0.5;
        let up = (top - origin).try_normalize()?;
        let across = left - right;
        let side = (across - across.dot(up) * up).try_normalize()?;
        let axis = side.cross(up);
        let (chest, total) = rest
            .iter()
            .zip(&model.gravity.weights)
            .fold((Vec3::ZERO, 0.0), |(sum, weight), (&point, &w)| {
                (sum + w * point, weight + w)
            });
        if total <= 1e-6 {
            return None;
        }
        let front = axis * (chest / total - top).dot(axis).signum();
        let width = across.length();
        let height = top.distance(origin);
        let (moving, _) = rig.body_contact_groups(rest);
        let faces: Vec<_> = model
            .surface
            .body_faces
            .iter()
            .map(|face| {
                let ids = [face[0], face[1], face[2]];
                let [a, b, c] = ids.map(|id| rest[id]);
                let center = (a + b + c) / 3.0 - origin;
                (ids.iter().all(|&id| !moving[id])
                    && center.dot(side).abs() <= width * 0.54
                    && (-0.38 * height..=1.16 * height).contains(&center.dot(up))
                    && (b - a).cross(c - a).normalize_or_zero().dot(front) > 0.12)
                    .then_some(ids)
            })
            .collect();
        let attachments: Vec<_> = marked.iter().map(|point| point.attachment).collect();
        let (patch, marks) = marked_patch(rest, &faces, &attachments);
        let probes: Vec<_> = rig
            .joint_weights(lower)
            .iter()
            .enumerate()
            .filter_map(|(id, &weight)| (weight >= 0.60).then_some(id))
            .collect();
        if marks < 3 || patch.is_empty() || probes.is_empty() {
            return None;
        }
        Some(Self {
            attachments,
            patch,
            probes,
            upper,
            lower,
            torso,
            bind_rotation: map.rest_rotation(torso),
            bind_axes: [side, up, front],
            marks,
            last: StopStats::default(),
        })
    }

    pub(super) fn matches(&self, marked: &[MarkedSurfacePoint]) -> bool {
        self.attachments
            .iter()
            .copied()
            .eq(marked.iter().map(|point| point.attachment))
    }

    pub(super) fn constrain(
        &mut self,
        rig: &ImportedRig,
        positions: &[Vec3],
        offsets: &[Vec3],
    ) -> Option<Vec<Vec3>> {
        let start = Instant::now();
        self.last = StopStats::default();
        let (torso, rotation) = rig.rigid_joint_frame(self.torso);
        let axes = self
            .bind_axes
            .map(|axis| rotation * self.bind_rotation.conjugate() * axis);
        let boundary = Boundary::new(&self.patch, positions, torso, axes);
        let (shoulder, upper_rotation) = rig.rigid_joint_frame(self.upper);
        let (elbow, lower_rotation) = rig.rigid_joint_frame(self.lower);
        let mut upper_turn = Quat::IDENTITY;
        let mut lower_turn = Quat::IDENTITY;
        let mut best = (f32::INFINITY, upper_turn, lower_turn);
        // Project penetrating configurations using only the two rotational Jacobians.
        // The projection has no tangential/friction term and never moves a bone joint offset.
        const ITERATIONS: usize = 22;
        for iteration in 0..=ITERATIONS {
            let joint = shoulder + upper_turn * (elbow - shoulder);
            let mut deepest = (0.0, Vec3::ZERO, Vec3::ZERO);
            for &id in &self.probes {
                let point = joint + lower_turn * (positions[id] - elbow);
                if let Some((depth, normal)) = boundary.penetration(point) {
                    if depth > deepest.0 {
                        deepest = (depth, point, normal);
                    }
                }
            }
            let (depth, point, normal) = deepest;
            if iteration == 0 {
                self.last.before = depth;
            }
            if depth < best.0 {
                best = (depth, upper_turn, lower_turn);
            }
            if depth <= TOLERANCE || iteration == ITERATIONS {
                break;
            }
            let upper = (point - shoulder).cross(normal);
            let lower = (point - joint).cross(normal);
            let compliance = upper.length_squared() + lower.length_squared();
            if compliance <= 1e-8 {
                break;
            }
            let step = (depth - TOLERANCE * 0.5) / compliance;
            let turn = Quat::from_scaled_axis((step * upper).clamp_length_max(0.10));
            upper_turn = (turn * upper_turn).normalize();
            lower_turn =
                (Quat::from_scaled_axis((step * lower).clamp_length_max(0.10)) * turn * lower_turn)
                    .normalize();
        }
        self.last.after = best.0;
        self.last.corrected = best.0 + 1e-6 < self.last.before;
        self.last.ms = start.elapsed().as_secs_f64() * 1000.0;
        if !self.last.corrected {
            return None;
        }
        let (_, upper_turn, lower_turn) = best;
        let mut adjusted = offsets.to_vec();
        for (id, change) in [
            (
                self.upper,
                upper_rotation.conjugate() * upper_turn * upper_rotation,
            ),
            (
                self.lower,
                lower_rotation.conjugate() * upper_turn.conjugate() * lower_turn * lower_rotation,
            ),
        ] {
            let radians = offsets[id] * (std::f32::consts::PI / 180.0);
            let requested = Quat::from_euler(EulerRot::XYZ, radians.x, radians.y, radians.z);
            let (x, y, z) = (requested * change).normalize().to_euler(EulerRot::XYZ);
            adjusted[id] = Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
        }
        Some(adjusted)
    }
}

pub(super) fn marked_patch(
    rest: &[Vec3],
    faces: &[Option<[usize; 3]>],
    marks: &[SurfacePoint],
) -> (Vec<[usize; 3]>, usize) {
    let mut links = vec![Vec::new(); rest.len()];
    for &[a, b, c] in faces.iter().flatten() {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            links[a].push(b);
            links[b].push(a);
        }
    }
    let mut distance = vec![f32::INFINITY; rest.len()];
    let mut seeded = vec![false; faces.len()];
    let mut queue = BinaryHeap::new();
    let mut count = 0;
    for &mark in marks {
        // Each imported triangle has three render triangles around its centroid.
        let index = mark.triangle / 3;
        let Some(Some(ids)) = faces.get(index) else {
            continue;
        };
        seeded[index] = true;
        count += 1;
        let [a, b, c] = ids.map(|id| rest[id]);
        let edge = mark.triangle % 3;
        let point = mark.position([
            rest[ids[edge]],
            rest[ids[(edge + 1) % 3]],
            (a + b + c) / 3.0,
        ]);
        for &id in ids {
            let length = point.distance(rest[id]);
            if length < distance[id] && length <= MARK_REACH {
                distance[id] = length;
                queue.push(Reverse((length.to_bits(), id)));
            }
        }
    }
    while let Some(Reverse((bits, a))) = queue.pop() {
        let length = f32::from_bits(bits);
        if length > distance[a] {
            continue;
        }
        for &b in &links[a] {
            let next = length + rest[a].distance(rest[b]);
            if next <= MARK_REACH && next < distance[b] {
                distance[b] = next;
                queue.push(Reverse((next.to_bits(), b)));
            }
        }
    }
    let patch = faces
        .iter()
        .zip(seeded)
        .filter_map(|(&face, seed)| {
            face.filter(|ids| seed || ids.iter().all(|&id| distance[id] <= MARK_REACH))
        })
        .collect();
    (patch, count)
}

struct Boundary {
    origin: Vec3,
    axes: [Vec3; 3],
    cells: HashMap<IVec2, Vec<usize>>,
    faces: Vec<([Vec3; 3], Vec3)>,
}

impl Boundary {
    fn new(patch: &[[usize; 3]], positions: &[Vec3], origin: Vec3, axes: [Vec3; 3]) -> Self {
        let mut boundary = Self {
            origin,
            axes,
            cells: HashMap::new(),
            faces: Vec::new(),
        };
        for ids in patch {
            let [a, b, c] = ids.map(|id| positions[id]);
            let normal = (b - a).cross(c - a).normalize_or_zero();
            if normal.dot(axes[2]) <= 0.12 {
                continue;
            }
            let face = [a, b, c].map(|p| boundary.project(p));
            let [a, b, c] = face;
            let min = cell(a.min(b).min(c).truncate());
            let max = cell(a.max(b).max(c).truncate());
            let index = boundary.faces.len();
            boundary.faces.push((face, normal));
            for x in min.x..=max.x {
                for y in min.y..=max.y {
                    boundary
                        .cells
                        .entry(IVec2::new(x, y))
                        .or_default()
                        .push(index);
                }
            }
        }
        boundary
    }

    fn project(&self, point: Vec3) -> Vec3 {
        let relative = point - self.origin;
        Vec3::from_array(self.axes.map(|axis| relative.dot(axis)))
    }

    fn penetration(&self, point: Vec3) -> Option<(f32, Vec3)> {
        let p = self.project(point);
        let candidates = self.cells.get(&cell(p.truncate()))?;
        candidates
            .iter()
            .filter_map(|&index| {
                let ([a, b, c], normal) = self.faces[index];
                let u = (b - a).truncate();
                let v = (c - a).truncate();
                let d = (p - a).truncate();
                let det = u.perp_dot(v);
                if det.abs() <= 1e-10 {
                    return None;
                }
                let s = d.perp_dot(v) / det;
                let t = u.perp_dot(d) / det;
                if s < -1e-5 || t < -1e-5 || s + t > 1.0 + 1e-5 {
                    return None;
                }
                let gap = a.z + s * (b.z - a.z) + t * (c.z - a.z) - p.z;
                (gap > 0.0 && gap < 0.65).then_some((gap * normal.dot(self.axes[2]), normal))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
    }
}

fn cell(p: Vec2) -> IVec2 {
    (p / CELL).floor().as_ivec2()
}
