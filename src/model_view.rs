use crate::{
    body_mesh::BodyMesh, camera::Camera, data::{closest_on_face, Surface}, imported_rig::ImportedRig, render,
};
use eframe::{egui, egui_wgpu::RenderState};
use glam::{Vec2, Vec3};
use std::path::Path;

pub(crate) mod audit;
mod anatomy;
mod anatomy_graph;
mod anatomy_landmarks;
mod anatomy_project;
mod bone_edit;
mod contact_search;
mod forearm_stop;
mod marker_contact;
#[cfg(test)]
mod forearm_stop_audit;
#[cfg(test)]
mod shoulder_fold_validation;
mod skeleton_display;
mod workspace;
use workspace::{Layout, Workspace};

fn arm_joints(rig: &ImportedRig) -> [Option<usize>; 4] {
    use crate::motion::JointRole::*;
    let roles = rig.retarget();
    [LeftUpperArm, LeftForearm, RightUpperArm, RightForearm].map(|r| roles.joints[r as usize])
}

struct SkinLayer {
    normals: crate::dynamic_normals::DynamicNormals,
    joints: crate::imported_rig::Retarget,
    zones: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Default)]
enum TouchTool {
    Driver,
    #[default]
    Camera,
    Pinch,
    Press,
}

struct Contact {
    sim: crate::physics::Simulation,
    grab: Option<crate::physics::Grab>,
    origin: Vec3,
    plane_normal: Vec3,
    active: bool,
    accumulator: f32,
}

impl Contact {
    fn advance(&mut self, dt: f32) {
        self.accumulator += dt.clamp(0.0, 0.033);
        while self.accumulator >= crate::physics::STEP {
            self.sim.step(self.grab.as_ref());
            self.accumulator -= crate::physics::STEP;
        }
        if self.grab.is_none() && self.sim.is_settled() {
            self.sim.reset();
            self.active = false;
            self.accumulator = 0.0;
        }
    }
}

fn edges_cross_face(edge_face: [Vec3; 3], face: [Vec3; 3]) -> bool {
    let [a, b, c] = face;
    (0..3).any(|i| {
        let start = edge_face[i];
        let edge = edge_face[(i + 1) % 3] - start;
        let length = edge.length();
        length > 1e-6
            && crate::physics::ray_triangle(start, edge / length, a, b, c)
                .is_some_and(|(t, _)| t > 1e-5 && t < length - 1e-5)
    })
}
fn edge_face_depth(edges: [Vec3; 3], face: [Vec3; 3]) -> f32 {
    let [a, b, c] = face;
    let Some(outward) = (b - a).cross(c - a).try_normalize() else {
        return 0.0;
    };
    let mut depth = 0.0_f32;
    for i in 0..3 {
        let p = edges[i];
        let q = edges[(i + 1) % 3];
        let signed = [(p - a).dot(outward), (q - a).dot(outward)];
        if signed[0].min(signed[1]) >= 0.0 || signed[0].max(signed[1]) <= 0.0 {
            continue;
        }
        let edge = q - p;
        let length = edge.length();
        if length > 1e-6
            && crate::physics::ray_triangle(p, edge / length, a, b, c)
                .is_some_and(|(t, _)| t > 1e-5 && t < length - 1e-5)
        {
            depth = depth.max(-signed[0].min(signed[1]));
        }
    }
    depth
}

fn separation_axis(limb: [Vec3; 3], chest: [Vec3; 3]) -> Option<(Vec3, f32)> {
    let normal = |[a, b, c]: [Vec3; 3]| (b - a).cross(c - a).try_normalize();
    let arm_out = normal(limb)?;
    let chest_in = -normal(chest)?;
    // KTF-INVARIANT KTF-001: use wound surface normals to choose the exit side.
    // An unsigned minimum translation can push the arm through the chest.
    let direction = (arm_out + chest_in).try_normalize().unwrap_or(chest_in);
    [chest_in, arm_out, direction]
        .into_iter()
        .filter(|axis| axis.dot(direction) > 0.0)
        .map(|axis| {
            let origin = chest[0];
            let arm_front = limb
                .map(|p| (p - origin).dot(axis))
                .into_iter()
                .fold(f32::NEG_INFINITY, f32::max);
            let chest_back = chest
                .map(|p| (p - origin).dot(axis))
                .into_iter()
                .fold(f32::INFINITY, f32::min);
            (axis, (arm_front - chest_back).max(0.0))
        })
        .filter(|(_, depth)| depth.is_finite())
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
}

#[derive(Clone, Copy, Default)]
struct ContactQuality {
    crossings: usize,
    overlap: f32,
    signed_depth: f32,
    surface_gap: Option<f32>,
    strain_excess: f32,
}

impl ContactQuality {
    fn key(self) -> (bool, u32, u32, usize) {
        // KTF-DESIGN KTF-001: rank residuals at a fixed spatial resolution.
        // Quantization avoids treating numerical noise as continued progress.
        (
            self.crossings != 0,
            (self.overlap * 10000.0).ceil() as u32,
            (self.strain_excess * 10000.0).ceil() as u32,
            self.crossings,
        )
    }
}

#[derive(Default)]
struct ContactTargets {
    previous: Vec<Vec3>,
    incoming: Vec<Vec3>,
    swept: Vec<Vec3>,
    resume_from_recovery: bool,
}

pub(crate) struct BodyContact {
    search: Option<contact_search::ContactSearch>,
    chest_pressure: f32,
    repulsion: f32,

    chest_faces: Vec<[usize; 3]>,
    contact_edges: Vec<[usize; 2]>,
    ipc: std::cell::RefCell<Option<crate::ipc_contact::SceneBackend>>,
    published: Vec<Vec3>,
    ipc_status: std::cell::RefCell<String>,
    contact_mobility: Vec<f32>,
    previous_surface: std::cell::RefCell<Vec<Vec3>>,
    contact_targets: std::cell::RefCell<ContactTargets>,
    fallback_iterations: std::cell::Cell<usize>,
    previous_surface_valid: std::cell::Cell<bool>,
    contact_quality: std::cell::Cell<ContactQuality>,
    contact_neighbors: Vec<Vec<(usize, f32)>>,
    relax_chest: bool,
    chest_edges: Vec<Vec<(usize, f32)>>,
    chest: Vec<(usize, f32)>,
    neighbors: Vec<Vec<usize>>,
    triangles: Vec<[usize; 3]>,
    limb_neighbors: Vec<Vec<usize>>,
    receivers: Vec<(usize, f32)>,
}

impl BodyContact {
    pub(crate) fn new(rig: &ImportedRig, surface: &Surface) -> Self {
        let (leg, soft) = rig.body_contact_groups(&surface.rest);
        let triangles = surface
            .faces()
            .filter(|f| f.len() == 3 && f.iter().all(|&i| leg[i]))
            .map(|f| [f[0], f[1], f[2]])
            .collect();
        let mut neighbors = vec![Vec::new(); surface.rest.len()];
        let mut limb_neighbors = vec![Vec::new(); surface.rest.len()];
        for face in surface.faces() {
            for (a, b) in face.iter().zip(face.iter().cycle().skip(1)) {
                if leg[*a] && leg[*b] {
                    limb_neighbors[*a].push(*b);
                    limb_neighbors[*b].push(*a);
                }
                if soft[*a] > 0.01 && soft[*b] > 0.01 {
                    neighbors[*a].push(*b);
                    neighbors[*b].push(*a);
                }
            }
        }
        for n in neighbors.iter_mut().chain(&mut limb_neighbors) {
            n.sort_unstable();
            n.dedup();
        }
        let receivers: Vec<(usize, f32)> = soft
            .into_iter()
            .enumerate()
            .filter(|(_, w)| *w > 0.01)
            .collect();
        let mut chest = rig.chest_side_weights(&surface.rest);
        for ((_, weight), smoothed) in chest
            .iter_mut()
            .zip(ChestGravity::new(rig, surface).weights)
        {
            *weight = smoothed;
        }
        let mut chest_edges = vec![Vec::new(); surface.rest.len()];
        let polygons = if rig.appearance.author_faces.is_empty() {
            &surface.body_faces
        } else {
            &rig.appearance.author_faces
        };
        for face in polygons {
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                let length = surface.rest[a].distance(surface.rest[b]);
                if length > 1e-6 && (chest[a].1 > 0.0 || chest[b].1 > 0.0) {
                    chest_edges[a].push((b, length));
                    chest_edges[b].push((a, length));
                }
            }
        }
        for edges in &mut chest_edges {
            edges.sort_unstable_by_key(|&(j, _)| j);
            edges.dedup_by_key(|edge| edge.0);
        }
        let chest_faces = surface
            .body_faces
            .iter()
            .filter(|face| {
                face.len() == 3
                    && face.iter().all(|&i| !leg[i])
                    && face.iter().any(|&i| chest[i].1 > 0.04)
            })
            .map(|face| [face[0], face[1], face[2]])
            .collect();
        let mut contact_edges = std::collections::BTreeSet::new();
        for face in surface.faces() {
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                if a != b && (leg[a] || leg[b] || chest[a].1 > 0.0 || chest[b].1 > 0.0) {
                    contact_edges.insert([a.min(b), a.max(b)]);
                }
            }
        }
        // KTF-PERF KTF-018: rest-edge weights are shared by all contact iterations.
        let contact_neighbors = neighbors
            .iter()
            .zip(&limb_neighbors)
            .zip(&chest)
            .enumerate()
            .map(|(i, ((soft, limb), &(_, weight)))| {
                let adjacency = if weight > 0.0 { soft } else { limb };
                adjacency
                    .iter()
                    .map(|&j| {
                        let weight = surface.rest[i].distance(surface.rest[j]).max(0.008).recip();
                        (j, weight)
                    })
                    .collect()
            })
            .collect();
        let mut contact_mobility: Vec<_> = leg
            .iter()
            .map(|&limb| if limb { 0.34 } else { 0.12 })
            .collect();
        for &(i, soft) in &receivers {
            contact_mobility[i] = 0.12 + 0.88 * soft.clamp(0.0, 1.0);
        }
        Self {
            search: None,
            chest_pressure: 1.0,
            repulsion: 0.2,

            chest_faces,
            contact_edges: contact_edges.into_iter().collect(),
            ipc: Default::default(),
            published: Vec::new(),
            ipc_status: Default::default(),
            contact_mobility,
            previous_surface: Default::default(),
            contact_targets: Default::default(),
            fallback_iterations: Default::default(),
            previous_surface_valid: Default::default(),
            contact_quality: std::cell::Cell::new(ContactQuality::default()),
            contact_neighbors,
            relax_chest: true,
            chest_edges,
            chest,
            neighbors,
            triangles,
            limb_neighbors,
            receivers,
        }
    }

    fn apply(&self, surface: &Surface, points: &mut [Vec3]) {
        use std::collections::HashMap;
        if self.triangles.is_empty() || self.receivers.is_empty() {
            return;
        }
        #[cfg(test)]
        let pair_search = crate::contact_profile::stage("pressure_pairs");
        const CELL: f32 = 0.12;
        const LIMIT: f32 = 0.085;
        let key = |p: Vec3| (p / CELL).floor().as_ivec3();
        let mut cells: HashMap<_, Vec<usize>> = HashMap::new();
        for (i, &t) in self.triangles.iter().enumerate() {
            let [a, b, c] = t.map(|v| points[v]);
            let lo = key(a.min(b).min(c));
            let hi = key(a.max(b).max(c));
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        cells.entry((x, y, z)).or_default().push(i);
                    }
                }
            }
        }
        let mut normals = vec![Vec3::ZERO; points.len()];
        surface.normals(points, &mut normals);
        let mut depths = vec![0.0; points.len()];
        let mut chest_directions: Vec<_> = normals.iter().map(|&n| -n).collect();
        let mut limb_push = vec![Vec3::ZERO; points.len()];
        let mut limb_weight = vec![0.0; points.len()];
        for &(i, soft) in &self.receivers {
            let p = points[i];
            let dir = -normals[i];
            let search = 0.65;
            let end = p + dir * search;
            const MARGIN: f32 = 0.024;
            let pad = Vec3::splat(MARGIN);
            let near_lo = key(p - pad);
            let near_hi = key(p + pad);
            let lo = key(p.min(end)).min(near_lo);
            let hi = key(p.max(end)).max(near_hi);
            let mut closest = MARGIN;
            let mut shallow = 0.0_f32;
            let mut nearest = search;
            let mut exiting = false;
            let mut near_contact = None;
            let mut deep_contact = None;
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        if let Some(ids) = cells.get(&(x, y, z)) {
                            for &id in ids {
                                let tri = self.triangles[id];
                                let [a, b, c] = tri.map(|v| points[v]);
                                if self.chest[i].1 > 0.0
                                    && x >= near_lo.x
                                    && x <= near_hi.x
                                    && y >= near_lo.y
                                    && y <= near_hi.y
                                    && z >= near_lo.z
                                    && z <= near_hi.z
                                {
                                    let n = (b - a).cross(c - a).normalize_or_zero();
                                    if n.dot(dir) > 0.05
                                        && tri.iter().all(|&v| {
                                            surface.rest[i].distance_squared(surface.rest[v])
                                                > 0.08_f32.powi(2)
                                        })
                                    {
                                        let q = closest_on_face(p, a, b, c, n);
                                        let delta = p - q;
                                        let gap = delta.length();
                                        if gap < closest {
                                            closest = gap;
                                            let signed =
                                                if delta.dot(n) < 0.0 { -gap } else { gap };
                                            // A narrow skin contact band is independent of the final separation pass.
                                            shallow = (0.004 - signed).max(0.0);
                                            near_contact = Some((tri, q, n));
                                        }
                                    }
                                }
                                if let Some((d, weights)) =
                                    crate::physics::ray_triangle(p, dir, a, b, c)
                                {
                                    let [ra, rb, rc] = tri.map(|v| surface.rest[v]);
                                    let rest_delta = surface.rest[i]
                                        - (ra * weights.x + rb * weights.y + rc * weights.z);
                                    if rest_delta.length() < d + 0.08 {
                                        continue;
                                    }
                                    if d < nearest {
                                        nearest = d;
                                        exiting = (b - a).cross(c - a).dot(dir) > 0.0;
                                        deep_contact = Some((tri, weights));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let depth = shallow.max(if exiting { nearest } else { 0.0 }).min(LIMIT) * soft;
            let weight = self.chest[i].1;
            let influence = (weight * 4.0).clamp(0.0, 1.0);
            let depth = depth * (1.0 + influence * (self.chest_pressure - 1.0));
            depths[i] = depth;

            let hit = if exiting && nearest > shallow {
                deep_contact.map(|(tri, bary)| (tri, bary, dir))
            } else {
                near_contact.map(|(tri, q, n)| {
                    let [a, b, c] = tri.map(|v| points[v]);
                    let axis = (dir + n).normalize_or(dir);
                    let area = (b - a).cross(c - a).dot(n).max(1e-10);
                    let bary = Vec3::new(
                        (b - q).cross(c - q).dot(n),
                        (c - q).cross(a - q).dot(n),
                        (a - q).cross(b - q).dot(n),
                    ) / area;
                    (tri, bary.max(Vec3::ZERO), axis)
                })
            };
            if let Some((tri, bary, axis)) = hit.filter(|_| depth > 0.0 && influence > 0.0) {
                let arm_mobility = tri
                    .into_iter()
                    .zip(bary.to_array())
                    .map(|(vertex, weight)| self.contact_mobility[vertex] * weight * weight)
                    .sum::<f32>()
                    * influence;
                let arm_depth = depth * arm_mobility / (arm_mobility + self.contact_mobility[i]);
                depths[i] -= arm_depth;
                chest_directions[i] = dir.lerp(axis, influence).normalize_or(dir);
                for (v, w) in tri.into_iter().zip(bary.to_array()) {
                    limb_push[v] -= axis * (arm_depth * w);
                    limb_weight[v] += w;
                }
            }
        }
        #[cfg(test)]
        drop(pair_search);
        if !depths.iter().any(|&d| d > 0.0) {
            return;
        }
        #[cfg(test)]
        let _pressure = crate::contact_profile::stage("pressure_deform");
        let reference = (self.relax_chest
            && self
                .receivers
                .iter()
                .any(|&(i, _)| self.chest[i].1 > 0.0 && depths[i] > 0.0))
        .then(|| points.to_vec());
        let contact_depth = depths.clone();
        let mut next = depths.clone();
        for _ in 0..5 {
            for &(i, _) in &self.receivers {
                let mut sum = 0.0;
                let mut total = 0.0;
                for &j in &self.neighbors[i] {
                    let w = normals[i].dot(normals[j]).max(0.0).powi(2)
                        / surface.rest[i].distance(surface.rest[j]).max(0.008);
                    sum += w * depths[j];
                    total += w;
                }
                if total > 0.0 {
                    next[i] = 0.45 * depths[i] + 0.55 * sum / total;
                }
            }
            std::mem::swap(&mut depths, &mut next);
        }
        // First-order displaced volume on the posed surface, kept separate for each breast.
        let mut area = vec![0.0; points.len()];
        for face in surface.faces() {
            for edge in face[1..].windows(2) {
                let [a, b, c] = [face[0], edge[0], edge[1]];
                let share = (points[b] - points[a])
                    .cross(points[c] - points[a])
                    .length()
                    / 6.0;
                for j in [a, b, c] {
                    area[j] += share;
                }
            }
        }
        let mut displaced = [0.0; 2];
        let mut capacity = [0.0; 2];
        let mut lifts = Vec::new();
        let mut free_area = [0.0; 2];
        for &(i, _) in &self.receivers {
            let (side, w) = self.chest[i];
            if w <= 0.0 {
                continue;
            }
            displaced[side] += area[i] * depths[i] * w;
            // Fade over the footprint rather than switching expansion abruptly at its border.
            let t = (contact_depth[i].max(depths[i]) / 0.012).clamp(0.0, 1.0);
            let free = w * (1.0 - t * t * (3.0 - 2.0 * t));
            let up = normals[i].y.max(0.0);
            let shape = free * up;
            capacity[side] += area[i] * shape * up;
            free_area[side] += area[i] * free;
            lifts.push((i, side, shape, free));
        }
        // Share one displacement budget between lift and outward expansion.
        for (i, side, shape, free) in lifts {
            let height = (0.55 * displaced[side] / capacity[side].max(1e-7)).min(LIMIT);
            let outward = (0.45 * displaced[side] / free_area[side].max(1e-7)).min(LIMIT);
            points[i] += normals[i] * (free * outward);
            points[i].y += shape * height;
        }
        let target: Vec<_> = chest_directions
            .iter()
            .zip(&depths)
            .map(|(&axis, &depth)| axis * depth)
            .collect();
        let mut displacement = target.clone();
        let mut next = displacement.clone();
        for _ in 0..4 {
            for &(i, _) in &self.receivers {
                let (side, weight) = self.chest[i];
                if weight <= 0.0 {
                    continue;
                }
                let (sum, total) = self.neighbors[i]
                    .iter()
                    .filter(|&&j| self.chest[j].0 == side)
                    .fold((Vec3::ZERO, 0.0), |(sum, total), &j| {
                        let w = 0.022 / surface.rest[i].distance(surface.rest[j]).max(0.008);
                        (sum + displacement[j] * w, total + w)
                    });
                next[i] = (target[i] + sum) / (1.0 + total);
            }
            std::mem::swap(&mut displacement, &mut next);
        }
        for &(i, _) in &self.receivers {
            let w = (self.chest[i].1 * 4.0).clamp(0.0, 1.0);
            points[i] += target[i].lerp(displacement[i], w);
        }
        if limb_weight.iter().any(|&w| w > 0.0) {
            for (push, &w) in limb_push.iter_mut().zip(&limb_weight) {
                *push /= w.max(1e-6);
            }
            let target = limb_push.clone();
            let mut next = limb_push.clone();
            // Minimize the change in displacement along skin edges, keeping a
            // soft anchor to both the contact target and the posed arm.
            for _ in 0..6 {
                for (i, edges) in self
                    .limb_neighbors
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !e.is_empty())
                {
                    let (sum, total) = edges.iter().fold((Vec3::ZERO, 0.0), |(sum, total), &j| {
                        let w = 0.018 / surface.rest[i].distance(surface.rest[j]).max(0.008);
                        (sum + limb_push[j] * w, total + w)
                    });
                    let anchor = if limb_weight[i] > 0.0 { 2.0 } else { 0.55 };
                    next[i] = (sum + target[i] * anchor) / (total + anchor);
                }
                std::mem::swap(&mut limb_push, &mut next);
            }
            for (p, d) in points.iter_mut().zip(limb_push) {
                *p += d;
            }
        }
        if let Some(reference) = reference {
            self.redistribute_chest(&reference, &normals, &contact_depth, points);
        }
    }

    #[cfg(test)]
    fn crosses_chest(&self, surface: &Surface, points: &[Vec3]) -> bool {
        self.crossings(surface, points, |_, _| true)
    }

    fn crossings(
        &self,
        surface: &Surface,
        points: &[Vec3],
        mut visit: impl FnMut([usize; 3], [usize; 3]) -> bool,
    ) -> bool {
        #[cfg(test)]
        let _pairs = crate::contact_profile::stage("crossing_pairs");
        use std::collections::HashMap;
        if self.chest_faces.is_empty() {
            return false;
        }
        let cell = |p: Vec3| (p / 0.10).floor().as_ivec3();
        let mut cells = HashMap::<_, Vec<usize>>::new();
        let search = self.search.as_ref().and_then(|hint| {
            hint.prepare(&self.chest_faces, points).map(|prepared| (hint, prepared))
        });
        for (index, &tri) in self.chest_faces.iter().enumerate() {
            let bounds = search.as_ref().map_or_else(
                || contact_search::Bounds::triangle(tri.map(|v| points[v])),
                |(_, prepared)| prepared.bounds[index],
            );
            let (lo, hi) = (cell(bounds.min), cell(bounds.max));
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        cells.entry((x, y, z)).or_default().push(index);
                    }
                }
            }
        }
        let mut visited = vec![usize::MAX; self.chest_faces.len()];
        for (limb_index, &limb) in self.triangles.iter().enumerate() {
            let a = limb.map(|v| points[v]);
            let bounds = contact_search::Bounds::triangle(a);
            let (lo, hi) = (cell(bounds.min), cell(bounds.max));
            let filtered = search.as_ref().filter(|_| a.iter().all(|point| point.is_finite()))
                .map(|(hint, prepared)| {
                    let padded = bounds.padded(prepared.face_pad);
                    (hint, prepared, padded, padded.overlaps(prepared.marked))
                });
            let rest_center = limb.map(|v| surface.rest[v]).into_iter().sum::<Vec3>() / 3.0;
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let Some(candidates) = cells.get(&(x, y, z)) else {
                            continue;
                        };
                        for &index in candidates {
                            if visited[index] == limb_index {
                                continue;
                            }
                            visited[index] = limb_index;
                            let chest = self.chest_faces[index];
                            let other = if let Some((hint, prepared, bounds, reaches_region)) = filtered {
                                // Keep the original cell visitation and pair order. The
                                // mark-derived region prunes only its own faces, and
                                // every face outside is still checked by its actual bounds.
                                if hint.rejects(index, reaches_region) || !bounds.overlaps(prepared.bounds[index]) {
                                    continue;
                                }
                                hint.rest_centers[index]
                            } else {
                                chest.map(|v| surface.rest[v]).into_iter().sum::<Vec3>() / 3.0
                            };
                            // KTF-BUG KTF-001: rest proximity alone does not imply adjacency.
                            if other.distance_squared(rest_center) < 0.055_f32.powi(2)
                                && limb.iter().any(|&a| {
                                    chest.iter().any(|&b| {
                                        a == b
                                            || self
                                                .contact_edges
                                                .binary_search(&[a.min(b), a.max(b)])
                                                .is_ok()
                                    })
                                })
                            {
                                continue;
                            }
                            let b = chest.map(|v| points[v]);
                            if (edges_cross_face(a, b) || edges_cross_face(b, a))
                                && visit(limb, chest)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }
    fn contact_quality(&self, surface: &Surface, base: &[Vec3], points: &[Vec3]) -> ContactQuality {
        let mut quality = ContactQuality::default();
        self.crossings(surface, points, |limb, chest| {
            let arm = limb.map(|i| points[i]);
            let chest_points = chest.map(|i| points[i]);
            quality.signed_depth = quality
                .signed_depth
                .max(edge_face_depth(arm, chest_points))
                .max(edge_face_depth(chest_points, arm));
            quality.crossings += 1;
            if let Some((_, overlap)) =
                separation_axis(limb.map(|i| points[i]), chest.map(|i| points[i]))
            {
                quality.overlap = quality.overlap.max(overlap);
            }
            false
        });
        for &[a, b] in &self.contact_edges {
            let limit = base[a].distance(base[b]) * 1.45 + 0.001;
            quality.strain_excess = quality
                .strain_excess
                .max(points[a].distance(points[b]) - limit);
        }
        quality
    }

    fn ipc_geometry<'a>(&'a self, surface: &'a Surface) -> crate::ipc_contact::ContactGeometry<'a> {
        crate::ipc_contact::ContactGeometry {
            rest: &surface.rest, links: &self.contact_edges, mobility: &self.contact_mobility,
            chest: &self.chest_faces, limb: &self.triangles,
            shell: &surface.body_faces,
        }
    }

    fn advance_ipc(&self, surface: &Surface, points: &mut [Vec3]) {
        if self.chest_faces.is_empty() || self.triangles.is_empty() {
            return;
        }
        let mut state = self.ipc.borrow_mut();
        let result = (|| {
            if state.is_none() {
                *state = Some(crate::ipc_contact::SceneBackend::start(self.ipc_geometry(surface))?);
            }
            state.as_mut().expect("initialized IPC").advance(points)
        })();
        if let Some(worker) = state.as_ref() {
            points.copy_from_slice(&worker.last);
        } else {
            points.copy_from_slice(&surface.rest);
        }
        *self.ipc_status.borrow_mut() = result.unwrap_or_else(|err| format!("IPC · {err}"));
    }

    pub(crate) fn advance_imported(
        &self,
        surface: &Surface,
        points: &mut [Vec3],
        enabled: bool,
    ) -> usize {
        if crate::ipc_contact::enabled() {
            self.advance_ipc(surface, points);
            return 0;
        }
        let mut previous = self.previous_surface.borrow_mut();
        let mut targets = self.contact_targets.borrow_mut();
        let ContactTargets {
            previous: prior_target,
            incoming: target,
            swept: projected_target,
            resume_from_recovery,
        } = &mut *targets;
        let target_changed = prior_target.as_slice() != points;
        let contact_enabled = enabled && self.repulsion > 0.0;
        if target_changed {
            target.clear();
            target.extend_from_slice(points);
        }
        if target_changed || !contact_enabled {
            projected_target.clear();
        }
        let resume = (target_changed || !contact_enabled)
            && std::mem::take(resume_from_recovery);
        self.contact_quality.set(ContactQuality::default());
        self.fallback_iterations.set(0);
        let mut hits = 0;
        if contact_enabled {
            // KTF-BUG-CCD-HISTORY: the published surface can differ from an
            // unchanged pressure target. That correction is not new motion.
            // Re-evaluate discrete contact even when CCD has no new motion.
            let admissible = self.previous_surface_valid.get();
            let sweep = admissible && target_changed;
            // A newly accepted recovery has a different correction from the
            // rejected sweep. Resume from that surface with real input motion
            // first; the legacy sweep can still handle an unresolved retry.
            let mut relative = None;
            if sweep && resume {
                relative = self.try_target_motion(
                    surface, &previous, prior_target, target, projected_target, points,
                );
            }
            if let Some(recovered_hits) = relative {
                hits = recovered_hits;
                #[cfg(test)]
                crate::contact_profile::snapshot(
                    "sweep",
                    if projected_target.is_empty() { target } else { projected_target },
                );
            } else {
                if sweep {
                    hits = self.sweep_contact(&previous, points);
                    if target.as_slice() != points {
                        projected_target.extend_from_slice(points);
                    }
                } else if admissible && !target_changed && !projected_target.is_empty() {
                    // A genuine sweep can stop a crossing even when both endpoint
                    // meshes are clear. Keep only the projection on this input;
                    // the fresh tissue recovery below still runs independently.
                    points.copy_from_slice(projected_target);
                }
                let swept = sweep && !projected_target.is_empty();
                #[cfg(test)]
                crate::contact_profile::snapshot("sweep", points);
                if self.crossings(surface, points, |_, _| true) {
                    self.separate_chest(surface, points);
                    if swept && !resume && self.contact_quality.get().crossings != 0 {
                        if let Some(recovered_hits) = self.try_target_motion(
                            surface, &previous, prior_target, target, projected_target, points,
                        ) {
                            hits = recovered_hits;
                            *resume_from_recovery = true;
                        }
                    }
                }
            }
        }
        let valid = if contact_enabled {
            self.contact_quality.get().crossings == 0
        } else {
            !self.crossings(surface, points, |_, _| true)
        };
        self.previous_surface_valid.set(valid);
        if !valid {
            projected_target.clear();
        }
        previous.clear();
        previous.extend_from_slice(points);
        if target_changed {
            std::mem::swap(prior_target, target);
        }
        hits
    }

    fn sweep_contact(&self, from: &[Vec3], to: &mut [Vec3]) -> usize {
        crate::tissue_solver::solve_imported_sweep(
            from,
            to,
            &self.chest_faces,
            &self.triangles,
            &self.contact_edges,
            &self.contact_mobility,
        )
    }

    fn try_target_motion(
        &self,
        surface: &Surface,
        previous: &[Vec3],
        prior_target: &[Vec3],
        target: &[Vec3],
        projected_target: &mut Vec<Vec3>,
        points: &mut [Vec3],
    ) -> Option<usize> {
        if prior_target.len() != target.len() || previous.len() != target.len() {
            return None;
        }
        #[cfg(test)]
        let _retry = crate::contact_profile::stage("ccd_retry");
        // Sweep only the new material displacement from the same admissible
        // start. Remove the prior recovery displacement before the discrete
        // pass so that pressure and relaxation still use the fresh target.
        let motion = || {
            (0..target.len()).map(|i| previous[i] + (target[i] - prior_target[i]))
        };
        let mut alternate: Vec<_> = motion().collect();
        let hits = self.sweep_contact(previous, &mut alternate);
        for ((point, requested), uncorrected) in alternate.iter_mut().zip(target).zip(motion()) {
            *point = *requested + (*point - uncorrected);
        }
        projected_target.clear();
        if alternate != target {
            projected_target.extend_from_slice(&alternate);
        }
        let original_quality = self.contact_quality.get();
        self.contact_quality.set(ContactQuality::default());
        if self.crossings(surface, &alternate, |_, _| true) {
            self.separate_chest(surface, &mut alternate);
        }
        if self.contact_quality.get().crossings == 0 {
            points.copy_from_slice(&alternate);
            return Some(hits);
        }
        projected_target.clear();
        self.contact_quality.set(original_quality);
        None
    }

    fn separate_chest(&self, surface: &Surface, points: &mut [Vec3]) {
        #[cfg(test)]
        let _fallback = crate::contact_profile::stage("recovery_total");
        self.contact_quality.set(ContactQuality::default());
        if self.repulsion == 0.0 {
            return;
        }
        let original = points.to_vec();
        crate::tissue_solver::solve_imported_contact(
            &surface.rest,
            points,
            &self.chest_faces,
            &self.triangles,
            self.repulsion,
        );
        self.separate_remaining_intersections(surface, &original, points, 64);
        if self.crossings(surface, points, |_, _| true) {
            let mut retry = original.clone();
            self.separate_remaining_intersections(surface, &original, &mut retry, 128);
            if self.contact_quality(surface, &original, &retry).key()
                < self.contact_quality(surface, &original, points).key()
            {
                points.copy_from_slice(&retry);
            }
        }
        let quality = self.contact_quality(surface, &original, points);

        // Keep the closest tested pose on the separated side of first contact.
        if points != original && quality.crossings == 0 {
            self.smooth_contact(surface, &original, points);
            let solved = points.to_vec();
            let mut trial = original.clone();
            let mut lo = 0.0;
            let mut hi = 1.0;
            if self.crossings(surface, &original, |_, _| true) {
                for _ in 0..10 {
                    let blend = (lo + hi) * 0.5;
                    for ((p, a), b) in trial.iter_mut().zip(&original).zip(&solved) {
                        *p = a.lerp(*b, blend);
                    }
                    if self.crossings(surface, &trial, |_, _| true) {
                        lo = blend;
                    } else {
                        hi = blend;
                        points.copy_from_slice(&trial);
                    }
                }
            }
        }
        let mut final_quality = if quality.crossings == 0 {
            self.contact_quality(surface, &original, points)
        } else {
            quality
        };
        // A transverse triangle intersection has zero surface distance. For
        // separated surfaces measure the local gap only within the query band.
        final_quality.surface_gap = if final_quality.crossings > 0 {
            Some(0.0)
        } else {
            crate::tissue_solver::imported_contact_gap(
                &surface.rest,
                points,
                &self.chest_faces,
                &self.triangles,
            )
        };
        self.contact_quality.set(final_quality);
    }

    fn separate_remaining_intersections(
        &self,
        surface: &Surface,
        support: &[Vec3],
        points: &mut [Vec3],
        iterations: usize,
    ) {
        let base = points.to_vec();
        let mut correction = vec![Vec3::ZERO; points.len()];
        let mut active = vec![false; points.len()];
        let mut touched = false;
        let mut best_quality = None;
        let mut stalled = 0;
        let mut best = base.clone();
        let limits: Vec<_> = self
            .contact_edges
            .iter()
            .map(|&[a, b]| {
                support[a]
                    .distance(support[b])
                    .max(surface.rest[a].distance(surface.rest[b]))
                    * 1.45
                    + 0.001
            })
            .collect();
        let mut spread = correction.clone();
        let mut next = correction.clone();
        for _ in 0..iterations {
            self.fallback_iterations
                .set(self.fallback_iterations.get() + 1);
            correction.fill(Vec3::ZERO);
            active.fill(false);
            let mut quality = ContactQuality::default();
            self.crossings(surface, points, |limb, chest| {
                quality.crossings += 1;
                let Some((axis, overlap)) =
                    separation_axis(limb.map(|i| points[i]), chest.map(|i| points[i]))
                else {
                    return false;
                };
                quality.overlap = quality.overlap.max(overlap);
                let depth = overlap.min(0.045 * self.repulsion);
                // Effective inverse mass of a uniform translation of each face.
                let mass = |face: [usize; 3]| {
                    face.map(|i| self.contact_mobility[i])
                        .into_iter()
                        .sum::<f32>()
                };
                let chest_mass = mass(chest);
                let limb_mass = mass(limb);
                for (face, delta) in [
                    (
                        chest,
                        axis * (depth * chest_mass / (chest_mass + limb_mass)),
                    ),
                    (limb, -axis * (depth * limb_mass / (chest_mass + limb_mass))),
                ] {
                    for i in face {
                        if correction[i].length_squared() < delta.length_squared() {
                            correction[i] = delta;
                        }
                        active[i] = true;
                    }
                }
                false
            });
            if quality.crossings == 0 {
                if touched {
                    self.smooth_contact(surface, &base, points);
                }
                return;
            }
            #[cfg(test)]
            let _deform = crate::contact_profile::stage("recovery_deform");
            for (&[a, b], &limit) in self.contact_edges.iter().zip(&limits) {
                quality.strain_excess = quality
                    .strain_excess
                    .max(points[a].distance(points[b]) - limit);
            }
            let key = quality.key();
            if best_quality.is_none_or(|previous| key < previous) {
                best_quality = Some(key);
                best.copy_from_slice(points);
                stalled = 0;
            } else {
                stalled += 1;
                if stalled >= 16 {
                    break;
                }
            }
            touched = true;
            spread.copy_from_slice(&correction);
            for _ in 0..15 {
                for (i, slot) in next.iter_mut().enumerate() {
                    let mean = self.contact_neighbor_mean(i, &spread);
                    *slot = if active[i] {
                        correction[i] * 0.68 + mean * 0.32
                    } else {
                        mean * 0.91
                    };
                }
                std::mem::swap(&mut spread, &mut next);
            }
            for (p, d) in points.iter_mut().zip(&spread) {
                *p += *d;
            }
            self.limit_contact_strain(&limits, points);
        }
        // KTF-BUG KTF-001: the budget or stagnation can leave a worse final iterate.
        points.copy_from_slice(&best);
    }

    fn limit_contact_strain(&self, limits: &[f32], points: &mut [Vec3]) {
        // KTF-BUG KTF-001: contact translations must share strain across edges.
        // Use the posed surface as the material target for this contact pass.
        for _ in 0..4 {
            let mut changed = false;
            for (&[a, b], &limit) in self.contact_edges.iter().zip(limits) {
                let edge = points[b] - points[a];
                let length = edge.length();
                if length <= limit {
                    continue;
                }
                let (wa, wb) = (self.contact_mobility[a], self.contact_mobility[b]);
                let delta = edge * ((length - limit) / ((wa + wb) * length));
                points[a] += wa * delta;
                points[b] -= wb * delta;
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }

    fn contact_neighbor_mean(&self, i: usize, field: &[Vec3]) -> Vec3 {
        let (sum, total) = self.contact_neighbors[i]
            .iter()
            .fold((Vec3::ZERO, 0.0), |(sum, total), &(j, weight)| {
                (sum + field[j] * weight, total + weight)
            });
        if total > 0.0 {
            sum / total
        } else {
            Vec3::ZERO
        }
    }

    fn smooth_contact(&self, surface: &Surface, base: &[Vec3], points: &mut [Vec3]) {
        #[cfg(test)]
        let smoothing = crate::contact_profile::stage("smooth_deform");
        let original: Vec<_> = points.iter().zip(base).map(|(&p, &b)| p - b).collect();
        let mut field = original.clone();
        let mut next = field.clone();
        for _ in 0..20 {
            for (i, value) in next.iter_mut().enumerate() {
                *value = original[i] * 0.12 + self.contact_neighbor_mean(i, &field) * 0.88;
            }
            std::mem::swap(&mut field, &mut next);
        }
        let limits_squared: Vec<_> = self
            .contact_edges
            .iter()
            .map(|&[a, b]| {
                let allowed = base[a].distance(base[b]) * 1.45 + 0.001;
                allowed.powi(2).max(points[a].distance_squared(points[b])) + 1e-8
            })
            .collect();
        // Keep smoothing where it is admissible. A crossing on one face should
        // only reduce the step on that face and its contact partner.
        let mut blend = vec![1.0_f32; points.len()];
        let mut blocked = vec![false; points.len()];
        #[cfg(test)]
        drop(smoothing);
        for _ in 0..12 {
            for i in 0..points.len() {
                next[i] = points[i] + (field[i] - original[i]) * blend[i];
            }
            blocked.fill(false);
            self.crossings(surface, &next, |limb, chest| {
                for i in limb.into_iter().chain(chest) {
                    blocked[i] = true;
                }
                false
            });
            // KTF-INVARIANT KTF-001: smoothing cannot reintroduce excess edge strain.
            for (&[a, b], &limit) in self.contact_edges.iter().zip(&limits_squared) {
                if next[a].distance_squared(next[b]) > limit {
                    blocked[a] = true;
                    blocked[b] = true;
                }
            }
            if !blocked.iter().any(|&hit| hit) {
                points.copy_from_slice(&next);
                return;
            }
            for (amount, &hit) in blend.iter_mut().zip(&blocked) {
                if hit {
                    *amount = if *amount <= 0.125 { 0.0 } else { *amount * 0.5 };
                }
            }
        }
    }
    fn redistribute_chest(
        &self,
        reference: &[Vec3],
        normals: &[Vec3],
        contact: &[f32],
        points: &mut [Vec3],
    ) {
        let loaded = points.to_vec();
        let mut next = loaded.clone();
        for _ in 0..12 {
            for &(i, _) in &self.receivers {
                let (side, mask) = self.chest[i];
                let edges = &self.chest_edges[i];
                if mask <= 0.0 || edges.is_empty() {
                    continue;
                }
                let mut correction = Vec3::ZERO;
                let mut total = 0.0;
                for &(j, rest_length) in edges {
                    if self.chest[j].0 != side {
                        continue;
                    }
                    let edge = points[j] - points[i];
                    let length = edge.length();
                    if length <= 1e-6 {
                        continue;
                    }
                    let before = reference[j].distance(reference[i]);
                    let weight = (0.018 / rest_length).clamp(0.25, 2.0);
                    correction += edge * ((length - before) / length) * weight;
                    total += weight;
                }
                let n = normals[i];
                // Preserve the contact depth to first order while sliding vertices
                // along the surface. Anchor tightly where the hand or arm presses.
                let tangent = correction - n * correction.dot(n);
                let mobility = (mask * 3.0).clamp(0.0, 1.0) / (1.0 + 45.0 * contact[i]);
                let shift = (points[i] - loaded[i] + tangent * (0.55 * mobility / total.max(1.0)))
                    .clamp_length_max(0.024 * mobility);
                next[i] = loaded[i] + shift;
            }
            points.copy_from_slice(&next);
        }
    }
}

struct ChestGravity {
    weights: Vec<f32>,
    strength: f32,
    travel: f32,
}

impl ChestGravity {
    pub(crate) fn new(rig: &ImportedRig, surface: &Surface) -> Self {
        let target = rig.chest_softness(&rig.retarget(), &surface.rest);
        let mut weights = target.clone();
        // Relax the displacement field on connected material edges. Keep the
        // chest wall pinned and retain a broad load over the mobile surface.
        let mut edges = vec![Vec::new(); weights.len()];
        for face in surface.faces() {
            for (&i, &j) in face.iter().zip(face.iter().cycle().skip(1)) {
                let k = 1.0
                    / surface.rest[i]
                        .distance_squared(surface.rest[j])
                        .max(0.0001);
                edges[i].push((j, k));
                edges[j].push((i, k));
            }
        }
        let mut next = weights.clone();
        for _ in 0..32 {
            for (i, w) in target.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                let (sum, k) = edges[i].iter().fold((0.0, 0.0), |(sum, k), &(j, a)| {
                    (sum + a * weights[j], k + a)
                });
                if k > 0.0 {
                    next[i] = 0.965 * sum / k + 0.035 * w;
                }
            }
            std::mem::swap(&mut weights, &mut next);
        }
        let (lo, hi) = surface
            .rest
            .iter()
            .map(|p| p.y)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), y| {
                (lo.min(y), hi.max(y))
            });
        Self {
            weights,
            strength: 0.55,
            travel: (hi - lo).clamp(0.0, 5.0) * 0.016,
        }
    }

    fn apply(&self, points: &mut [Vec3]) {
        for (p, &w) in points.iter_mut().zip(&self.weights) {
            p.y -= self.travel * self.strength * w;
        }
    }
}

include!("pose_paint.rs");
include!("polygon_view.rs");
struct Model {
    paint: PosePaint,
    forearm_stop: Option<forearm_stop::ForearmStop>,
    marker_contact: Option<marker_contact::MarkerContact>,
    adaptive: bool,
    bindings: Vec<Option<(usize, usize, f32)>>,
    breasts: [Option<usize>; 2],
    gravity: ChestGravity,
    contact: Option<Contact>,
    leg_contact: BodyContact,
    arms: [Option<usize>; 4],
    skin: Option<SkinLayer>,
    rig: ImportedRig,
    surface: Surface,
    mesh: BodyMesh,
    mask: Vec<f32>,
    offsets: Vec<Vec3>,
    joint: Option<usize>,
}

impl Model {
    fn configure_marker_contact(&mut self, points: &[anatomy_project::MarkedSurfacePoint], enabled: bool) {
        if !enabled || points.is_empty() {
            self.marker_contact = None;
        } else if self.marker_contact.as_ref().is_none_or(|contact| !contact.matches(points)) {
            self.marker_contact = marker_contact::MarkerContact::new(self, points);
        }
    }

    fn configure_forearm_stop(&mut self, points: &[anatomy_project::MarkedSurfacePoint], enabled: bool) {
        if !enabled || points.len() < 3 {
            self.forearm_stop = None;
        } else if self.forearm_stop.as_ref().is_none_or(|stop| !stop.matches(points)) {
            self.forearm_stop = forearm_stop::ForearmStop::new(self, points);
        }
    }

    fn configure_contact_search(&mut self, points: &[anatomy_project::MarkedSurfacePoint], enabled: bool) {
        if !enabled || points.len() < 3 {
            self.leg_contact.search = None;
        } else if self.leg_contact.search.as_ref().is_none_or(|search| !search.matches(points)) {
            let separate_patch = self.forearm_stop.is_none()
                .then(|| forearm_stop::ForearmStop::new(self, points)).flatten();
            let patch = self.forearm_stop.as_ref().or(separate_patch.as_ref());
            self.leg_contact.search = patch.and_then(|patch| contact_search::ContactSearch::new(
                &self.leg_contact.chest_faces,
                patch.patch_faces(),
                points,
                &self.surface.rest,
            ));
        }
    }

    fn skinning_only(&mut self, girdle: bool, positions: &mut Vec<Vec3>) {
        let offsets = girdle
            .then(|| self.rig.shoulder_girdle_offsets(self.arms, &self.offsets))
            .flatten();
        self.rig
            .evaluate_pose_into(offsets.as_deref().unwrap_or(&self.offsets), positions);
    }

    fn copy_pose(&mut self, old: &Model) {
        self.offsets.clone_from(&old.offsets);
        self.joint = old.joint;
        self.gravity.strength = old.gravity.strength;
        self.leg_contact.chest_pressure = old.leg_contact.chest_pressure;
        self.leg_contact.repulsion = old.leg_contact.repulsion;
        self.adaptive = old.adaptive;
        self.rig.preserve_volume = old.rig.preserve_volume;
        self.set_skin(old.skin.is_some());
    }
    fn author_surface(&self) -> Surface {
        if self.rig.appearance.author_faces.is_empty() {
            return self.surface.clone();
        }
        Surface {
            rest: self.surface.rest.clone(),
            quads: Vec::new(),
            body_faces: self.rig.appearance.author_faces.clone(),
        }
    }
    fn set_skin(&mut self, enabled: bool) {
        self.skin = enabled.then(|| SkinLayer {
            normals: crate::dynamic_normals::DynamicNormals::new(&self.surface),
            joints: self.rig.retarget(),
            zones: Vec::new(),
        });
    }

    fn advance_skin(&mut self, elapsed: f32) -> bool {
        let Some(layer) = &mut self.skin else {
            return false;
        };
        let changed = layer
            .normals
            .advance(&Default::default(), &self.mask, elapsed);
        self.mesh.apply_dsn(&self.surface, &layer.normals.samples);
        changed
    }

    fn posed_body(&mut self) -> Vec<Vec3> {
        if crate::ipc_contact::enabled() {
            if !self.leg_contact.published.is_empty() {
                return self.leg_contact.published.clone();
            }
            let mut points = self.surface_with_drivers();
            if let Some(worker) = self.leg_contact.ipc.borrow().as_ref() {
                points.copy_from_slice(&worker.last);
            }
            return points;
        }
        let mut points = self.surface_with_drivers();
        self.leg_contact
            .contact_quality
            .set(ContactQuality::default());
        if self.contact_pose_active() {
            self.leg_contact.separate_chest(&self.surface, &mut points);
        }
        points
    }

    fn contact_pose_active(&self) -> bool {
        self.arms.iter().flatten().any(|&id| self.offsets[id].length_squared() > 1e-8)
            || self.rig.manual_translation_mm.iter().any(|delta| *delta != Vec3::ZERO)
    }

    fn surface_with_drivers(&mut self) -> Vec<Vec3> {
        let mut p = self.base_body();
        self.add_pose_drivers(&mut p);
        p
    }

    fn add_pose_drivers(&self, p: &mut [Vec3]) {
        if !self.paint.layers[0].drivers.is_empty() {
            let offsets = self.paint.offsets(&self.rig, 0, p.len());
            for (v, d) in p.iter_mut().zip(offsets) {
                *v += d;
            }
        }
    }

    fn ipc_support_into(&mut self, output: &mut Vec<Vec3>) {
        let girdle = self.rig.shoulder_girdle_offsets(self.arms, &self.offsets);
        self.rig.evaluate_pose_into(girdle.as_deref().unwrap_or(&self.offsets), output);
        self.gravity.apply(output);
        self.add_pose_drivers(output);
    }
    fn base_body(&mut self) -> Vec<Vec3> {
        #[cfg(test)]
        let prepare = crate::contact_profile::stage("pose_prepare");
        let girdle = self.rig.shoulder_girdle_offsets(self.arms, &self.offsets);
        let requested = girdle.as_deref().unwrap_or(&self.offsets);
        let mut before = self.rig.evaluate(None, 0.0, requested);
        if crate::ipc_contact::enabled() {
            self.gravity.apply(&mut before);
            return before;
        }
        let mut center = Vec3::ZERO;
        let mut weight = 0.0;
        for (&p, &w) in self.surface.rest.iter().zip(&self.gravity.weights) {
            center += p * w;
            weight += w;
        }
        let arm_is_posed = self
            .arms
            .iter()
            .flatten()
            .any(|&i| self.offsets[i].length_squared() > 1e-8);
        let corrected = if weight > 0.0 && arm_is_posed {
            self.rig.rib_contact_offsets(
                requested,
                center / weight,
                &before,
                &self.leg_contact.chest,
            )
        } else {
            self.rig.reset_rib_slide();
            None
        };
        let offsets = corrected.as_deref().unwrap_or(requested);
        if corrected.is_some() {
            before = self.rig.evaluate(None, 0.0, offsets);
        }
        #[cfg(test)]
        crate::contact_profile::snapshot("stock_bones", &before);
        let limited = self.forearm_stop.as_mut()
            .and_then(|stop| stop.constrain(&self.rig, &before, offsets));
        let offsets = if let Some(limited) = &limited {
            #[cfg(test)]
            let started = std::time::Instant::now();
            before = self.rig.evaluate(None, 0.0, limited);
            #[cfg(test)]
            if let Some(stop) = &mut self.forearm_stop {
                stop.last.skinning_ms = started.elapsed().as_secs_f64() * 1000.0;
            }
            limited
        } else { offsets };
        let marker_limited = self.marker_contact.as_mut().and_then(|contact| {
            let penetration = contact.constrain(
                &self.rig, &self.surface.rest, &before, &self.offsets, offsets,
            );
            let prediction = contact.predict(
                &self.rig, &self.surface.rest, &before, &self.offsets, offsets, penetration.is_some(),
            );
            if let Some(prediction) = prediction {
                let stock = std::mem::take(&mut contact.last);
                let candidate = self.rig.evaluate(None, 0.0, &prediction);
                // Reject a speculative step if it creates a contact that the
                // insurance pass would need to correct on the candidate mesh.
                if contact.constrain(
                    &self.rig, &self.surface.rest, &candidate, &self.offsets, &prediction,
                ).is_none() {
                    before = candidate;
                    return Some((prediction, false));
                }
                contact.reject_prediction(stock);
                before = self.rig.evaluate(None, 0.0, offsets);
            }
            penetration.map(|offsets| (offsets, true))
        });
        let offsets = if let Some((marker_limited, needs_evaluation)) = &marker_limited {
            if *needs_evaluation {
                before = self.rig.evaluate(None, 0.0, marker_limited);
            }
            marker_limited
        } else {
            offsets
        };
        #[cfg(test)]
        crate::contact_profile::snapshot("after_bones", &before);
        self.gravity.apply(&mut before);
        #[cfg(test)]
        {
            drop(prepare);
            crate::contact_profile::snapshot("posed", &before);
        }
        let mut p = before.clone();
        self.leg_contact.apply(&self.surface, &mut p);
        // Read load from the posed mesh and the contact displacement field.
        if self.adaptive && p != before && self.breasts.iter().any(Option::is_some) {
            let mut corrections = Vec::new();
            corrections.resize(p.len(), None);
            for (i, entry) in self.bindings.iter().enumerate() {
                let Some((child, parent, fraction)) = *entry else {
                    continue;
                };
                let delta = p[i] - before[i];
                let mut sum = 0.0;
                let mut total = 0.0;
                let mut load = 0.0_f32;
                for &j in &self.leg_contact.neighbors[i] {
                    let Some((_, _, other)) = self.bindings[j] else {
                        continue;
                    };
                    if self.leg_contact.chest[j].0 != self.leg_contact.chest[i].0 {
                        continue;
                    }
                    let length = self.surface.rest[i]
                        .distance(self.surface.rest[j])
                        .max(0.008);
                    let strain = (before[i].distance(before[j]) / length - 1.0).abs();
                    let pressure_gradient = (delta - (p[j] - before[j])).length() / length;
                    load = load.max(strain + pressure_gradient);
                    sum += other / length;
                    total += 1.0 / length;
                }
                let t = ((load - 0.04) / 0.24).clamp(0.0, 1.0);
                if total > 0.0 && t > 0.0 {
                    let change = (sum / total - fraction) * 0.8 * t * t * (3.0 - 2.0 * t);
                    if change.abs() > 1e-5 {
                        corrections[i] = Some((child, parent, fraction + change));
                    }
                }
            }
            if corrections.iter().any(Option::is_some) {
                p = self
                    .rig
                    .evaluate_weighted(None, 0.0, offsets, None, &[], &corrections);
                self.gravity.apply(&mut p);
                self.leg_contact.apply(&self.surface, &mut p);
            }
        }
        p
    }

    fn resolve_pose(&mut self) -> Vec<Vec3> {
        let mut positions = self.surface_with_drivers();
        #[cfg(test)]
        crate::contact_profile::snapshot("pressure", &positions);
        let active = self.contact_pose_active();
        self.leg_contact
            .advance_imported(&self.surface, &mut positions, active);
        positions
    }

    fn pose(&mut self) {
        let positions = self.resolve_pose();
        self.update_pose_mesh(&positions, true);
    }

    fn update_pose_mesh(&mut self, positions: &[Vec3], reset_contact: bool) {
        if let Some(c) = self.contact.as_mut().filter(|_| reset_contact) {
            c.sim.set_imported_support(positions.to_vec());
            c.sim.reset();
            c.active = false;
            c.grab = None;
            c.accumulator = 0.0;
        }
        if let Some(layer) = &mut self.skin {
            self.rig
                .animation_fold_zones(&layer.joints, positions, &mut layer.zones);
            layer.normals.measure(
                &self.surface,
                positions,
                &Default::default(),
                &self.mask,
                1.0,
            );
            layer.normals.restrict_animated_folds(&layer.zones);
        }
        self.mesh
            .update(&self.surface, positions, &self.gravity.weights, false);
        self.paint
            .shade(&self.rig, &self.surface, &mut self.mesh, positions);
    }

    fn refresh_published_mesh(&mut self) {
        let positions = std::mem::take(&mut self.leg_contact.published);
        if !positions.is_empty() {
            self.update_pose_mesh(&positions, false);
        } else {
            // The legacy route uses the accepted IPC checkpoint when present. A display
            // change may read geometry but must never issue another solver request.
            let current = self.posed_body();
            self.update_pose_mesh(&current, false);
        }
        self.leg_contact.published = positions;
    }
}

pub struct Viewer {
    core: Option<crate::core::Core>,
    core_dirty: bool,
    core_reset_pending: bool,
    touch_owner: Option<crate::core::Owner<(Contact, f32), Contact>>,
    spare_positions: Vec<Vec3>,
    spare_target: Vec<Vec3>,
    audit_drives_core: bool,
    skinning_audit: bool,
    level: usize,
    alternate: Option<Model>,
    renderer: RenderState,
    model: Option<Model>,
    camera: Camera,
    path: String,
    loaded_path: Option<std::path::PathBuf>,
    show_chest_mask: bool,
    show_polygon_strain: bool,
    show_joint_weights: bool,
    skeleton: skeleton_display::Settings,
    layout: Layout,
    layout_saved: Layout,
    layout_restore_pending: bool,
    skeleton_depth: Option<crate::surface_snap::Index>,
    skeleton_depth_dirty: bool,
    skeleton_part: Option<&'static str>,
    geometric_bones: Vec<crate::geometric_bones::MeshBone>,
    bone_editor: Option<bone_edit::Editor>,
    bone_profiles_pending: bool,
    bone_edit_startup: bool,
    weight_overlay_joint: Option<usize>,
    polygon_layout: Option<PolygonLayout>,
    error: String,
    tool: TouchTool,
    radius: f32,
    anatomy: Option<anatomy::Editor>,
    opening_project: Option<anatomy_project::Project>,
}

impl Viewer {
    pub fn new(cc: &eframe::CreationContext<'_>, path: &Path) -> Self {
        let mut viewer = Self::new_with_skinning_audit(cc, path, false);
        viewer.enable_anatomy();
        anatomy::style(&cc.egui_ctx);
        viewer
    }

    pub fn new_legacy(cc: &eframe::CreationContext<'_>, path: &Path) -> Self {
        Self::new_with_skinning_audit(cc, path, false)
    }

    pub fn new_project(cc: &eframe::CreationContext<'_>, path: &Path) -> Self {
        let mut viewer = Self::new_with_skinning_audit(cc, Path::new(""), true);
        viewer.skinning_audit = false;
        workspace::style(&cc.egui_ctx);
        viewer.enable_anatomy();
        anatomy::style(&cc.egui_ctx);
        viewer.reopen_anatomy_project(&cc.egui_ctx, path);
        viewer
    }

    pub fn new_bone_edit(cc: &eframe::CreationContext<'_>, path: &Path) -> Self {
        let mut viewer = Self::new_with_skinning_audit(cc, path, true);
        workspace::style(&cc.egui_ctx);
        viewer.bone_edit_startup = true;
        viewer.layout_restore_pending = false;
        viewer.layout.active = Workspace::Skeleton;
        viewer.skeleton = viewer.layout.display;
        viewer.enter_bone_edit();
        if viewer.bone_editor.is_none() {
            viewer.skinning_audit = false;
            viewer.bone_edit_startup = false;
            viewer.attach_core(&cc.egui_ctx);
        }
        viewer
    }

    fn new_with_skinning_audit(
        cc: &eframe::CreationContext<'_>,
        path: &Path,
        skinning_audit: bool,
    ) -> Self {
        cc.egui_ctx.style_mut(|style| {
            style.spacing.item_spacing = egui::vec2(8.0, 7.0);
            style.spacing.button_padding = egui::vec2(9.0, 4.0);
            style.spacing.slider_width = 112.0;
            style.visuals.panel_fill = egui::Color32::from_rgb(33, 39, 48);
            style.visuals.extreme_bg_color = egui::Color32::from_rgb(22, 27, 34);
            style.visuals.selection.bg_fill = egui::Color32::from_rgb(38, 103, 109);
            style.visuals.widgets.active.bg_fill = egui::Color32::from_rgb(45, 116, 118);
        });
        let layout = Layout::load();
        if !skinning_audit { workspace::style(&cc.egui_ctx); }
        let mut viewer = Self {
            core: None,
            core_dirty: false,
            core_reset_pending: false,
            touch_owner: None,
            spare_positions: Vec::new(),
            spare_target: Vec::new(),
            audit_drives_core: false,
            skinning_audit,
            level: 0,
            alternate: None,
            renderer: cc.wgpu_render_state.clone().expect("wgpu renderer"),
            model: None,
            loaded_path: None,
            show_chest_mask: false,
            show_polygon_strain: false,
            show_joint_weights: false,
            skeleton: Default::default(),
            layout,
            layout_saved: layout,
            layout_restore_pending: true,
            skeleton_depth: None,
            skeleton_depth_dirty: true,
            skeleton_part: None,
            geometric_bones: Vec::new(),
            bone_editor: None,
            bone_profiles_pending: false,
            bone_edit_startup: false,
            weight_overlay_joint: None,
            polygon_layout: None,
            camera: Camera::for_body(),
            path: path.to_string_lossy().into_owned(),
            error: String::new(),
            tool: TouchTool::Camera,
            radius: 0.19,
            anatomy: None,
            opening_project: None,
        };
        if !path.as_os_str().is_empty() {
            viewer.open(&cc.egui_ctx);
        }
        viewer
    }

    fn attach_core(&mut self, ctx: &egui::Context) {
        self.core = None;
        self.core_dirty = false;
        self.core_reset_pending = false;
        self.touch_owner = None;
        self.spare_positions = Vec::new();
        self.spare_target = Vec::new();
        let Some(model) = self.model.as_mut() else { return; };
        if self.skinning_audit || self.anatomy.as_ref().is_some_and(|editor| !editor.components().contact) {
            return;
        }
        if !crate::core::enabled() || model.leg_contact.chest_faces.is_empty()
            || model.leg_contact.triangles.is_empty() {
            model.pose();
            return;
        }
        model.leg_contact.published.clear();
        model.leg_contact.ipc_status.replace("IPC · ожидание первой позы".into());
        match crate::core::Core::start(model.leg_contact.ipc_geometry(&model.surface).into_owned(), ctx.clone()) {
            Ok(core) => { self.core = Some(core); self.core_dirty = true; }
            Err(error) => { self.error = error; }
        }
    }

    fn submit_pose(&mut self) -> Result<(), String> {
        let core = self.core.as_mut().ok_or("No background IPC scene")?;
        if core.busy() { return Err("IPC already processing a pose".into()); }
        let model = self.model.as_mut().ok_or("No imported model")?;
        let started = std::time::Instant::now();
        let old_capacity = self.spare_target.capacity();
        if self.core_reset_pending {
            let neutral = vec![Vec3::ZERO; model.offsets.len()];
            let requested = std::mem::replace(&mut model.offsets, neutral);
            model.ipc_support_into(&mut self.spare_target);
            model.offsets = requested;
        } else {
            model.ipc_support_into(&mut self.spare_target);
        }
        core.submit(std::mem::take(&mut self.spare_target), std::mem::take(&mut self.spare_positions),
            started, old_capacity)?;
        model.leg_contact.ipc_status.replace("IPC · расчёт позы".into());
        if self.core_reset_pending {
            self.core_reset_pending = false;
        } else {
            self.core_dirty = false;
        }
        Ok(())
    }

    fn publish_pose(&mut self, frame: crate::core::Frame) {
        let model = self.model.as_mut().expect("IPC scene has a model");
        model.update_pose_mesh(&frame.positions, true);
        self.spare_target = frame.target;
        self.spare_positions = std::mem::replace(&mut model.leg_contact.published, frame.positions);
        model.leg_contact.ipc_status.replace(frame.status);
    }

    fn open(&mut self, ctx: &egui::Context) {
        self.load_level(ctx, 0, false);
    }

    fn load_level(&mut self, ctx: &egui::Context, level: usize, switch: bool) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let base = crate::default_import_model();
        let draft = Path::new(self.path.trim().trim_matches('"'));
        let path = if switch {
            self.loaded_path.as_deref().unwrap_or(draft)
        } else {
            draft
        };
        let prepared = path
            .canonicalize()
            .ok()
            .zip(base.canonicalize().ok())
            .is_some_and(|(a, b)| a == b)
            && base.file_name().is_some_and(|name| name == "жт скелет KTF.glb");
        if switch && self.alternate.is_some() {
            self.bone_editor = None;
            std::mem::swap(&mut self.model, &mut self.alternate);
            let old = self.alternate.as_ref().unwrap();
            let new = self.model.as_mut().unwrap();
            new.copy_pose(old);
            self.attach_core(ctx);
            let new = self.model.as_ref().unwrap();
            render::init(&self.renderer, &new.mesh.vertices, &new.mesh.indices);
            render::set_imported_materials(&self.renderer, &new.rig.appearance);
            self.polygon_layout = None;
            self.skeleton_depth = None;
            self.skeleton_depth_dirty = true;
            self.load_geometric_bones();
            self.level = level;
            self.error.clear();
            return;
        }
        let source = if level == 1 && prepared {
            base.with_file_name("жт скелет KTF Detail.glb")
        } else {
            path.to_owned()
        };
        let result = ImportedRig::load(&source).and_then(|(mut rig, surface)| {
            let tagged = root.ancestors().map(|directory| directory.join(format!("work/quad-levels/level{level}.glb")))
                .find(|path| path.is_file());
            if let Some(tagged) = tagged.filter(|_| prepared) {
                let (tags, other) = ImportedRig::load(&tagged)?;
                // Preserve the original vertex IDs (including existing saved strokes).
                let key = |v: Vec3| v.to_array().map(f32::to_bits);
                let mut ids = std::collections::HashMap::new();
                for (i, &p) in surface.rest.iter().enumerate() {
                    ids.insert(key(p), i);
                }
                for face in tags.appearance.author_faces {
                    let mapped: Result<Vec<_>, _> = face
                        .iter()
                        .map(|&v| {
                            ids.get(&key(other.rest[v]))
                                .copied()
                                .ok_or("Polygon cage differs from model")
                        })
                        .collect();
                    rig.appearance.author_faces.push(mapped?.into_boxed_slice());
                }
                if rig.appearance.author_faces.is_empty() {
                    return Err("Нет исходной полигональной сетки".into());
                }
                rig.name = "жт скелет KTF.glb".into();
            }
            Ok((rig, surface))
        });
        let (mut rig, surface) = match result {
            Ok(pair) => pair,
            Err(e) => {
                self.error = e;
                return;
            }
        };
        if let Some(project) = &self.opening_project {
            if let Err(error) = project.validate_rig(&rig, surface.rest.len()) {
                self.error = error;
                return;
            }
            rig.bone_profiles = project.geometric_profiles.clone();
            if let Err(error) = rig.rebuild_functional_girdle(&surface) {
                self.error = error;
                return;
            }
        }
        let limit = self.renderer.device.limits().max_buffer_size;
        let faces = surface.body_faces.len() as u64;
        if faces * 4 * std::mem::size_of::<crate::microstructure::Vertex>() as u64 > limit
            || faces * 36 > limit
        {
            self.error = "Модель превышает лимит видеобуфера".into();
            return;
        }
        let mask = vec![0.0; surface.rest.len()];
        let mut mesh = BodyMesh::new(&surface, &mask);
        if let Some(project) = &self.opening_project {
            if let Err(error) = project.anatomy.validate_surface_points(mesh.indices.len() / 3) {
                self.error = error;
                return;
            }
        }
        mesh.set_imported_uv(&rig.appearance.face_uv);
        let mut model = Model {
            paint: PosePaint::default(),
            forearm_stop: None,
            marker_contact: None,
            adaptive: true,
            bindings: rig.tissue_bindings(rig.breast_joints()),
            breasts: rig.breast_joints(),
            gravity: ChestGravity::new(&rig, &surface),
            leg_contact: BodyContact::new(&rig, &surface),
            arms: arm_joints(&rig),
            contact: None,
            skin: None,
            joint: rig.joint_ids.first().copied(),
            offsets: vec![Vec3::ZERO; rig.node_count()],
            rig,
            surface,
            mask,
            mesh,
        };
        model.paint.bind(&model.rig, &model.surface);
        if let Some(project) = &self.opening_project {
            for (layer, snapshot) in model.paint.layers.iter().zip(&project.geometry_layers) {
                if let Err(error) = layer.validate_edit(snapshot) {
                    self.error = error;
                    return;
                }
            }
        }
        if !switch {
            self.loaded_path = Some(path.to_owned());
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!(
            "KTF — Импорт модели — {}",
            model.rig.name
        )));
        if switch {
            if let Some(old) = &self.model {
                model.copy_pose(old);
            }
            self.alternate = self.model.take();
        } else {
            self.alternate = None;
            self.camera = Camera::for_body();
        }
        self.level = level;
        self.model = Some(model);
        if let Some(project) = self.opening_project.take() {
            self.apply_anatomy_document(project);
        } else if self.anatomy.is_some() && !switch {
            self.reset_anatomy_document();
        }
        self.bone_editor = None;
        self.bone_profiles_pending = false;
        self.error.clear();
        self.geometric_bones.clear();
        self.skeleton_depth = None;
        self.skeleton_depth_dirty = true;
        self.skeleton_part = None;
        self.load_geometric_bones();
        self.attach_core(ctx);
        if self.anatomy.as_ref().is_some_and(|editor| !editor.components().contact) {
            self.refresh_anatomy_pose();
        }
        let model = self.model.as_ref().unwrap();
        render::init(&self.renderer, &model.mesh.vertices, &model.mesh.indices);
        render::set_imported_materials(&self.renderer, &model.rig.appearance);
        self.polygon_layout = None;
        self.weight_overlay_joint = None;
    }

    fn load_geometric_bones(&mut self) {
        let Some(model) = &self.model else {
            return;
        };
        use crate::geometric_bones::Profile;
        match (Profile::read("KAF_SCAPULA_PROFILE", Profile::scapula), Profile::read("KAF_CLAVICLE_PROFILE", Profile::clavicle)) {
            (Ok(scapula), Ok(clavicle)) => {
                self.geometric_bones = model.rig.scapular_supports(&scapula);
                self.geometric_bones.extend(model.rig.clavicular_supports(&clavicle));
            }
            (Err(error), _) | (_, Err(error)) => self.error = format!("Костные опоры: {error}"),
        }
    }

    fn persist_layout(&mut self, ctx: &egui::Context) {
        if self.audit_drives_core || self.skinning_audit && !self.bone_edit_startup { return; }
        self.layout.display = self.skeleton;
        if self.layout != self.layout_saved && !ctx.input(|i| i.pointer.any_down()) {
            self.layout.store();
            self.layout_saved = self.layout;
        }
    }

    fn enter_bone_edit(&mut self) {
        let Some(model) = &self.model else { return; };
        if self.bone_editor.is_none() {
            match bone_edit::Editor::new(&model.rig, &model.surface) {
                Ok(editor) => self.bone_editor = Some(editor),
                Err(error) => { self.error = error; return; }
            }
        }
        if let Some(editor) = &mut self.bone_editor {
            editor.open();
            self.layout.active = Workspace::Skeleton;
            editor.upload(&self.renderer);
        }
    }

    fn leave_bone_edit(&mut self, ctx: &egui::Context) {
        if let Some(editor) = &mut self.bone_editor {
            editor.active_mode = false;
        }
        if self.bone_edit_startup {
            self.skinning_audit = false;
        }
        if self.bone_profiles_pending {
            if let Some(model) = &mut self.model {
                if let Err(error) = model.rig.rebuild_functional_girdle(&model.surface) {
                    self.error = error;
                }
            }
            self.load_geometric_bones();
        }
        if self.bone_edit_startup || self.bone_profiles_pending {
            self.attach_core(ctx);
        }
        self.bone_edit_startup = false;
        self.bone_profiles_pending = false;
        if let Some(model) = &self.model {
            render::init(&self.renderer, &model.mesh.vertices, &model.mesh.indices);
            render::set_imported_materials(&self.renderer, &model.rig.appearance);
        }
        self.skeleton_depth_dirty = true;
        self.polygon_layout = None;
        self.weight_overlay_joint = None;
    }
}

impl eframe::App for Viewer {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        let keyboard_editor = self.bone_editor.as_ref().is_some_and(|editor| editor.active_mode);
        if self.layout_restore_pending && self.model.is_some() && !self.skinning_audit {
            self.layout_restore_pending = false;
            self.skeleton = self.layout.display;
            if self.layout.active == Workspace::Skeleton { self.enter_bone_edit(); }
        }
        if self.anatomy.is_none() && !self.skinning_audit && !keyboard_editor {
            let locked = self.model.as_ref().is_some_and(|model| model.paint.stroke.is_some());
            let wanted = self.layout.bar(ctx, self.model.is_some(), locked);
            if wanted != self.layout.active {
                self.layout.active = wanted;
                if wanted == Workspace::Skeleton { self.enter_bone_edit(); }
            }
        }
        if let Some(editor) = self.bone_editor.as_mut().filter(|e| e.active_mode) {
            match editor.update(ctx, &mut self.layout, self.anatomy.is_some()) {
                bone_edit::Outcome::Stay => {}
                bone_edit::Outcome::Exit => {
                    self.leave_bone_edit(ctx);
                    self.layout.active = Workspace::Model;
                }
                bone_edit::Outcome::Saved { profiles, leave } => {
                    if let Some(model) = &mut self.model {
                        model.rig.bone_profiles = profiles;
                        self.bone_profiles_pending = true;
                    }
                    self.mark_anatomy_dirty();
                    if leave {
                        self.leave_bone_edit(ctx);
                        self.layout.active = Workspace::Model;
                    }
                }
            }
            self.persist_layout(ctx);
            return;
        }
        if let Some(path) = ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone())) {
            if self.anatomy.as_ref().is_some_and(anatomy::Editor::dirty) {
                self.error = "Сначала сохраните проект или откройте файл через меню.".into();
            } else if self.anatomy.is_some() && path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("json")) {
                self.reopen_anatomy_project(ctx, &path);
            } else {
                self.path = path.to_string_lossy().into_owned();
                self.open(ctx);
            }
        }
        let mut changed = false;
        let mut refresh_colors = false;
        if let Some(reply) = self.core.as_mut().filter(|_| !self.audit_drives_core).and_then(|core| core.poll()) {
            match reply {
                Ok(frame) => { self.publish_pose(frame); refresh_colors = true; }
                Err(error) => {
                    self.error = error;
                    self.core_dirty = false;
                    self.core_reset_pending = false;
                }
            }
        }
        let panels = if self.anatomy.is_some() { self.anatomy_panels(ctx) } else { self.workspace_panels(ctx) };
        changed |= panels.pose;
        refresh_colors |= panels.colors;
        self.persist_layout(ctx);
        if panels.edit {
            self.enter_bone_edit();
            ctx.request_repaint();
            return;
        }
        let anatomy_contact = self.anatomy.as_ref().map(|editor| editor.components().contact);
        let tool = if anatomy_contact == Some(true) || self.layout.active == Workspace::Tissue || self.skinning_audit {
            self.tool
        } else { TouchTool::Camera };
        egui::CentralPanel::default().show(ctx, |ui| {
            let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
            if rect.width() < 1.0 || rect.height() < 1.0 { return; }
            if self.anatomy.is_some() {
                changed |= self.anatomy_viewport_gesture(ui, rect, &response);
            }
            let topology = self.anatomy.as_mut().map_or_else(render::TopologyDisplay::default, |editor| {
                refresh_colors |= std::mem::take(&mut editor.topology_changed);
                editor.topology
            });
            let show_topology = topology != render::TopologyDisplay::Surface;
            let anatomy_drag = self.anatomy_claims_primary_drag();
            let Some(model) = &mut self.model else {
                ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER,
                    "Откройте модель или проект через меню «Файл»",
                    egui::FontId::proportional(17.), egui::Color32::GRAY);
                return;
            };
            let touch_result = self.touch_owner.as_mut().and_then(|owner| owner.poll());
            let touch_ready = matches!(touch_result, Some(Ok(_)));
            match touch_result {
                Some(Ok(contact)) => { model.contact = Some(contact); }
                Some(Err(error)) => { self.error = error; self.touch_owner = None; }
                None => {}
            }
            let touch_busy = self.touch_owner.as_ref().is_some_and(|owner| owner.busy());
            let delta = response.drag_delta();
            let delta = Vec2::new(delta.x, delta.y);
            if response.dragged_by(egui::PointerButton::Middle) {
                self.camera.pan(delta, rect.height());
            }
            if response.dragged_by(egui::PointerButton::Secondary)
                || (tool == TouchTool::Camera
                    && !anatomy_drag
                    && response.dragged_by(egui::PointerButton::Primary))
            {
                self.camera.orbit(delta);
            }
            if response.hovered() {
                self.camera.zoom(ui.input(|i| i.raw_scroll_delta.y));
            }
            if let Some(editor) = &self.anatomy {
                anatomy::backdrop(ui, rect, &self.camera, editor.floor_y);
            }
            if changed {
                if anatomy_contact == Some(false) {
                    model.skinning_only(true, &mut self.spare_positions);
                    model.add_pose_drivers(&mut self.spare_positions);
                    model.update_pose_mesh(&self.spare_positions, true);
                } else if self.skinning_audit {
                    model.skinning_only(true, &mut self.spare_positions);
                    model.update_pose_mesh(&self.spare_positions, false);
                } else if self.core.is_some() {
                    self.core_dirty = true;
                    changed = false;
                } else {
                    model.pose();
                }
            }
            let settled = !touch_busy && self.core.as_ref().is_none_or(|core| {
                !core.busy() && !self.core_dirty && !self.core_reset_pending
                    && !model.leg_contact.published.is_empty()
            });
            let (pressed, held, cursor) = ctx.input(|i| {
                (
                    i.pointer.primary_pressed(),
                    i.focused && i.pointer.primary_down(),
                    i.pointer.interact_pos(),
                )
            });
            if tool == TouchTool::Driver {
                let escape = ctx.input(|i| i.key_pressed(egui::Key::Escape) || !i.focused);
                let force = model.paint.read_pressure(ctx);
                if settled && pressed && response.hovered() && model.paint.stroke.is_none() {
                    if let Some(pos) = cursor {
                        let eye = self.camera.position();
                        let ray = self.camera.ray(
                            Vec2::new(
                                (pos.x - rect.left()) / rect.width(),
                                (pos.y - rect.top()) / rect.height(),
                            ),
                            rect.aspect_ratio(),
                        );
                        model.start_paint(eye, ray);
                    }
                }
                if model.paint.stroke.is_some() {
                    if escape || !held {
                        if self.core.is_some() {
                            if model.record_paint(!escape) && !model.paint.relief { self.core_dirty = true; }
                            else { model.refresh_published_mesh(); }
                        } else { model.finish_paint(!escape); }
                        if !escape {
                            if let Some(editor) = &mut self.anatomy { editor.mark_dirty(); }
                        }
                        changed = true;
                    } else if let Some(pos) = cursor {
                        let eye = self.camera.position();
                        let ray = self.camera.ray(
                            Vec2::new(
                                (pos.x - rect.left()) / rect.width(),
                                (pos.y - rect.top()) / rect.height(),
                            ),
                            rect.aspect_ratio(),
                        );
                        model.preview_paint(eye, ray, force, ctx.input(|i| i.stable_dt));
                        changed = true;
                        ctx.request_repaint();
                    }
                }
            } else if model.paint.stroke.is_some() {
                if self.core.is_some() {
                    model.record_paint(false);
                    model.refresh_published_mesh();
                } else { model.finish_paint(false); }
                changed = true;
            }
            if matches!(tool, TouchTool::Pinch | TouchTool::Press)
                && pressed
                && response.hovered()
                && model.contact.is_none()
                && settled
            {
                let mut sim = crate::physics::Simulation::imported(model.author_surface());
                sim.set_subcutaneous(model.rig.subcutaneous_map(&model.surface.rest));
                sim.set_imported_support(model.posed_body());
                sim.reset();
                model.contact = Some(Contact {
                    sim,
                    grab: None,
                    origin: Vec3::ZERO,
                    plane_normal: Vec3::Z,
                    active: false,
                    accumulator: 0.0,
                });
            }
            if let Some(c) = model.contact.as_mut().filter(|_| settled) {
                if !held || tool == TouchTool::Camera {
                    c.grab = None;
                }
                if let Some(pos) = cursor {
                    let eye = self.camera.position();
                    let ray = self.camera.ray(
                        Vec2::new(
                            (pos.x - rect.left()) / rect.width(),
                            (pos.y - rect.top()) / rect.height(),
                        ),
                        rect.aspect_ratio(),
                    );
                    if matches!(tool, TouchTool::Pinch | TouchTool::Press)
                        && pressed
                        && response.hovered()
                    {
                        if let Some(hit) = c.sim.pick(eye, ray) {
                            c.origin = hit.point;
                            c.plane_normal = -ray;
                            let grab = c.sim.grab(hit, self.radius, tool == TouchTool::Pinch);
                            c.grab = Some(grab);
                            c.active = true;
                        }
                    }
                    if let Some(g) = &mut c.grab {
                        if let Some(p) =
                            crate::camera::plane_intersection(eye, ray, c.origin, c.plane_normal)
                        {
                            let offset = (p - c.origin).clamp_length_max(self.radius);
                            let slide = offset - g.normal * offset.dot(g.normal);
                            g.set_draw_direction(slide);
                            g.target = match tool {
                                TouchTool::Pinch => {
                                    c.origin + slide + g.normal * (0.04 + slide.length() * 0.65)
                                }
                                TouchTool::Press => {
                                    c.origin
                                        - g.normal * (self.radius * 0.32 + offset.length() * 0.4)
                                }
                                TouchTool::Camera | TouchTool::Driver => c.origin,
                            };
                        }
                    }
                }
                if touch_ready {
                    model.mesh.update(
                        &model.surface,
                        c.sim.deformation_output().positions,
                        &model.gravity.weights,
                        false,
                    );
                    model.paint.shade(
                        &model.rig,
                        &model.surface,
                        &mut model.mesh,
                        &c.sim.positions,
                    );
                    if let Some(layer) = &mut model.skin {
                        layer.normals.measure(
                            &model.surface,
                            &c.sim.positions,
                            &Default::default(),
                            &model.mask,
                            1.0,
                        );
                        let zones: Vec<_> = layer
                            .zones
                            .iter()
                            .zip(c.sim.positions.iter().zip(c.sim.skin_support()))
                            .map(|(&zone, (p, s))| zone.max((p.distance(*s) / 0.016).min(1.0)))
                            .collect();
                        layer.normals.restrict_animated_folds(&zones);
                    }
                    changed = true;
                }
            }
            if settled && model.contact.as_ref().is_some_and(|c| c.active) {
                if self.touch_owner.is_none() {
                    match crate::core::Owner::start("ktf-touch-core", ctx.clone(),
                        |_, (mut contact, dt): (Contact, f32), _| {
                            contact.advance(dt);
                            Ok(contact)
                        }) {
                        Ok(owner) => { self.touch_owner = Some(owner); }
                        Err(error) => { self.error = error; }
                    }
                }
                if let Some(owner) = &mut self.touch_owner {
                    if let Some(contact) = model.contact.take() {
                        if let Err((contact, _)) = owner.submit((contact, ctx.input(|i| i.stable_dt))) {
                            model.contact = Some(contact);
                        }
                    }
                }
            }
            let pending = model.skin.as_ref().is_some_and(|s| s.normals.pending);
            if changed || pending {
                changed |= model.advance_skin(ctx.input(|i| i.stable_dt));
                if model.skin.as_ref().is_some_and(|s| s.normals.pending) {
                    ctx.request_repaint();
                }
            }
            let layout_missing = self.polygon_layout.is_none();
            let weights = self.show_joint_weights.then_some(model.joint).flatten();
            let weights_changed = weights != self.weight_overlay_joint;
            self.weight_overlay_joint = weights;
            let mut diagnostic = if let Some(joint) =
                weights.filter(|_| changed || refresh_colors || weights_changed)
            {
                let values = model.rig.joint_weights(joint);
                let mut vertices = model.mesh.vertices.clone();
                let mut offset = 0;
                for face in model.surface.faces() {
                    for (corner, &vertex) in face.iter().enumerate() {
                        vertices[offset + corner].edge_and_mask[1] = values[vertex];
                    }
                    vertices[offset + face.len()].edge_and_mask[1] =
                        face.iter().map(|&vertex| values[vertex]).sum::<f32>() / face.len() as f32;
                    offset += face.len() + 1;
                }
                Some(vertices)
            } else {
                if self.show_polygon_strain && (changed || refresh_colors || layout_missing) {
                    let layout = self.polygon_layout.get_or_insert_with(|| {
                        PolygonLayout::new(&model.surface, &model.rig.appearance.author_faces)
                    });
                    Some(layout.color(&model.mesh.vertices))
                } else {
                    None
                }
            };
            if show_topology && (changed || refresh_colors || weights_changed || layout_missing) {
                let layout = self.polygon_layout.get_or_insert_with(|| {
                    PolygonLayout::new(&model.surface, &model.rig.appearance.author_faces)
                });
                layout.mark_topology(diagnostic.get_or_insert_with(|| model.mesh.vertices.clone()));
            }
            let upload = diagnostic.as_deref().or_else(|| {
                (changed || refresh_colors || weights_changed).then_some(model.mesh.vertices.as_slice())
            });
            self.skeleton_depth_dirty |= upload.is_some();
            if let Some(vertices) = upload {
                render::upload(&self.renderer, vertices, self.core.as_ref().is_some_and(|core| !core.busy()));
            }
            render::draw(
                ui.painter(),
                rect,
                self.camera.view_projection(rect.aspect_ratio()),
                self.camera.position(),
                render::Display {
                    body: true,
                    opacity: self.skeleton.opacity,
                    grid: self.show_polygon_strain,
                    mask: self.show_chest_mask || weights.is_some(),
                    joint_weights: weights.is_some(),
                    clay: self.anatomy.as_ref().is_some_and(|editor| editor.clay),
                    topology,
                    relief: false,
                    normal_map: model.rig.appearance.reference_normal,
                    animated_folds: model.skin.is_some(),
                    folds_only: model.skin.is_some(),
                    dsn: model.skin.is_some(),
                    strain: false,
                    polygon_strain: self.show_polygon_strain && weights.is_none(),
                    lighting: render::SkinLighting {
                        scattering: false,
                        ..Default::default()
                    },
                },
            );
            let display = self.skeleton;
            let skeleton_depth = !display.in_front && (display.ordinary || display.polygonal);
            let point_depth = self.anatomy.as_ref().is_some_and(anatomy::Editor::needs_surface_point_depth);
            let depth = if display.opacity > 0.0 && (skeleton_depth || point_depth) {
                if let Some(index) = &mut self.skeleton_depth {
                    if self.skeleton_depth_dirty {
                        index.refit_display(&model.mesh);
                    }
                } else {
                    self.skeleton_depth = Some(crate::surface_snap::Index::for_display(&model.mesh));
                }
                self.skeleton_depth_dirty = false;
                self.skeleton_depth.as_ref()
            } else {
                None
            };
            let overlay = skeleton_display::Overlay::new(ui, rect, &self.camera, depth.filter(|_| skeleton_depth));
            if let Some(editor) = &mut self.anatomy {
                let over_dock = response.interact_pointer_pos().is_some_and(|pointer|
                    anatomy::scene_excludes_pointer(rect, pointer, editor.surface_points_active()));
                if anatomy::overlay(editor, model, &overlay, &response, display, &self.geometric_bones,
                    tool == TouchTool::Camera && !over_dock && !editor.surface_points_active()) {
                    ctx.request_repaint();
                }
                if let Some(depth) = depth.filter(|_| point_depth) {
                    editor.surface_points_overlay(ui, &response, model, &self.camera, depth);
                }
                anatomy::scene_hud(ui, rect, &self.camera, editor, model, &mut self.tool);
            } else if display.ordinary {
                for (id, [a, b]) in model.rig.joint_ids.iter().copied().zip(model.rig.bones()) {
                    let active = self.skeleton_part.is_none() && model.joint == Some(id);
                    if display.isolate && !active { continue; }
                    let color = if active { skeleton_display::ACTIVE } else { skeleton_display::JOINT };
                    overlay.line(a, b, if active { 2.5 } else { 1.4 }, color);
                    if display.pivots { overlay.point(b, if active { 4.0 } else { 2.5 }, color); }
                    if display.axes { overlay.axes(model.rig.joint_axes(id), if active { 0.13 } else { 0.07 }); }
                    if display.names { overlay.label(b, &model.rig.joint_label(id), color); }
                }
            }
            if self.anatomy.is_none() && display.polygonal {
                for bone in &self.geometric_bones {
                    let active = self.skeleton_part == Some(bone.name);
                    if display.isolate && !active { continue; }
                    let (origin, rotation) = model.rig.mesh_bone_frame(bone);
                    let point = |index: usize| origin + rotation * Vec3::from_array(bone.vertices[index]);
                    let color = if active { skeleton_display::ACTIVE } else { egui::Color32::GOLD };
                    if display.faces {
                        let fill = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 80);
                        for &ids in &bone.triangles { overlay.face(ids.map(point), fill); }
                    }
                    if display.edges {
                        for &[a, b] in &bone.edges { overlay.line(point(a), point(b), if active { 2.5 } else { 1.6 }, color); }
                    }
                    if display.vertices {
                        for i in 0..bone.vertices.len() { overlay.point(point(i), 2.8, color); }
                    }
                    if display.names {
                        let center = (0..bone.vertices.len()).map(point).sum::<Vec3>() / bone.vertices.len() as f32;
                        overlay.label(center, bone.name, color);
                    }
                }
            }
            if tool == TouchTool::Driver
                && (response.hovered() || model.paint.stroke.is_some())
            {
                if let Some(pos) = ctx.pointer_latest_pos().filter(|p| rect.contains(*p)) {
                    model.paint.cursor(ui, &self.camera, rect, pos, &model.mesh);
                }
            }
        });
        if !self.audit_drives_core && (self.core_dirty || self.core_reset_pending)
            && self.core.as_ref().is_some_and(|core| !core.busy())
            && self.touch_owner.as_ref().is_none_or(|owner| !owner.busy())
            && self.model.as_ref().is_some_and(|model| model.paint.stroke.is_none())
        {
            if let Err(error) = self.submit_pose() {
                self.error = error;
                self.core_dirty = false;
                self.core_reset_pending = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::JointRole;

    #[test]
    fn contact_search_keeps_crossings_outside_the_marked_region() {
        let (rig, imported) = ImportedRig::motion_sample().unwrap();
        let mut contact = BodyContact::new(&rig, &imported);
        let points = [
            Vec3::ZERO, Vec3::X, Vec3::Y,
            Vec3::new(0.2, 0.2, -0.5), Vec3::new(0.2, 0.2, 0.5), Vec3::new(0.45, 0.2, 0.1),
        ];
        let points: Vec<_> = points.into_iter().chain(points.map(|p| p + Vec3::X * 10.0)).collect();
        let surface = Surface { rest: points.clone(), quads: Vec::new(), body_faces: Vec::new() };
        contact.chest_faces = vec![[0, 1, 2], [6, 7, 8]];
        contact.triangles = vec![[3, 4, 5], [9, 10, 11]];
        contact.contact_edges.clear();
        let pairs = |contact: &BodyContact| {
            let mut found = Vec::new();
            contact.crossings(&surface, &points, |a, b| {
                found.push((a, b));
                false
            });
            found
        };
        let expected = vec![([3, 4, 5], [0, 1, 2]), ([9, 10, 11], [6, 7, 8])];
        assert_eq!(pairs(&contact), expected);
        contact.search = contact_search::ContactSearch::new(
            &contact.chest_faces, &[[0, 1, 2]], &[], &surface.rest,
        );
        assert!(contact.search.is_some());
        assert_eq!(pairs(&contact), expected);
    }

    #[test]
    fn stopped_target_keeps_the_genuine_imported_sweep() {
        let (rig, imported) = ImportedRig::motion_sample().unwrap();
        let start = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::new(0.2, 0.2, 0.1),
            Vec3::new(0.2, 0.3, 0.1),
            Vec3::new(0.3, 0.2, 0.1),
        ];
        let surface = Surface {
            rest: start.to_vec(),
            quads: Vec::new(),
            body_faces: Vec::new(),
        };
        let mut contact = BodyContact::new(&rig, &imported);
        contact.chest_faces = vec![[0, 1, 2]];
        contact.triangles = vec![[3, 4, 5]];
        contact.contact_edges.clear();
        contact.contact_mobility = vec![0., 0., 0., 1., 1., 1.];

        let mut initial = start;
        assert_eq!(contact.advance_imported(&surface, &mut initial, true), 0);
        let mut requested = start;
        for point in &mut requested[3..] {
            *point += Vec3::new(0.15, 0., -0.3);
        }
        let mut stopped = requested;
        assert_eq!(contact.advance_imported(&surface, &mut stopped, true), 3);
        for (point, goal) in stopped[3..].iter().zip(&requested[3..]) {
            assert!(point.z.abs() < 1e-6);
            assert_eq!(point.truncate(), goal.truncate());
        }
        for _ in 0..3 {
            let mut held = requested;
            assert_eq!(contact.advance_imported(&surface, &mut held, true), 0);
            assert_eq!(held, stopped);
        }
        let mut yielded_support = requested;
        for point in &mut yielded_support[..3] {
            point.z -= 0.5;
        }
        let clear_target = yielded_support;
        assert_eq!(contact.advance_imported(&surface, &mut yielded_support, true), 0);
        assert_eq!(yielded_support, clear_target);

        let mut withdrawn = start;
        assert_eq!(contact.advance_imported(&surface, &mut withdrawn, true), 0);
        assert_eq!(withdrawn, start);
    }

    #[test]
    fn crossing_depth_uses_the_wound_face_and_rejects_outside_plane_hits() {
        let face = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let edges = [
            Vec3::new(0.2, 0.2, -0.3),
            Vec3::new(0.2, 0.2, 0.1),
            Vec3::new(0.4, 0.2, 0.1),
        ];
        assert!((edge_face_depth(edges, face) - 0.3).abs() < 1e-6);
        assert!((edge_face_depth(edges, [face[0], face[2], face[1]]) - 0.1).abs() < 1e-6);
        assert_eq!(edge_face_depth(edges.map(|p| p + Vec3::X), face), 0.0);
        assert_eq!(edge_face_depth(edges, [Vec3::ZERO; 3]), 0.0);
    }

    fn contact_model() -> (std::path::PathBuf, Model) {
        let path = std::path::PathBuf::from(std::env::var_os("KTF_CONTACT_MODEL").unwrap())
            .with_file_name("жт скелет KTF.glb");
        let (rig, surface) = ImportedRig::load(&path).unwrap();
        let mask = vec![0.0; surface.rest.len()];
        let model = Model {
            paint: PosePaint::default(),
            forearm_stop: None,
            marker_contact: None,
            adaptive: true,
            bindings: rig.tissue_bindings(rig.breast_joints()),
            breasts: rig.breast_joints(),
            gravity: ChestGravity::new(&rig, &surface),
            leg_contact: BodyContact::new(&rig, &surface),
            arms: arm_joints(&rig),
            contact: None,
            skin: None,
            joint: None,
            offsets: vec![Vec3::ZERO; rig.node_count()],
            mesh: BodyMesh::new(&surface, &mask),
            mask,
            rig,
            surface,
        };
        (path, model)
    }

    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL and an IPC backend"]
    fn ipc_imported_pose_progresses_without_crossings_or_excessive_stretch() {
        assert!(crate::ipc_contact::enabled());
        let (_, mut model) = contact_model();
        let shoulder = model.arms[0].unwrap();
        let approach = (1..=8).map(|i| Vec3::new(0.0, -10.0 * i as f32, 0.0));
        let angles = (1..=12).map(|i| -5.0 * i as f32)
            .chain([-61.0, -62.0, -63.0, -64.0, -65.0])
            .chain((14..=24).map(|i| -5.0 * i as f32));
        for request in approach.chain(angles.map(|z| Vec3::new(0.0, -80.0, z))) {
            model.offsets[shoulder] = request;
            let start = std::time::Instant::now();
            model.pose();
            let elapsed = start.elapsed();
            let status = model.leg_contact.ipc_status.borrow();
            assert!(status.contains("RMS"), "IPC failed at {request}: {status}");
            let worker = model.leg_contact.ipc.borrow();
            let points = &worker.as_ref().unwrap().last;
            let quality = model.leg_contact.contact_quality(&model.surface, &model.surface.rest, points);
            let ratio = model.leg_contact.contact_edges.iter().filter_map(|&[a, b]| {
                let rest = model.surface.rest[a].distance(model.surface.rest[b]);
                (rest > 0.008).then(|| points[a].distance(points[b]) / rest)
            }).fold(1.0_f32, f32::max);
            println!("{request}: crossings {}, depth {:.5}, gap {:?}, edge ratio {ratio:.3}, {status}, total {elapsed:?}",
                quality.crossings, quality.signed_depth, quality.surface_gap);
            assert_eq!(quality.crossings, 0, "IPC at {request}");
            assert!(ratio < 4.0, "contact-induced elongation at {request}: {ratio}");
        }
    }

    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL, run with experimental IPC disabled"]
    fn hard_arm_contact_keeps_the_final_mesh_separated() {
        let (path, mut model) = contact_model();
        let shoulder = model.arms[0].unwrap();
        let rest = model.posed_body();
        assert!(!model.leg_contact.crosses_chest(&model.surface, &rest));
        let mut confirmed = 0;
        for angle in [65., 80., 90., 100., 115.] {
            let request = Vec3::new(angle, 0., -angle * 0.5);
            model.offsets[shoulder] = request;
            let unconstrained = model.surface_with_drivers();
            let crosses = model
                .leg_contact
                .crosses_chest(&model.surface, &unconstrained);
            if angle == 100.0 {
                for strength in [0.0, 0.2, 0.5, 1.0] {
                    model.leg_contact.repulsion = strength;
                    let points = model.posed_body();
                    let peak = points
                        .iter()
                        .zip(&unconstrained)
                        .map(|(a, b)| a.distance(*b))
                        .fold(0.0, f32::max);
                    let intersects = model.leg_contact.crosses_chest(&model.surface, &points);
                    println!("repulsion {strength}: peak {peak:.5}; crossing {intersects}");
                    if strength == 0.0 {
                        assert!(points == unconstrained);
                    }
                }
                model.leg_contact.repulsion = 0.2;
            }
            if angle == 80.0 {
                let mut shell = unconstrained.clone();
                let count = crate::tissue_solver::solve_imported_contact(
                    &model.surface.rest,
                    &mut shell,
                    &model.leg_contact.chest_faces,
                    &model.leg_contact.triangles,
                    0.2,
                );
                assert!(count > 0 && shell != unconstrained);
                println!("imported shell active constraints: {count}");
            }
            let requested_pose = model.rig.driver_pose();
            let corrected = model.posed_body();
            assert_eq!(requested_pose, model.rig.driver_pose());
            assert_eq!(model.offsets[shoulder], request);
            assert!(
                !model.leg_contact.crosses_chest(&model.surface, &corrected),
                "intersection at {angle}"
            );

            if crosses {
                confirmed += 1;
            }
            println!("shoulder {angle}: intersection before correction = {crosses}");
        }
        assert!(confirmed > 0);
        model.offsets[shoulder] = Vec3::ZERO;
        assert!(model.posed_body() == rest);
        // Reproduce the deep cross-body position from the viewer.
        let requested = Vec3::new(140.0, 20.0, -60.0);
        model.offsets[shoulder] = requested;
        model.rig.evaluate(None, 0.0, &model.offsets);
        let raw_pose = model.rig.driver_pose();
        let corrected = model.posed_body();
        assert_ne!(model.rig.driver_pose(), raw_pose, "rib proxy never engaged");
        assert_eq!(model.offsets[shoulder], requested);
        assert!(!model.leg_contact.crosses_chest(&model.surface, &corrected));
        assert_eq!(model.posed_body(), corrected);

        // KTF-TEST KTF-025: opt-in export for independent native CCD on the same patches.
        if let Some(directory) = std::env::var_os("KTF_IPC_SNAPSHOTS") {
            let directory = std::path::PathBuf::from(directory);
            std::fs::create_dir_all(&directory).unwrap();
            model.offsets[shoulder] = Vec3::new(0.0, -80.0, -60.0);
            let clear_start = model.posed_body();
            let mut samples = Vec::new();
            for angle in [-62.5, -65.0, -120.0] {
                model.offsets[shoulder] = Vec3::new(0.0, -80.0, angle);
                samples.push(model.surface_with_drivers());
            }
            let xyz = |points: &[Vec3]| points.iter().map(|p| p.to_array()).collect::<Vec<_>>();
            for (name, from, to) in [
                ("z60-to-z62_5", &clear_start, &samples[0]),
                ("z60-to-z65", &clear_start, &samples[1]),
                ("z65-to-z120", &samples[1], &samples[2]),
            ] {
                let snapshot = serde_json::json!({
                    "rest": xyz(&model.surface.rest), "start": xyz(from), "goal": xyz(to),
                    "chest": model.leg_contact.chest_faces, "limb": model.leg_contact.triangles,
                    "adjacent": model.leg_contact.contact_edges,
                });
                let file = std::fs::File::create(directory.join(format!("{name}.json"))).unwrap();
                serde_json::to_writer(file, &snapshot).unwrap();
            }
        }

        // Compare the viewer's history-dependent solve directly with the static path.
        model.offsets[shoulder] = Vec3::ZERO;
        let mut neutral = model.surface_with_drivers();
        model
            .leg_contact
            .advance_imported(&model.surface, &mut neutral, false);
        for y in (1..=16).map(|step| -5.0 * step as f32) {
            model.offsets[shoulder] = Vec3::new(0.0, y, 0.0);
            let mut p = model.surface_with_drivers();
            model
                .leg_contact
                .advance_imported(&model.surface, &mut p, true);
        }
        for z in (0..=24).map(|step| -5.0 * step as f32) {
            model.offsets[shoulder] = Vec3::new(0.0, -80.0, z);
            let mut p = model.surface_with_drivers();
            let start = std::time::Instant::now();
            let hits = model
                .leg_contact
                .advance_imported(&model.surface, &mut p, true);
            let time = start.elapsed();
            let ratio = model
                .leg_contact
                .contact_edges
                .iter()
                .filter_map(|&[a, b]| {
                    let rest = model.surface.rest[a].distance(model.surface.rest[b]);
                    (rest > 0.008).then(|| p[a].distance(p[b]) / rest)
                })
                .fold(1.0_f32, f32::max);
            let residual = model
                .leg_contact
                .contact_quality(&model.surface, &neutral, &p);
            let sweeps = if hits > 0 { 6 } else { 0 };
            println!("KTF-024 Z={z}: hits {hits}, CCD iterations {sweeps}, fallback iterations {}, crossings {}, depth {:.5}, edge ratio {ratio:.3}, time {time:?}", model.leg_contact.fallback_iterations.get(), residual.crossings, residual.signed_depth);
            assert!(p.iter().all(|p| p.is_finite()));
        }

        // KTF-TEST KTF-001: the reported approach must not tear the axillary surface.
        for z in [-90.0, -105.0, -115.0, -120.0, -125.0] {
            model.offsets[shoulder] = Vec3::new(0.0, -80.0, z);
            model.leg_contact.fallback_iterations.set(0);
            let start = std::time::Instant::now();
            let points = model.posed_body();
            let elapsed = start.elapsed();
            let ratio = model
                .leg_contact
                .contact_edges
                .iter()
                .filter_map(|&[a, b]| {
                    let length = model.surface.rest[a].distance(model.surface.rest[b]);
                    (length > 0.008).then(|| points[a].distance(points[b]) / length)
                })
                .fold(1.0_f32, f32::max);
            println!(
                "KTF-001 Z={z}: edge ratio {ratio:.3}, crossings {}, separation estimate {:.5}, signed depth {:.5}, surface gap {:?}, stretch excess {:.5}, fallback iterations {}, time {elapsed:?}",
                model.leg_contact.contact_quality.get().crossings, model.leg_contact.contact_quality.get().overlap,
                model.leg_contact.contact_quality.get().signed_depth, model.leg_contact.contact_quality.get().surface_gap, model.leg_contact.contact_quality.get().strain_excess,
                model.leg_contact.fallback_iterations.get()
            );
            assert!(points.iter().all(|p| p.is_finite()));
            if z == -120.0 {
                assert!(
                    ratio < 4.0,
                    "contact-induced elongation at the reported pose: {ratio}"
                );
                assert_eq!(model.leg_contact.contact_quality.get().crossings, 0);
            }
        }

        let (dense_rig, dense) =
            ImportedRig::load(&path.with_file_name("жт скелет KTF Detail.glb")).unwrap();
        model.arms = arm_joints(&dense_rig);
        model.breasts = dense_rig.breast_joints();
        model.bindings = dense_rig.tissue_bindings(model.breasts);
        model.offsets = vec![Vec3::ZERO; dense_rig.node_count()];
        model.offsets[model.arms[0].unwrap()] = Vec3::new(100., 0., -50.);
        model.gravity = ChestGravity::new(&dense_rig, &dense);
        model.leg_contact = BodyContact::new(&dense_rig, &dense);
        model.surface = dense;
        model.rig = dense_rig;
        let dense_points = model.posed_body();
        let dense_crosses = model
            .leg_contact
            .crosses_chest(&model.surface, &dense_points);
        println!("detail shell, strong compression: crossing {dense_crosses}");
        assert!(!dense_crosses);
    }
    #[test]
    fn driver_brush_respects_pressure_pose_and_relief_layer() {
        let fixture = || {
            let (rig, surface) = ImportedRig::motion_sample().unwrap();
            let joint = rig.retarget().joints[JointRole::LeftShin as usize].unwrap();
            let mask = vec![0.; surface.rest.len()];
            let mut m = Model {
                mesh: BodyMesh::new(&surface, &mask),
                offsets: vec![Vec3::ZERO; rig.node_count()],
                joint: Some(joint),
                paint: Default::default(),
                forearm_stop: None,
                marker_contact: None,
                adaptive: false,
                bindings: rig.tissue_bindings(rig.breast_joints()),
                breasts: rig.breast_joints(),
                gravity: ChestGravity::new(&rig, &surface),
                leg_contact: BodyContact::new(&rig, &surface),
                arms: arm_joints(&rig),
                contact: None,
                skin: None,
                mask,
                surface,
                rig,
            };
            for (i, s) in m.paint.layers.iter_mut().enumerate() {
                s.bind(&m.surface, i as u64, m.rig.joint_ids.len());
                s.brush = Brush::Inflate;
                s.radius = 0.45;
                s.strength = 1.;
            }
            m.pose();
            m
        };
        let advance_to_bend = |m: &mut Model| {
            m.offsets[m.joint.unwrap()].x = 80.0;
            m.pose();
        };
        let stroke = |m: &mut Model, eye, f| {
            m.start_paint(eye, -Vec3::Z);
            assert!(m.paint.stroke.is_some());
            m.preview_paint(eye, -Vec3::Z, f, 0.04);
            m.finish_paint(true);
        };

        // KTF-TEST Compare all pressures after the same number of solver steps.
        // IPC carries velocities, so undo followed by a new stroke is a different trial.
        let mut control = fixture();
        let neutral = control.posed_body();
        advance_to_bend(&mut control);
        let bent = control.posed_body();
        let front = bent.iter().max_by(|a, b| a.z.total_cmp(&b.z)).unwrap();
        let eye = *front + Vec3::Z * 2.;
        stroke(&mut control, eye, 0.0);
        assert!(control.paint.layers[0].drivers.is_empty());
        assert_eq!(control.posed_body(), bent);
        control.pose();
        let base = control.posed_body();
        let peak = |p: &[Vec3]| p.iter().zip(&base)
            .map(|(a, b)| a.distance(*b)).fold(0., f32::max);
        let mut low = fixture();
        advance_to_bend(&mut low);
        stroke(&mut low, eye, 0.25);
        let low = peak(&low.posed_body());
        assert!(low > 0.0001, "low-force response {low}");
        let mut high = fixture();
        advance_to_bend(&mut high);
        stroke(&mut high, eye, 1.);
        let high_peak = peak(&high.posed_body());
        assert!(high_peak > low * 2., "high-force response {high_peak}, low {low}");

        let joint = high.joint.unwrap();
        high.offsets[joint] = Vec3::ZERO;
        // Neutral pose is a new replay from the same checkpoint as the control.
        high.leg_contact.ipc.replace(None);
        high.pose();
        assert_eq!(neutral, high.posed_body());
        assert!(high.paint.layers[0].undo());
        assert!(high.paint.layers[0].redo());
        assert!(high.paint.layers[0].undo());

        let normals: Vec<_> = control.mesh.vertices.iter().map(|v| v.normal).collect();
        control.paint.relief = true;
        stroke(&mut control, eye, 1.);
        assert_eq!(base, control.posed_body());
        assert!(control.mesh.vertices.iter().zip(normals).any(|(v, n)| v.normal != n));
    }
    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL"]
    fn adaptive_tissue_weights_change_loaded_pose_reversibly() {
        let path = std::path::PathBuf::from(std::env::var_os("KTF_CONTACT_MODEL").unwrap())
            .with_file_name("жт скелет KTF.glb");
        let (rig, surface) = ImportedRig::load(&path).unwrap();
        let mask = vec![0.0; surface.rest.len()];
        let mut model = Model {
            paint: PosePaint::default(),
            forearm_stop: None,
            marker_contact: None,
            adaptive: false,
            bindings: rig.tissue_bindings(rig.breast_joints()),
            breasts: rig.breast_joints(),
            gravity: ChestGravity::new(&rig, &surface),
            contact: None,
            leg_contact: BodyContact::new(&rig, &surface),
            arms: arm_joints(&rig),
            skin: None,
            mesh: BodyMesh::new(&surface, &mask),
            mask,
            offsets: vec![Vec3::ZERO; rig.node_count()],
            joint: None,
            rig,
            surface,
        };
        let rest = model.posed_body();
        model.adaptive = true;
        assert!(rest == model.posed_body());
        let j = model.arms[0].unwrap();
        let tissue = model.breasts[1].unwrap();
        model.offsets[tissue].x = 18.0;
        model.offsets[j] = Vec3::new(80., 0., -40.);
        model.adaptive = false;
        let fixed = model.posed_body();
        model.adaptive = true;
        let adjusted = model.posed_body();
        let peak = fixed
            .iter()
            .zip(&adjusted)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0, f32::max);
        println!("adaptive vs fixed peak {peak}");
        assert!(peak > 1e-6 && peak < 0.05);
        model.adaptive = false;
        assert!(fixed == model.posed_body());
        model.offsets[tissue] = Vec3::ZERO;
        model.offsets[j] = Vec3::ZERO;
        model.adaptive = true;
        assert!(rest == model.posed_body());
    }
    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL"]
    fn authored_breast_driver_moves_the_weighted_surface() {
        let path = std::env::var_os("KTF_CONTACT_MODEL").unwrap();
        let (original, _) = ImportedRig::load(std::path::Path::new(&path)).unwrap();
        assert_eq!(original.breast_joints(), [None, None]);
        let prepared = std::path::Path::new(&path).with_file_name("жт скелет KTF.glb");
        let (mut rig, _) = ImportedRig::load(&prepared).unwrap();
        let [Some(r), Some(l)] = rig.breast_joints() else {
            panic!("missing breast deform joints")
        };
        let base = rig.evaluate(None, 0., &[]);
        for joint in [r, l] {
            let p = rig.evaluate_with_drivers(None, 0., &[], None, &[(joint, -0.03)]);
            let peak = base
                .iter()
                .zip(&p)
                .map(|(a, b)| a.y - b.y)
                .fold(0.0, f32::max);
            assert!(peak > 0.01 && peak < 0.0301);
        }
        assert_eq!(base, rig.evaluate(None, 0., &[]));
    }
    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL"]
    fn arm_contact_onset() {
        let path = std::env::var_os("KTF_CONTACT_MODEL").unwrap();
        let (mut rig, surface) = ImportedRig::load(std::path::Path::new(&path)).unwrap();
        let map = rig.retarget();
        let joint = map.joints[JointRole::LeftUpperArm as usize].unwrap();
        let contact = BodyContact::new(&rig, &surface);
        let gravity = ChestGravity::new(&rig, &surface);
        let mut offset = vec![Vec3::ZERO; rig.node_count()];
        let mut onset = None;
        for angle in 0..=85 {
            offset[joint] = Vec3::new(1., 0., -0.5) * angle as f32;
            let mut p = rig.evaluate(None, 0., &offset);
            gravity.apply(&mut p);
            let mut q = p.clone();
            contact.apply(&surface, &mut q);
            let peak = p
                .iter()
                .zip(&q)
                .zip(&contact.chest)
                .filter(|(_, (_, w))| *w > 0.05)
                .map(|((a, b), _)| a.distance(*b))
                .fold(0.0, f32::max);
            if angle == 0 {
                assert!(peak < 1e-6);
            }
            if peak > 0.0005 {
                onset = Some(angle);
                break;
            }
        }
        println!("onset above 0.0005 KTF: {onset:?}");
        // The narrow contact band first reaches the fixture at 73 degrees.
        assert!(onset.is_some_and(|a| a <= 73));
    }
    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL"]
    fn upper_arm_compresses_chest_on_import() {
        let path = std::env::var_os("KTF_CONTACT_MODEL").unwrap();
        let (mut rig, surface) = ImportedRig::load(std::path::Path::new(&path)).unwrap();
        let map = rig.retarget();
        let chest = rig.chest_softness(&map, &surface.rest);
        let joint = map.joints[JointRole::LeftUpperArm as usize].unwrap();
        let contact = BodyContact::new(&rig, &surface);
        let mut offsets = vec![Vec3::ZERO; rig.node_count()];
        let mut peak = 0;
        for axis in [
            Vec3::Z,
            Vec3::X,
            Vec3::Y,
            Vec3::new(1., 0., 0.5),
            Vec3::new(0.5, 0., 1.),
            Vec3::new(-0.5, 0., 1.),
            Vec3::new(1., 0., -0.5),
            Vec3::new(0., 0.5, 1.),
            Vec3::new(0., -0.5, 1.),
        ] {
            for angle in [0., 60., 80., 100., -60., -80., -100.] {
                offsets[joint] = axis * angle;
                let p = rig.evaluate(None, 0., &offsets);
                let mut deformed = p.clone();
                contact.apply(&surface, &mut deformed);
                if offsets[joint] == Vec3::new(80., 0., -40.) {
                    let mut rigid_spacing = BodyContact::new(&rig, &surface);
                    rigid_spacing.relax_chest = false;
                    let mut unrelaxed = p.clone();
                    rigid_spacing.apply(&surface, &mut unrelaxed);
                    let stretch_energy = |positions: &[Vec3]| {
                        contact
                            .chest_edges
                            .iter()
                            .enumerate()
                            .flat_map(|(i, edges)| {
                                let weight = contact.chest[i].1;
                                let posed = &p;
                                edges
                                    .iter()
                                    .filter(move |&&(j, _)| j > i && weight > 0.0)
                                    .map(move |&(j, rest)| {
                                        let initial = posed[i].distance(posed[j]);
                                        ((positions[i].distance(positions[j]) - initial)
                                            / rest.max(0.008))
                                        .powi(2)
                                            * weight
                                    })
                            })
                            .sum::<f32>()
                    };
                    let before_energy = stretch_energy(&unrelaxed);
                    let after_energy = stretch_energy(&deformed);
                    println!("chest edge strain energy {before_energy:.5} -> {after_energy:.5}");
                    assert!(after_energy < before_energy * 0.97);
                    let limb_peak = p
                        .iter()
                        .zip(&deformed)
                        .zip(&contact.limb_neighbors)
                        .filter(|(_, edges)| !edges.is_empty())
                        .map(|((a, b), _)| a.distance(*b))
                        .fold(0.0, f32::max);
                    let chest_peak = p
                        .iter()
                        .zip(&deformed)
                        .zip(&chest)
                        .filter(|(_, w)| **w > 0.3)
                        .map(|((a, b), _)| a.distance(*b))
                        .fold(0.0, f32::max);
                    println!("bilateral contact: arm {limb_peak:.5}, chest {chest_peak:.5}");
                    assert!(limb_peak > 0.0005 && limb_peak < chest_peak);
                    let mut softer_contact = BodyContact::new(&rig, &surface);
                    softer_contact.chest_pressure = 1.8;
                    let mut softer = p.clone();
                    softer_contact.apply(&surface, &mut softer);
                    let displacement = |points: &[Vec3]| {
                        p.iter()
                            .zip(points)
                            .zip(&chest)
                            .map(|((a, b), w)| a.distance(*b) * w)
                            .sum::<f32>()
                    };
                    assert!(displacement(&softer) > displacement(&deformed) * 1.1);
                    let mut baseline = BodyContact::new(&rig, &surface);
                    baseline.chest.fill((0, 0.0));
                    let mut indented = p.clone();
                    baseline.apply(&surface, &mut indented);
                    let mut peaks = [0.0_f32; 2];
                    for (i, (&a, &b)) in deformed.iter().zip(&indented).enumerate() {
                        let (side, w) = contact.chest[i];
                        if w > 0.0 {
                            peaks[side] = peaks[side].max(a.y - b.y);
                        }
                    }
                    println!("upper chest lift, right/left {peaks:?}");
                    assert!(peaks[1] > 0.001 && peaks[0] < 1e-6);
                }
                let count = p
                    .iter()
                    .zip(&deformed)
                    .zip(&chest)
                    .filter(|((a, b), w)| **w > 0.12 && a.distance(**b) > 0.001)
                    .count();
                if angle == 0. {
                    assert_eq!(count, 0);
                }
                if count > peak {
                    peak = count;
                    println!("shoulder {axis:?} {angle}: {count} chest vertices");
                }
            }
        }
        assert!(peak > 10);
    }
    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL"]
    fn chest_gravity_is_local_and_reversible_on_import() {
        let path = std::env::var_os("KTF_CONTACT_MODEL").unwrap();
        let (mut rig, surface) = ImportedRig::load(std::path::Path::new(&path)).unwrap();
        let base = rig.evaluate(None, 0.0, &vec![Vec3::ZERO; rig.node_count()]);
        let mut g = ChestGravity::new(&rig, &surface);
        let mut posed = base.clone();
        g.apply(&mut posed);
        let mut peak = 0.0_f32;
        let mut changed = 0;
        for ((a, b), w) in base.iter().zip(&posed).zip(&g.weights) {
            assert_eq!((a.x, a.z), (b.x, b.z));
            if *w == 0.0 {
                assert_eq!(a, b);
            }
            if a.y > b.y {
                changed += 1;
            }
            peak = peak.max(a.y - b.y);
        }
        assert!(peak > 0.001 && peak <= g.travel * g.strength + 1e-6);
        println!("chest gravity: {changed} vertices, peak {peak:.5} KTF units");
        g.strength = 0.0;
        let mut neutral = base.clone();
        g.apply(&mut neutral);
        assert_eq!(neutral, base);
    }
    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL FBX fixture"]
    fn imported_leg_contact_pose_sweep() {
        let path = std::env::var_os("KTF_CONTACT_MODEL").unwrap();
        let (mut rig, surface) = ImportedRig::load(std::path::Path::new(&path)).unwrap();
        assert!(arm_joints(&rig).iter().all(Option::is_some));
        let contact = BodyContact::new(&rig, &surface);
        let j = rig.retarget().joints[JointRole::LeftShin as usize].unwrap();
        let mut offsets = vec![Vec3::ZERO; rig.node_count()];
        let mut peak = 0;
        for angle in [0., 90., 120., 140., 155., 165., 0.] {
            offsets[j].x = angle;
            let p = rig.evaluate(None, 0., &offsets);
            let mut compressed = p.clone();
            contact.apply(&surface, &mut compressed);
            let count = p
                .iter()
                .zip(&compressed)
                .filter(|(a, b)| a.distance_squared(**b) > 1e-10)
                .count();
            println!("knee {angle}: {count} displaced vertices");
            if angle == 0. {
                assert_eq!(count, 0);
            }
            peak = peak.max(count);
        }
        assert!(peak > 0);
    }
    #[test]
    fn bent_knee_skin_layer_preserves_every_render_position() {
        let (rig, surface) = ImportedRig::motion_sample().unwrap();
        let joint = rig.retarget().joints[JointRole::LeftShin as usize].unwrap();
        let mask = vec![0.0; surface.rest.len()];
        let mut model = Model {
            mesh: BodyMesh::new(&surface, &mask),
            offsets: vec![Vec3::ZERO; rig.node_count()],
            joint: Some(joint),
            paint: PosePaint::default(),
            forearm_stop: None,
            marker_contact: None,
            adaptive: true,
            bindings: rig.tissue_bindings(rig.breast_joints()),
            breasts: rig.breast_joints(),
            gravity: ChestGravity::new(&rig, &surface),
            leg_contact: BodyContact::new(&rig, &surface),
            arms: arm_joints(&rig),
            contact: None,
            skin: None,
            mask,
            surface,
            rig,
        };
        model.offsets[joint].x = 90.0;
        model.pose();
        let reference: Vec<_> = model.mesh.vertices.iter().map(|v| v.position).collect();
        model.set_skin(true);
        model.refresh_published_mesh();
        for _ in 0..30 {
            model.advance_skin(1.0 / 60.0);
        }
        assert!(model
            .skin
            .as_ref()
            .unwrap()
            .normals
            .samples
            .iter()
            .any(|s| s.pack(Vec3::ZERO).strain[0] != [0; 4]));
        assert!(model
            .mesh
            .vertices
            .iter()
            .map(|v| v.position)
            .eq(reference.iter().copied()));
        model.set_skin(false);
        model.refresh_published_mesh();
        assert!(model.mesh.vertices.iter().map(|v| v.position).eq(reference));
    }
}
