use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap},
    ops::Range,
};

use glam::{Vec2, Vec3};

use crate::data::{closest_on_face, Surface};

#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    fn of(points: [Vec3; 3]) -> Self {
        let [a, b, c] = points;
        Self {
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        }
    }
    fn union(self, b: Self) -> Self {
        Self {
            min: self.min.min(b.min),
            max: self.max.max(b.max),
        }
    }
    fn distance(self, p: Vec3) -> f32 {
        (self.min - p)
            .max(p - self.max)
            .max(Vec3::ZERO)
            .length_squared()
    }
    fn ray(self, p: Vec3, d: Vec3, limit: f32) -> Option<f32> {
        let (mut start, mut end) = (0_f32, limit);
        for i in 0..3 {
            if d[i].abs() < 1e-8 {
                if p[i] < self.min[i] - 1e-6 || p[i] > self.max[i] + 1e-6 {
                    return None;
                }
            } else {
                let a = (self.min[i] - 1e-6 - p[i]) / d[i];
                let b = (self.max[i] + 1e-6 - p[i]) / d[i];
                start = start.max(a.min(b));
                end = end.min(a.max(b));
                if end < start {
                    return None;
                }
            }
        }
        Some(start)
    }
}

struct Face {
    points: [Vec3; 3],
    normal: Vec3,
    center: Vec3,
    bounds: Bounds,
}
enum Children {
    Leaf(Range<usize>),
    Branch(usize, usize),
}
struct Node {
    bounds: Bounds,
    children: Children,
}

pub(crate) struct Index {
    faces: Vec<Face>,
    links: Vec<Vec<usize>>,
    order: Vec<usize>,
    nodes: Vec<Node>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Hit {
    pub face: usize,
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
}
pub(crate) struct Patch {
    allowed: Vec<bool>,
}

impl Patch {
    pub(crate) fn from_mask(allowed: Vec<bool>) -> Self {
        Self { allowed }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Visit(f32, usize);
impl Eq for Visit {}
impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| self.1.cmp(&other.1))
    }
}

impl Index {
    pub(crate) fn new(surface: &Surface) -> Self {
        let mut faces = Vec::new();
        let mut links = Vec::<Vec<usize>>::new();
        let mut edges = HashMap::new();
        for polygon in surface.faces() {
            for pair in polygon[1..].windows(2) {
                let ids = [polygon[0], pair[0], pair[1]];
                let points = ids.map(|i| surface.rest[i]);
                let [a, b, c] = points;
                let Some(normal) = (b - a).cross(c - a).try_normalize() else {
                    continue;
                };
                let face = faces.len();
                faces.push(Face {
                    points,
                    normal,
                    center: (a + b + c) / 3.,
                    bounds: Bounds::of(points),
                });
                links.push(Vec::new());
                for [a, b] in [[ids[0], ids[1]], [ids[1], ids[2]], [ids[2], ids[0]]] {
                    let entry = edges.entry([a.min(b), a.max(b)]).or_insert(face);
                    if *entry != face {
                        links[*entry].push(face);
                        links[face].push(*entry);
                    }
                }
            }
        }
        let count = faces.len();
        let mut index = Self {
            faces,
            links,
            order: (0..count).collect(),
            nodes: Vec::new(),
        };
        if count > 0 {
            index.build(0..count);
        }
        index
    }

    // KTF-DESIGN: this index uses the displayed triangles, including face centers,
    // with no patch adjacency. Refit only when the viewer publishes new positions.
    pub(crate) fn for_display(mesh: &crate::body_mesh::BodyMesh) -> Self {
        Self::from_display_faces(
            mesh.indices
                .chunks_exact(3)
                .map(|indices| Self::display_face(mesh, indices)),
            false,
        )
    }

    pub(crate) fn for_rest_display(surface: &Surface) -> Self {
        // Match BodyMesh's edge-and-centroid triangle order without allocating render vertices.
        let faces = surface.faces().flat_map(|face| {
            let center = face.iter().map(|&id| surface.rest[id]).sum::<Vec3>() / face.len() as f32;
            face.iter().zip(face.iter().cycle().skip(1)).map(move |(&a, &b)| {
                Self::display_face_from_points([surface.rest[a], surface.rest[b], center])
            })
        });
        Self::from_display_faces(faces, true)
    }

    fn from_display_faces(faces: impl Iterator<Item = Face>, rest: bool) -> Self {
        let faces: Vec<_> = faces.collect();
        let order: Vec<_> = (0..faces.len())
            .filter(|&i| !rest || faces[i].normal != Vec3::ZERO)
            .collect();
        let mut index = Self {
            order,
            faces,
            links: Vec::new(),
            nodes: Vec::new(),
        };
        if !index.order.is_empty() {
            index.build(0..index.order.len());
        }
        index
    }

    pub(crate) fn triangle(&self, id: usize) -> Option<[Vec3; 3]> {
        self.faces.get(id).map(|face| face.points)
    }

    fn display_face(mesh: &crate::body_mesh::BodyMesh, indices: &[u32]) -> Face {
        Self::display_face_from_points(
            [0, 1, 2].map(|i| Vec3::from(mesh.vertices[indices[i] as usize].position)),
        )
    }

    fn display_face_from_points(points: [Vec3; 3]) -> Face {
        let [a, b, c] = points;
        Face {
            points,
            normal: (b - a).cross(c - a).normalize_or_zero(),
            center: (a + b + c) / 3.,
            bounds: Bounds::of(points),
        }
    }

    pub(crate) fn for_contact_triangles(triangles: &[[usize; 3]], positions: &[Vec3]) -> Self {
        Self::from_display_faces(
            triangles.iter().map(|ids| Self::display_face_from_points(ids.map(|i| positions[i]))),
            true,
        )
    }

    pub(crate) fn refit_contact_triangles(&mut self, triangles: &[[usize; 3]], positions: &[Vec3]) {
        debug_assert_eq!(self.faces.len(), triangles.len());
        for (face, ids) in self.faces.iter_mut().zip(triangles) {
            *face = Self::display_face_from_points(ids.map(|i| positions[i]));
        }
        self.refit_bounds();
    }

    pub(crate) fn refit_display(&mut self, mesh: &crate::body_mesh::BodyMesh) {
        debug_assert_eq!(self.faces.len() * 3, mesh.indices.len());
        for (face, indices) in self.faces.iter_mut().zip(mesh.indices.chunks_exact(3)) {
            *face = Self::display_face(mesh, indices);
        }
        self.refit_bounds();
    }

    fn refit_bounds(&mut self) {
        for i in (0..self.nodes.len()).rev() {
            self.nodes[i].bounds = match &self.nodes[i].children {
                Children::Branch(a, b) => self.nodes[*a].bounds.union(self.nodes[*b].bounds),
                Children::Leaf(range) => self.order[range.clone()]
                    .iter()
                    .map(|&face| self.faces[face].bounds)
                    .reduce(Bounds::union)
                    .unwrap(),
            };
        }
    }

    fn build(&mut self, range: Range<usize>) -> usize {
        let bounds = self.order[range.clone()]
            .iter()
            .map(|&i| self.faces[i].bounds)
            .reduce(Bounds::union)
            .unwrap();
        let index = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            children: Children::Leaf(range.clone()),
        });
        if range.len() > 8 {
            let size = bounds.max - bounds.min;
            let axis = size.max_position();
            let middle = range.len() / 2;
            self.order[range.clone()].select_nth_unstable_by(middle, |&a, &b| {
                self.faces[a].center[axis].total_cmp(&self.faces[b].center[axis])
            });
            let split = range.start + middle;
            let first = self.build(range.start..split);
            let second = self.build(split..range.end);
            self.nodes[index].children = Children::Branch(first, second);
        }
        index
    }

    pub(crate) fn patch(&self, seed: Hit, radius: f32) -> Patch {
        let mut distance = vec![f32::INFINITY; self.faces.len()];
        let mut queue = BinaryHeap::from([Visit(0., seed.face)]);
        distance[seed.face] = 0.;
        while let Some(Visit(d, a)) = queue.pop() {
            if d > distance[a] {
                continue;
            }
            for &b in &self.links[a] {
                let next = d + self.faces[a].center.distance(self.faces[b].center);
                // KTF-INVARIANT KTF-046: lock the gesture to the connected
                // patch and side captured at its beginning.
                if next <= radius
                    && next < distance[b]
                    && seed.normal.dot(self.faces[b].normal) > 0.15
                {
                    distance[b] = next;
                    queue.push(Visit(next, b));
                }
            }
        }
        Patch {
            allowed: distance.into_iter().map(f32::is_finite).collect(),
        }
    }

    pub(crate) fn nearest(&self, p: Vec3, limit: f32, patch: Option<&Patch>) -> Option<Hit> {
        self.query(p, None, limit, patch)
    }
    pub(crate) fn ray(
        &self,
        p: Vec3,
        direction: Vec3,
        limit: f32,
        patch: Option<&Patch>,
    ) -> Option<Hit> {
        self.query(p, direction.try_normalize().map(Some)?, limit, patch)
    }

    fn query(&self, p: Vec3, ray: Option<Vec3>, limit: f32, patch: Option<&Patch>) -> Option<Hit> {
        if self.nodes.is_empty() || !p.is_finite() || limit < 0. {
            return None;
        }
        let mut result: Option<Hit> = None;
        let mut stack = [0_usize; 64]; // Median splits fit within usize's bit width.
        let mut used = 1;
        let bound = |b: Bounds, best| match ray {
            Some(d) => b.ray(p, d, best),
            None => {
                let d = b.distance(p);
                (d <= best * best).then_some(d)
            }
        };
        while used > 0 {
            used -= 1;
            let node = &self.nodes[stack[used]];
            let best = result.map_or(limit, |h| h.distance);
            if bound(node.bounds, best).is_none() {
                continue;
            }
            match &node.children {
                Children::Branch(a, b) => {
                    match (
                        bound(self.nodes[*a].bounds, best),
                        bound(self.nodes[*b].bounds, best),
                    ) {
                        (Some(x), Some(y)) => {
                            let (near, far) = if x <= y { (*a, *b) } else { (*b, *a) };
                            stack[used] = far;
                            stack[used + 1] = near;
                            used += 2;
                        }
                        (Some(_), None) => {
                            stack[used] = *a;
                            used += 1;
                        }
                        (None, Some(_)) => {
                            stack[used] = *b;
                            used += 1;
                        }
                        (None, None) => {}
                    }
                }
                Children::Leaf(range) => {
                    for &face in &self.order[range.clone()] {
                        if patch.is_some_and(|region| !region.allowed[face]) {
                            continue;
                        }
                        let f = &self.faces[face];
                        let [a, b, c] = f.points;
                        let (point, distance) = if let Some(r) = ray {
                            // Start a hair behind the probe so a point already on
                            // the surface also counts in directional projection.
                            let Some((t, _)) =
                                crate::physics::ray_triangle(p - r * 1e-6, r, a, b, c)
                            else {
                                continue;
                            };
                            (p + r * (t - 1e-6), (t - 1e-6).abs())
                        } else {
                            let q = closest_on_face(p, a, b, c, f.normal);
                            (q, q.distance(p))
                        };
                        if distance <= result.map_or(limit, |h| h.distance) {
                            result = Some(Hit {
                                face,
                                point,
                                normal: f.normal,
                                distance,
                            });
                        }
                    }
                }
            }
        }
        result
    }

    pub(crate) fn project(
        &self,
        point: Vec3,
        axis: Option<Vec3>,
        limit: f32,
        patch: &Patch,
    ) -> Option<Hit> {
        match axis {
            None => self.nearest(point, limit, Some(patch)),
            Some(d) => [d, -d]
                .into_iter()
                .filter_map(|dir| self.ray(point, dir, limit, Some(patch)))
                .min_by(|a, b| a.distance.total_cmp(&b.distance)),
        }
    }
}

// Triangle tests ignore only contacts on explicitly shared vertices/edges.
pub(crate) fn valid_geometry(points: &[Vec3], triangles: &[[usize; 3]]) -> bool {
    if points.iter().any(|p| !p.is_finite()) {
        return false;
    }
    for (i, &a) in triangles.iter().enumerate() {
        let p = a.map(|v| points[v]);
        let ab = p[1] - p[0];
        let ac = p[2] - p[0];
        let cross = ab.cross(ac);
        let edge_sq = ab
            .length_squared()
            .max(ac.length_squared())
            .max(p[1].distance_squared(p[2]));
        if cross.length() <= 1e-6 * edge_sq.max(1e-6) {
            return false;
        }
        let p_bounds = Bounds::of(p);
        for &b in &triangles[..i] {
            let q = b.map(|v| points[v]);
            let bounds = Bounds::of(q);
            if (p_bounds.min - bounds.max)
                .max(bounds.min - p_bounds.max)
                .max_element()
                > 1e-6
            {
                continue;
            }
            let shared = a.iter().filter(|id| b.contains(id)).count();
            if shared == 3 {
                return false;
            }
            let n = cross.normalize();
            if q.iter().all(|x| (*x - p[0]).dot(n).abs() < 1e-6) {
                let axis = n.abs().max_position();
                let flat = |v: Vec3| Vec2::new(v[(axis + 1) % 3], v[(axis + 2) % 3]);
                if coplanar_overlap(p.map(flat), q.map(flat), a, b) {
                    return false;
                }
            } else if shared < 2 && (cuts_triangle(p, q, a, b) || cuts_triangle(q, p, b, a)) {
                return false;
            }
        }
    }
    true
}

fn cuts_triangle(p: [Vec3; 3], q: [Vec3; 3], a: [usize; 3], b: [usize; 3]) -> bool {
    let n = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or_zero();
    for i in 0..3 {
        let j = (i + 1) % 3;
        if b.contains(&a[i]) && b.contains(&a[j]) {
            continue;
        }
        let (x, y) = ((p[i] - q[0]).dot(n), (p[j] - q[0]).dot(n));
        let delta = x - y;
        if delta.abs() < 1e-9 {
            if x.abs() < 1e-6 && y.abs() < 1e-6 {
                let axis = n.abs().max_position();
                let flat = |v: Vec3| Vec2::new(v[(axis + 1) % 3], v[(axis + 2) % 3]);
                let target = q.map(flat);
                if inside_2d(flat((p[i] + p[j]) * 0.5), target)
                    || (0..3).any(|k| {
                        segment_overlap(
                            [flat(p[i]), flat(p[j])],
                            [target[k], target[(k + 1) % 3]],
                            [a[i], a[j]],
                            [b[k], b[(k + 1) % 3]],
                        )
                    })
                {
                    return true;
                }
            }
            continue;
        }
        let t = x / delta;
        if !(-1e-5..=1. + 1e-5).contains(&t) {
            continue;
        }
        if (t <= 1e-5 && b.contains(&a[i])) || (t >= 1. - 1e-5 && b.contains(&a[j])) {
            continue;
        }
        let point = p[i].lerp(p[j], t);
        if closest_on_face(point, q[0], q[1], q[2], n).distance_squared(point) < 1e-12 {
            return true;
        }
    }
    false
}

fn inside_2d(p: Vec2, triangle: [Vec2; 3]) -> bool {
    let sides = std::array::from_fn::<_, 3, _>(|i| {
        let d = triangle[(i + 1) % 3] - triangle[i];
        d.normalize_or_zero().perp_dot(p - triangle[i])
    });
    sides.iter().all(|v| *v > 1e-6) || sides.iter().all(|v| *v < -1e-6)
}

fn segment_overlap([a, b]: [Vec2; 2], [c, d]: [Vec2; 2], ab: [usize; 2], cd: [usize; 2]) -> bool {
    if ab.iter().all(|id| cd.contains(id)) {
        return false;
    }
    let u = b - a;
    let v = d - c;
    let cross = u.perp_dot(v);
    if cross.abs() <= 1e-6 * u.length() * v.length() {
        if u.normalize_or_zero().perp_dot(c - a).abs() > 1e-6 {
            return false;
        }
        let x = (c - a).dot(u) / u.length_squared();
        let y = (d - a).dot(u) / u.length_squared();
        let overlap = x.max(y).min(1.) - x.min(y).max(0.);
        return overlap > 1e-5 || (overlap >= -1e-5 && !ab.iter().any(|id| cd.contains(id)));
    }
    let t = (c - a).perp_dot(v) / cross;
    let s = (c - a).perp_dot(u) / cross;
    (-1e-5..=1. + 1e-5).contains(&t)
        && (-1e-5..=1. + 1e-5).contains(&s)
        && !ab.iter().any(|id| cd.contains(id))
}

fn coplanar_overlap(p: [Vec2; 3], q: [Vec2; 3], a: [usize; 3], b: [usize; 3]) -> bool {
    p.iter().any(|&v| inside_2d(v, q))
        || q.iter().any(|&v| inside_2d(v, p))
        || inside_2d((p[0] + p[1] + p[2]) / 3., q)
        || inside_2d((q[0] + q[1] + q[2]) / 3., p)
        || (0..3).any(|i| {
            (0..3).any(|j| {
                segment_overlap(
                    [p[i], p[(i + 1) % 3]],
                    [q[j], q[(j + 1) % 3]],
                    [a[i], a[(i + 1) % 3]],
                    [b[j], b[(j + 1) % 3]],
                )
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snap_locks_the_connected_side_and_limits_directional_distance() {
        let rest = vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::ONE - Vec3::Z,
            Vec3::Z * 0.1,
            Vec3::X + Vec3::Z * 0.1,
            Vec3::Y + Vec3::Z * 0.1,
        ];
        let index = Index::new(&Surface {
            rest,
            quads: vec![],
            body_faces: vec![
                Box::new([0, 1, 2]),
                Box::new([1, 3, 2]),
                Box::new([4, 5, 6]),
            ],
        });
        let probe = Vec3::new(0.25, 0.25, -0.03);
        let seed = index.nearest(probe, 0.3, None).unwrap();
        let patch = index.patch(seed, 1.);
        let near_other = probe.with_z(0.085);
        assert_eq!(index.nearest(near_other, 0.3, None).unwrap().face, 2);
        assert_eq!(
            index
                .project(near_other, Some(Vec3::Z), 0.2, &patch)
                .unwrap()
                .face,
            0
        );
        assert!(index
            .project(near_other, Some(Vec3::X), 0.2, &patch)
            .is_none());
        assert!(index.nearest(near_other, 0.02, Some(&patch)).is_none());
        assert_eq!(
            index
                .nearest(Vec3::new(0.8, 0.8, -0.03), 0.2, Some(&patch))
                .unwrap()
                .face,
            1
        );
    }

    #[test]
    fn accepts_shared_quad_edge_and_rejects_collapsed_or_crossing_triangles() {
        let quad = [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y];
        let tris = [[0, 1, 2], [0, 2, 3]];
        assert!(valid_geometry(&quad, &tris));
        let mut folded = quad;
        folded[3] = Vec3::new(0.6, 0.1, 0.);
        assert!(!valid_geometry(&folded, &tris));
        folded[3] = Vec3::ZERO;
        assert!(!valid_geometry(&folded, &tris));
        let crossings = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::new(0.25, 0.25, -0.2),
            Vec3::new(0.25, 0.25, 0.2),
            Vec3::new(0.25, 0.8, 0.1),
        ];
        assert!(!valid_geometry(&crossings, &[[0, 1, 2], [3, 4, 5]]));
    }
}
