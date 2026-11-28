use glam::Vec3;

use crate::{data::Surface, physics::ray_triangle};

pub const PATCH_THICKNESS: f32 = 0.032;
const FALLBACK_THICKNESS: f32 = 0.36;
const MAX_DEPTH: f32 = 1.6;
const RAY_OFFSET: f32 = 0.0004;

#[derive(Clone, Copy)]
struct Bounds {
    lower: Vec3,
    upper: Vec3,
}

impl Bounds {
    fn from_points(points: [Vec3; 3]) -> Self {
        Self {
            lower: points[0].min(points[1]).min(points[2]),
            upper: points[0].max(points[1]).max(points[2]),
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            lower: self.lower.min(other.lower),
            upper: self.upper.max(other.upper),
        }
    }

    fn entry(self, origin: Vec3, direction: Vec3, max_depth: f32) -> Option<f32> {
        let mut enter = 0.0_f32;
        let mut exit = max_depth;
        for i in 0..3 {
            if direction[i].abs() < 1.0e-7 {
                if origin[i] < self.lower[i] || origin[i] > self.upper[i] {
                    return None;
                }
            } else {
                let a = (self.lower[i] - origin[i]) / direction[i];
                let b = (self.upper[i] - origin[i]) / direction[i];
                enter = enter.max(a.min(b));
                exit = exit.min(a.max(b));
                if enter > exit {
                    return None;
                }
            }
        }
        Some(enter)
    }
}

struct Triangle {
    points: [Vec3; 3],
    normal: Vec3,
    center: Vec3,
    bounds: Bounds,
}

enum Node {
    Leaf {
        bounds: Bounds,
        first: usize,
        count: usize,
    },
    Branch {
        bounds: Bounds,
        children: [Box<Node>; 2],
    },
}

impl Node {
    fn from_triangles(triangles: &mut [Triangle], first: usize) -> Self {
        let bounds = triangles
            .iter()
            .map(|t| t.bounds)
            .reduce(Bounds::union)
            .unwrap();
        if triangles.len() <= 8 {
            return Self::Leaf {
                bounds,
                first,
                count: triangles.len(),
            };
        }
        let axis = (bounds.upper - bounds.lower).max_position();
        let half = triangles.len() / 2;
        triangles.select_nth_unstable_by(half, |a, b| a.center[axis].total_cmp(&b.center[axis]));
        let (left, right) = triangles.split_at_mut(half);
        let children = [
            Box::new(Self::from_triangles(left, first)),
            Box::new(Self::from_triangles(right, first + half)),
        ];
        Self::Branch { bounds, children }
    }

    fn bounds(&self) -> Bounds {
        match self {
            Self::Leaf { bounds, .. } | Self::Branch { bounds, .. } => *bounds,
        }
    }

    fn trace(&self, triangles: &[Triangle], origin: Vec3, direction: Vec3, best: &mut f32) {
        if self.bounds().entry(origin, direction, *best).is_none() {
            return;
        }
        match self {
            Self::Leaf { first, count, .. } => {
                for t in &triangles[*first..*first + *count] {
                    if t.normal.dot(direction) < 0.23 {
                        continue;
                    }
                    let [a, b, c] = t.points;
                    if let Some((distance, _)) = ray_triangle(origin, direction, a, b, c) {
                        if distance > RAY_OFFSET {
                            *best = best.min(distance);
                        }
                    }
                }
            }
            Self::Branch { children, .. } => {
                let enter = children.each_ref().map(|node| {
                    node.bounds()
                        .entry(origin, direction, *best)
                        .unwrap_or(f32::INFINITY)
                });
                let nearer = usize::from(enter[1] < enter[0]);
                for index in [nearer, 1 - nearer] {
                    if enter[index] < *best {
                        children[index].trace(triangles, origin, direction, best);
                    }
                }
            }
        }
    }
}

// Single inward sample to an exit face on the rest mesh. Open, non-manifold
// regions without an exit keep a conservative path length.
pub fn estimate_thickness(surface: &Surface) -> Vec<f32> {
    if !surface.is_body() {
        return vec![PATCH_THICKNESS; surface.rest.len()];
    }
    let mut triangles = Vec::new();
    for face in surface.faces() {
        for pair in face[1..].windows(2) {
            let points = [face[0], pair[0], pair[1]].map(|i| surface.rest[i]);
            let [a, b, c] = points;
            let normal = (b - a).cross(c - a).normalize_or_zero();
            if normal != Vec3::ZERO {
                triangles.push(Triangle {
                    points,
                    normal,
                    center: (a + b + c) / 3.0,
                    bounds: Bounds::from_points(points),
                });
            }
        }
    }
    if triangles.is_empty() {
        return vec![FALLBACK_THICKNESS; surface.rest.len()];
    }
    let tree = Node::from_triangles(&mut triangles, 0);
    let mut normals = vec![Vec3::ZERO; surface.rest.len()];
    surface.normals(&surface.rest, &mut normals);
    surface
        .rest
        .iter()
        .zip(normals)
        .map(|(&p, n)| {
            if n == Vec3::ZERO {
                return FALLBACK_THICKNESS;
            }
            let mut distance = MAX_DEPTH;
            tree.trace(&triangles, p - n * RAY_OFFSET, -n, &mut distance);
            if distance == MAX_DEPTH {
                FALLBACK_THICKNESS
            } else {
                (distance + RAY_OFFSET).max(0.009)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_a_closed_slab_and_uses_sheet_thickness_for_the_sample() {
        let mut rest = vec![
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
            Vec3::ZERO,
        ];
        rest.extend(rest.clone().into_iter().map(|p| p - 0.1 * Vec3::Z));
        let faces = [
            vec![0, 1, 4],
            vec![1, 2, 4],
            vec![2, 3, 4],
            vec![3, 0, 4],
            vec![6, 5, 9],
            vec![7, 6, 9],
            vec![8, 7, 9],
            vec![5, 8, 9],
            vec![1, 0, 5, 6],
            vec![2, 1, 6, 7],
            vec![3, 2, 7, 8],
            vec![0, 3, 8, 5],
        ];
        let surface = Surface {
            rest,
            quads: Vec::new(),
            body_faces: faces.into_iter().map(Vec::into_boxed_slice).collect(),
        };
        let thickness = estimate_thickness(&surface);
        assert!((thickness[4] - 0.1).abs() < 1e-5);
        assert!((thickness[9] - 0.1).abs() < 1e-5);
        assert_eq!(estimate_thickness(&Surface::patch())[0], PATCH_THICKNESS);
    }
}
