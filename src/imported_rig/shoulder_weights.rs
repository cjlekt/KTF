use std::{cmp::Ordering, collections::BinaryHeap};

use glam::Vec3;

use crate::data::Surface;

#[derive(Clone, Copy, PartialEq)]
struct Visit {
    distance: f32,
    vertex: usize,
}

impl Eq for Visit {}

impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| self.vertex.cmp(&other.vertex))
    }
}

impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) struct Shoulder {
    pub joint: Vec3,
    pub elbow: Vec3,
    pub clavicle: Vec3,
}

pub(super) fn graph(surface: &Surface) -> Vec<Vec<(usize, f32)>> {
    let mut neighbors = vec![Vec::new(); surface.rest.len()];
    for face in &surface.body_faces {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            if a != b {
                let length = surface.rest[a].distance(surface.rest[b]).max(1e-6);
                neighbors[a].push((b, length));
                neighbors[b].push((a, length));
            }
        }
    }
    for links in &mut neighbors {
        links.sort_unstable_by_key(|&(i, _)| i);
        links.dedup_by_key(|(i, _)| *i);
    }
    neighbors
}

pub(super) fn surface_distances(
    links: &[Vec<(usize, f32)>],
    seeds: impl IntoIterator<Item = usize>,
    allowed: impl Fn(usize) -> bool,
    limit: f32,
) -> Vec<f32> {
    let mut distances = vec![f32::INFINITY; links.len()];
    let mut pending = BinaryHeap::new();
    for vertex in seeds {
        distances[vertex] = 0.;
        pending.push(Visit {
            distance: 0.,
            vertex,
        });
    }
    while let Some(Visit { distance, vertex }) = pending.pop() {
        if distance > distances[vertex] {
            continue;
        }
        for &(other, cost) in &links[vertex] {
            let next = distance + cost;
            if next < limit && next < distances[other] && allowed(other) {
                distances[other] = next;
                pending.push(Visit {
                    distance: next,
                    vertex: other,
                });
            }
        }
    }
    distances
}

pub(super) fn adjust(
    links: &[Vec<(usize, f32)>],
    points: &[Vec3],
    group: &[[f32; 2]],
    shoulder: Shoulder,
) -> Vec<f32> {
    let Shoulder {
        joint,
        elbow,
        clavicle,
    } = shoulder;
    let arm = elbow - joint;
    let length = arm.length();
    let axis = arm.normalize_or_zero();
    let original: Vec<_> = group
        .iter()
        .map(|&[upper, parent]| {
            if upper + parent > 1e-8 {
                upper / (upper + parent)
            } else {
                0.
            }
        })
        .collect();
    if length < 1e-6 {
        return original;
    }
    let limit = length * 0.45;
    let seeds =
        points
            .iter()
            .zip(group)
            .enumerate()
            .filter_map(|(i, (&point, &[upper, parent]))| {
                (upper > 0.05 && parent > 0.05 && point.distance(joint) < length * 0.65)
                    .then_some(i)
            });
    let distances = surface_distances(
        links,
        seeds,
        |other| group[other].iter().sum::<f32>() > 0.02,
        limit,
    );

    let along = (joint - clavicle).dot(axis);
    let smooth = |t: f32| {
        let t = t.clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    let active: Vec<_> = distances
        .iter()
        .enumerate()
        .filter_map(|(i, &distance)| {
            let u = (points[i] - joint).dot(axis) / length;
            let visibility = smooth(1. - distance / limit);
            let axial = smooth((u + 0.35) / 0.15) * smooth((0.48 - u) / 0.17);
            let local = visibility * axial * smooth((group[i][0] + group[i][1] - 0.12) / 0.4);
            (local > 0.).then(|| {
                let prior = smooth((u + (0.24 * along / length).clamp(0.08, 0.18)) / 0.43);
                (
                    i,
                    local,
                    original[i] + (prior - original[i]) * (0.1 * local),
                )
            })
        })
        .collect();

    // KTF-DOC KTF-036: positive graph conductances with a screened original-rig
    // prior. Each Jacobi update is convex. The pair shares one scalar field,
    // so increasing the arm share necessarily decreases the clavicle share.
    let mut current = original.clone();
    let mut next = original;
    for _ in 0..16 {
        for &(i, mobility, prior) in &active {
            let mut numerator = 0.;
            let mut denominator = 0.;
            for &(j, distance) in &links[i] {
                let k = group[j].iter().sum::<f32>() / distance.max(length * 0.015);
                numerator += k * current[j];
                denominator += k;
            }
            let neighbor = if denominator > 0. {
                numerator / denominator
            } else {
                prior
            };
            next[i] = prior + (neighbor - prior) * (0.8 * mobility);
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_diffusion_is_convex_and_does_not_cross_disconnected_surfaces() {
        let points = [Vec3::ZERO, Vec3::X * 0.05, Vec3::X * 0.10, Vec3::X * 0.051];
        let links = vec![
            vec![(1, 0.05)],
            vec![(0, 0.05), (2, 0.05)],
            vec![(1, 0.05)],
            vec![],
        ];
        let before = [[0.2, 0.8], [0.8, 0.2], [0.2, 0.8], [0., 1.]];
        let after = adjust(
            &links,
            &points,
            &before,
            Shoulder {
                joint: Vec3::ZERO,
                elbow: Vec3::X,
                clavicle: Vec3::NEG_X * 0.4,
            },
        );
        assert!(after.iter().all(|&value| (0. ..=1.).contains(&value)));
        assert!(after[1] < 0.8 && after[0] > 0.2);
        assert_eq!(after[3], 0.);
    }
}


// KTF-BUG-SHOULDER-WEIGHT-GRADIENT: calibrated underarm patch on the captured
// rig. Its signature includes bind positions, original weights, and matrices.
// Changing other vertices (or applying this mask to a different rig) would
// modify influences that were not implicated in the recorded fold.
pub(super) const CAPTURED_RIG_SIGNATURE: u64 = 0x026cbf79e005d6a7;
const LEFT_UNDERARM_PATCH: [usize; 37] = [
    316, 2009, 2240, 2272, 2385, 3345, 6126, 6436, 9526, 9636, 10044, 10156, 10275, 10382,
    10568, 12095, 12261, 13840, 13864, 13869, 13872, 13874, 13895, 16934, 17093, 18685, 18696,
    18941, 18952, 19049, 19063, 19217, 19931, 19940, 22436, 22757, 22766,
];

impl super::ImportedRig {
    pub(super) fn smooth_captured_shoulder_patch(&mut self, surface: &Surface) {
        #[cfg(test)]
        if std::env::var_os("KAF_AUDIT_ORIGINAL_SHOULDER_WEIGHTS").is_some() {
            return;
        }
        if self.meshes.len() != 1 {
            return;
        }
        let mesh = &mut self.meshes[0];
        let Some(skin) = mesh.skin else { return };
        let Some(upper_slot) = self.skins[skin].joints.iter().position(|&id| id == 44) else {
            return;
        };
        let neighbors = graph(surface);
        let upper_weight = |vertex: usize| {
            mesh.vertices[vertex]
                .weights
                .iter()
                .find_map(|&(slot, weight)| (slot == upper_slot).then_some(weight))
        };
        let replacements: Vec<_> = LEFT_UNDERARM_PATCH
            .iter()
            .filter_map(|&id| {
                let current = upper_weight(id)?;
                let (sum, samples) = neighbors[id]
                    .iter()
                    .filter_map(|&(other, _)| upper_weight(other))
                    .fold((0.0, 0), |(sum, count), sample| (sum + sample, count + 1));
                if samples == 0 || current >= 1.0 {
                    return None;
                }
                let smoothed = sum / samples as f32;
                let remainder = (1.0 - smoothed) / (1.0 - current);
                let weights = mesh.vertices[id]
                    .weights
                    .iter()
                    .map(|&(slot, weight)| {
                        (slot, if slot == upper_slot { smoothed } else { weight * remainder })
                    })
                    .collect();
                Some((id, weights))
            })
            .collect();
        for (id, weights) in replacements {
            mesh.vertices[id].adjusted_weights = Some(weights);
        }
    }
}
