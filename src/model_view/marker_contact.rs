use std::{collections::HashSet, time::Instant};

use glam::{EulerRot, Quat, Vec3};

use super::{
    anatomy_project::{MarkedSurfacePoint, SurfacePoint},
    forearm_stop::marked_patch,
    Model,
};
use crate::{
    imported_rig::ImportedRig,
    motion::JointRole,
    surface_snap::{Index, Patch},
};

// KTF-DESIGN: cue a local response to actual surface penetration. The nearest
// exterior face must have an opposing face across the same sheet. A patch
// never becomes an infinite plane or a rigid obstacle around a single mark.
// Restrict the added projection to local acquisition near the exterior.
const CONTACT_REACH: f32 = 0.045;
const OPPOSITE_REACH: f32 = 0.90;
const REST_CLEARANCE: f32 = 0.095;
const TOLERANCE: f32 = 0.0004;
// This stage only supplements existing bone contact. Prevent a newly
// acquired probe from changing a joint by more than about three degrees.
const MAX_TURN: f32 = 0.055;

#[derive(Clone, Copy)]
struct Probe {
    ids: [usize; 3],
    blend: [f32; 3],
    segment: usize,
    rest: Vec3,
}

impl Probe {
    fn position(self, posed: &[Vec3]) -> Vec3 {
        let [a, b, c] = self.ids.map(|id| posed[id]);
        let [u, v, w] = self.blend;
        a * u + b * v + c * w
    }
}

#[derive(Clone, Copy)]
struct Constraint {
    point: Vec3,
    surface: Vec3,
    normal: Vec3,
    segment: usize,
}

struct Chain {
    joints: [Option<usize>; 3],
    opposing: Patch,
    marked_support: Patch,
    moving: Vec<Probe>,
    automatic: Vec<Probe>,
    contacts: Vec<Constraint>,
}

#[derive(Default)]
pub(super) struct MarkerStats {
    pub(super) before: f32,
    pub(super) after: f32,
    pub(super) ms: f64,
    pub(super) manual_contacts: usize,
    pub(super) support_contacts: usize,
}

pub(super) struct MarkerContact {
    attachments: Vec<SurfacePoint>,
    triangles: Vec<[usize; 3]>,
    #[cfg(test)]
    pub(super) parts: [usize; 3],
    moving_marks: usize,
    support_marks: usize,
    chains: Vec<Chain>,
    index: Index,
    pub(super) last: MarkerStats,
}

impl MarkerContact {
    pub(super) fn coverage(&self) -> (usize, usize) {
        (self.moving_marks, self.support_marks)
    }

    pub(super) fn matches(&self, marks: &[MarkedSurfacePoint]) -> bool {
        self.attachments
            .iter()
            .copied()
            .eq(marks.iter().map(|p| p.attachment))
    }

    pub(super) fn new(model: &Model, marks: &[MarkedSurfacePoint]) -> Option<Self> {
        if marks.is_empty() || !model.surface.quads.is_empty() {
            return None;
        }
        let triangles: Vec<[usize; 3]> = model
            .surface
            .body_faces
            .iter()
            .map(|face| face.as_ref().try_into().ok())
            .collect::<Option<_>>()?;
        let rest = &model.surface.rest;
        let rig = &model.rig;
        let retarget = rig.retarget();
        let joint = |role: JointRole| retarget.joints[role as usize];
        use JointRole::*;
        let joints = [
            [
                joint(LeftUpperArm),
                joint(LeftForearm),
                joint(LeftForearm).and_then(|id| rig.hand_joint(id)),
            ],
            [
                joint(RightUpperArm),
                joint(RightForearm),
                joint(RightForearm).and_then(|id| rig.hand_joint(id)),
            ],
            [joint(LeftThigh), joint(LeftShin), joint(LeftFoot)],
            [joint(RightThigh), joint(RightShin), joint(RightFoot)],
        ];
        let weights = rig.contact_chain_weights(&joints);
        let class = |ids: [usize; 3], blend: [f32; 3]| {
            joints
                .iter()
                .enumerate()
                .filter(|(_, group)| group[0].is_some() && group[1].is_some())
                .map(|(chain, _)| {
                    let score = [0, 1, 2].map(|segment| {
                        ids.iter()
                            .zip(blend)
                            .map(|(&id, w)| weights[id][chain][segment] * w)
                            .sum::<f32>()
                    });
                    let segment = (0..3)
                        .max_by(|&a, &b| score[a].total_cmp(&score[b]))
                        .unwrap();
                    (chain, segment, score.iter().sum::<f32>())
                })
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .filter(|&(_, _, w)| w >= 0.50)
                .map(|(chain, segment, _)| (chain, segment))
        };
        let vertex_parts: Vec<_> = (0..rest.len())
            .map(|id| class([id; 3], [1., 0., 0.]))
            .collect();
        let attachments: Vec<_> = marks.iter().map(|mark| mark.attachment).collect();
        let mut probes: [Vec<Probe>; 4] = std::array::from_fn(|_| Vec::new());
        #[cfg(test)]
        let mut parts = [0; 3];
        let mut mark_groups = Vec::with_capacity(marks.len());
        for &mark in &attachments {
            // BodyMesh fans each imported triangle into three display triangles.
            let ids = *triangles.get(mark.triangle / 3)?;
            let side = mark.triangle % 3;
            let [a, b, c] = mark.barycentric;
            let mut blend = [c / 3.; 3];
            blend[side] += a;
            blend[(side + 1) % 3] += b;
            let owner = class(ids, blend);
            if let Some((chain, segment)) = owner {
                let mut probe = Probe {
                    ids,
                    blend,
                    segment,
                    rest: Vec3::ZERO,
                };
                probe.rest = probe.position(rest);
                probes[chain].push(probe);
                #[cfg(test)]
                {
                    parts[segment] += 1;
                }
            }
            mark_groups.push(owner);
        }
        let moving_marks = probes.iter().map(Vec::len).sum();
        let support_marks = marks.len() - moving_marks;
        let chains = joints
            .into_iter()
            .enumerate()
            .filter_map(|(chain, joints)| {
                joints[1]?;
                let held: Vec<_> = triangles
                    .iter()
                    .map(|&ids| {
                        ids.iter()
                            .all(|&id| weights[id][chain].iter().sum::<f32>() < 0.24)
                            .then_some(ids)
                    })
                    .collect();
                let support_seeds: Vec<_> = attachments
                    .iter()
                    .copied()
                    .zip(&mark_groups)
                    .filter_map(|(mark, owner)| {
                        (owner.is_none_or(|(i, _)| i != chain)).then_some(mark)
                    })
                    .collect();
                let (support, _) = marked_patch(rest, &held, &support_seeds);
                let support: HashSet<_> = support.into_iter().collect();
                let automatic = if support.is_empty() {
                    Vec::new()
                } else {
                    vertex_parts
                        .iter()
                        .enumerate()
                        .filter_map(|(id, owner)| {
                            let (i, segment) = (*owner)?;
                            (i == chain && weights[id][chain].iter().sum::<f32>() >= 0.80)
                                .then_some(Probe {
                                    ids: [id; 3],
                                    blend: [1., 0., 0.],
                                    segment,
                                    rest: rest[id],
                                })
                        })
                        .step_by(5)
                        .collect()
                };
                Some(Chain {
                    joints,
                    opposing: Patch::from_mask(held.iter().map(Option::is_some).collect()),
                    marked_support: Patch::from_mask(
                        triangles.iter().map(|ids| support.contains(ids)).collect(),
                    ),
                    moving: std::mem::take(&mut probes[chain]),
                    automatic,
                    contacts: Vec::new(),
                })
            })
            .collect();

        Some(Self {
            attachments,
            index: Index::for_contact_triangles(&triangles, rest),
            triangles,
            moving_marks,
            support_marks,
            #[cfg(test)]
            parts,
            chains,
            last: MarkerStats::default(),
        })
    }

    pub(super) fn constrain(
        &mut self,
        rig: &ImportedRig,
        rest: &[Vec3],
        posed: &[Vec3],
        requests: &[Vec3],
        offsets: &[Vec3],
    ) -> Option<Vec<Vec3>> {
        self.last = MarkerStats::default();
        let active = |chain: &Chain| {
            (!chain.moving.is_empty() || !chain.automatic.is_empty())
                && chain.joints.iter().flatten().any(|&id| {
                    requests[id].length_squared() > 1e-8
                        || rig
                            .manual_translation_mm
                            .get(id)
                            .is_some_and(|delta| *delta != Vec3::ZERO)
                })
        };
        if !self.chains.iter().any(active) {
            return None;
        }
        let start = Instant::now();
        self.index.refit_contact_triangles(&self.triangles, posed);
        let mut result = None;
        for chain in self.chains.iter_mut().filter(|chain| active(chain)) {
            chain.contacts.clear();
            let mut manual_count = 0;
            for (probes, target, manual) in [
                (chain.moving.as_slice(), &chain.opposing, true),
                (chain.automatic.as_slice(), &chain.marked_support, false),
            ] {
                for &probe in probes {
                    let Some(constraint) = find_constraint(
                        &self.index,
                        &self.triangles,
                        rest,
                        posed,
                        probe,
                        target,
                        &chain.opposing,
                    ) else {
                        continue;
                    };
                    chain.contacts.push(constraint);
                    manual_count += usize::from(manual);
                    self.last.manual_contacts += usize::from(manual);
                    self.last.support_contacts += usize::from(!manual);
                }
            }
            if chain.contacts.is_empty() {
                continue;
            }

            let frames = chain
                .joints
                .map(|id| id.map(|id| rig.rigid_joint_frame(id)).unwrap_or_default());
            let pivots = frames.map(|(point, _)| point);
            let (before, residual, turns) =
                project_with_support(&chain.contacts, manual_count, pivots);
            self.last.before = self.last.before.max(before);
            self.last.after = self.last.after.max(residual);
            if residual + 1e-6 >= before {
                continue;
            }
            let output = result.get_or_insert_with(|| offsets.to_vec());
            for (segment, id) in chain
                .joints
                .iter()
                .enumerate()
                .filter_map(|(i, id)| id.map(|id| (i, id)))
            {
                let turn = turns[segment];
                if turn == Quat::IDENTITY {
                    continue;
                }
                let frame = frames[segment].1;
                let local = frame.conjugate() * turn * frame;
                let incoming = offsets[id] * (std::f32::consts::PI / 180.);
                let requested = Quat::from_euler(EulerRot::XYZ, incoming.x, incoming.y, incoming.z);
                let (x, y, z) = (requested * local).normalize().to_euler(EulerRot::XYZ);
                output[id] = Vec3::new(x, y, z) * (180. / std::f32::consts::PI);
            }
        }
        self.last.ms = start.elapsed().as_secs_f64() * 1000.;
        result
    }
}

fn find_constraint(
    index: &Index,
    triangles: &[[usize; 3]],
    rest: &[Vec3],
    posed: &[Vec3],
    probe: Probe,
    target: &Patch,
    opposing: &Patch,
) -> Option<Constraint> {
    let point = probe.position(posed);
    let hit = index.nearest(point, CONTACT_REACH, Some(target))?;
    let depth = (hit.point - point).dot(hit.normal);
    if depth <= TOLERANCE || depth < 0.45 * hit.distance {
        return None;
    }
    // Nearest rest-adjacent surfaces are part of the same attachment
    // (e.g. the shoulder socket), not a new contact.
    if triangles[hit.face]
        .iter()
        .any(|&id| rest[id].distance_squared(probe.rest) < REST_CLEARANCE * REST_CLEARANCE)
    {
        return None;
    }
    if index
        .ray(point, -hit.normal, OPPOSITE_REACH, Some(opposing))
        .is_none_or(|back| back.normal.dot(hit.normal) > -0.15)
    {
        return None;
    }
    // Lose authority smoothly at the edge of the local query. An isolated
    // sample cannot safely recover a pose initialized far inside a surface.
    let t = ((CONTACT_REACH - hit.distance) / (CONTACT_REACH * 0.25)).clamp(0.0, 1.0);
    let response = t * t * (3.0 - 2.0 * t);
    Some(Constraint {
        point,
        normal: hit.normal,
        surface: point + hit.normal * (depth * response),
        segment: probe.segment,
    })
}

#[cfg(test)]
#[path = "marker_contact_audit.rs"]
mod audit;

fn carried(mut point: Vec3, upto: usize, pivots: [Vec3; 3], turns: [Quat; 3]) -> Vec3 {
    for i in (0..upto).rev() {
        point = pivots[i] + turns[i] * (point - pivots[i]);
    }
    point
}

fn worst_depth(contacts: &[Constraint], pivots: [Vec3; 3], turns: [Quat; 3]) -> f32 {
    contacts
        .iter()
        .map(|contact| {
            let point = carried(contact.point, contact.segment + 1, pivots, turns);
            (contact.surface - point).dot(contact.normal)
        })
        .fold(0., f32::max)
}

fn project_with_support(
    contacts: &[Constraint],
    manual_count: usize,
    pivots: [Vec3; 3],
) -> (f32, f32, [Quat; 3]) {
    let (manual, support) = contacts.split_at(manual_count);
    let combined = project(contacts, pivots);
    if manual.is_empty() || support.is_empty() {
        return combined;
    }
    // Preserve the established support constraints when a new probe brings
    // a conflicting normal. Search only between two bounded rotations.
    let (_, support_depth, base) = project(support, pivots);
    let original_manual_depth = worst_depth(manual, pivots, base);
    for blend in [1.0, 0.5, 0.25] {
        let candidate = std::array::from_fn(|i| base[i].slerp(combined.2[i], blend));
        let support_after = worst_depth(support, pivots, candidate);
        let manual_after = worst_depth(manual, pivots, candidate);
        if support_after <= support_depth + TOLERANCE && manual_after < original_manual_depth {
            return (combined.0, support_after.max(manual_after), candidate);
        }
    }
    (combined.0, support_depth.max(original_manual_depth), base)
}

// A normal-only projection like ForearmStop, with the Jacobian truncated to
// the joint that carries each probe. Fixed angular bounds keep this local;
// the normal estimate is from the current input pose and held for the pass.
fn project(contacts: &[Constraint], pivots: [Vec3; 3]) -> (f32, f32, [Quat; 3]) {
    let before = contacts
        .iter()
        .map(|c| (c.surface - c.point).dot(c.normal))
        .fold(0., f32::max);
    let mut best = (before, [Quat::IDENTITY; 3]);
    let mut turns = best.1;
    const ITERATIONS: usize = 10;
    for iteration in 0..=ITERATIONS {
        let (depth, point, constraint) = contacts
            .iter()
            .map(|c| {
                let point = carried(c.point, c.segment + 1, pivots, turns);
                ((c.surface - point).dot(c.normal).max(0.), point, c)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        if depth < best.0 {
            best = (depth, turns);
        }
        if depth <= TOLERANCE || iteration == ITERATIONS {
            break;
        }
        let mut jacobians = [Vec3::ZERO; 3];
        for i in 0..=constraint.segment {
            let pivot = carried(pivots[i], i, pivots, turns);
            jacobians[i] = (point - pivot).cross(constraint.normal);
        }
        let compliance = jacobians.iter().map(|j| j.length_squared()).sum::<f32>();
        if compliance < 1e-8 {
            break;
        }
        let step = (depth - 0.5 * TOLERANCE) / compliance;
        let mut parent = Quat::IDENTITY;
        for i in 0..=constraint.segment {
            let delta = Quat::from_scaled_axis(
                parent.conjugate() * (step * jacobians[i]).clamp_length_max(MAX_TURN),
            );
            parent *= turns[i];
            turns[i] = Quat::from_scaled_axis(
                (delta * turns[i])
                    .normalize()
                    .to_scaled_axis()
                    .clamp_length_max(MAX_TURN),
            );
        }
    }
    (before, best.0, best.1)
}
