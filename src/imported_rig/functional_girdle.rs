use super::*;
use crate::{
    geometric_bones::{MeshBone, Profile},
    shoulder_girdle::{self, JointSolution, ShoulderRest, SupportFrame, ThoraxPatch},
};

struct Attachment {
    vertex: usize,
    lever: Vec3,
    weight: f32,
}

struct Chain {
    label: &'static str,
    thorax: usize,
    clavicle: usize,
    arm: usize,
    arm_axis: Vec3,
    rest: ShoulderRest,
    attachments: Vec<Attachment>,
    pose: Option<(Quat, SupportFrame, JointSolution)>,
}

pub(super) struct FunctionalGirdle {
    chains: Vec<Chain>,
    pub(super) strength: f32,
    binding_ms: f64,
    elapsed_ms: f64,
}

impl FunctionalGirdle {
    pub(super) fn build(rig: &ImportedRig, skin: &Surface) -> Result<Self, String> {
        let start = std::time::Instant::now();
        let profile = |key, default| Profile::read(key, default).map_err(|e| e.to_string());
        let blades = rig.scapular_supports(&profile("KAF_SCAPULA_PROFILE", Profile::scapula)?);
        let clavicles =
            rig.clavicular_supports(&profile("KAF_CLAVICLE_PROFILE", Profile::clavicle)?);
        let rig_map = rig.retarget();
        let links = shoulder_weights::graph(skin);
        let use_attachments = std::env::var("KAF_GIRDLE_BINDINGS").is_ok_and(|flag| flag == "1");
        let at = |r: JointRole| rig_map.joints[r as usize];
        let [Some(left), Some(right)] = [at(JointRole::LeftUpperArm), at(JointRole::RightUpperArm)]
        else {
            return Ok(Self {
                chains: vec![],
                strength: 0.75,
                elapsed_ms: 0.,
                binding_ms: 0.,
            });
        };
        let point = |id| rig.normalize_point(rig_map.rest_points[id]);
        let center = (point(left) + point(right)) * 0.5;
        let width = point(left).distance(point(right));
        let chains = [
            (JointRole::LeftUpperArm, JointRole::LeftForearm, ".L"),
            (JointRole::RightUpperArm, JointRole::RightForearm, ".R"),
        ]
        .into_iter()
        .filter_map(|(arm, forearm, suffix)| {
            let (arm, forearm) = (at(arm)?, at(forearm)?);
            let blade = blades.iter().find(|bone| bone.name.ends_with(suffix))?;
            let clavicle = clavicles.iter().find(|bone| bone.name.ends_with(suffix))?;
            let thorax = blade.anchor;
            // Real mesh bones retain their authored local motion.
            if !blade.virtual_anchor || rig.nodes[clavicle.anchor].parent != Some(thorax) {
                return None;
            }
            let q = rig_map.rest_rotations[thorax];
            let to_local = |p: Vec3| q.conjugate() * (p - point(thorax));
            let basis = Mat3::from_quat(q.conjugate() * rig_map.basis);
            let side = if (to_local(point(arm)) - to_local(center)).dot(basis.x_axis) >= 0. {
                1.
            } else {
                -1.
            };
            let arm_direction = (point(forearm) - point(arm)).try_normalize()?;
            let acromion = Vec3::from(blade.closest(to_local(point(arm)))?.point);
            let clav_q = rig_map.rest_rotations[clavicle.anchor];
            let ac_target = point(thorax) + q * acromion;
            let ac_residual = clavicle
                .closest(clav_q.conjugate() * (ac_target - point(clavicle.anchor)))?
                .distance;
            let scapula_pivot = blade.vertices.iter().map(|&p| Vec3::from(p)).sum::<Vec3>()
                / blade.vertices.len() as f32;
            let rest = ShoulderRest {
                patch: ThoraxPatch {
                    center: to_local(center),
                    basis,
                    width,
                },
                arm_direction: q.conjugate() * arm_direction,
                scapula_pivot,
                acromion,
                side,
                coupling: 0.70 / (1. + 2. * ac_residual / width),
            };
            let attachments = if use_attachments {
                let torso_weights = rig.joint_weights(thorax);
                let clavicle_weights = rig.joint_weights(clavicle.anchor);
                let arm_weights = rig.joint_weights(arm);
                let priors: Vec<_> = skin
                    .rest
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| {
                        let local = to_local(p);
                        let from_center = local - rest.patch.center;
                        let original =
                            (torso_weights[i] + clavicle_weights[i]) * (1. - arm_weights[i]);
                        if from_center.dot(basis.x_axis) * side < 0.06 * width
                            || from_center.dot(basis.z_axis) > -0.045 * width
                            || original < 0.05
                            || local.distance(scapula_pivot) > 0.54 * width
                        {
                            return 0.;
                        }
                        blade.closest(local).map_or(0., |hit| {
                            let region = &blade.regions[hit.region];
                            let x = (1. - hit.distance / (width * region.falloff)).clamp(0., 1.);
                            let directional = Vec3::from_array(hit.normal).dot(-basis.z_axis).abs();
                            let sliding = 1. - region.sliding * 0.5;
                            original
                                * x
                                * x
                                * (3. - 2. * x)
                                * region.influence_strength
                                * region.attachment
                                * sliding
                                * (0.5 + 0.5 * directional)
                        })
                    })
                    .collect();
                let seed = priors
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| **w > 0.)
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i);
                let limit = width * 0.52;
                let distance =
                    shoulder_weights::surface_distances(&links, seed, |i| priors[i] > 0., limit);
                let mut smoothed = priors.clone();
                let mut next = vec![0.; priors.len()];
                for _ in 0..8 {
                    for (i, &dist) in distance.iter().enumerate().filter(|(_, d)| d.is_finite()) {
                        let (average, sum) =
                            links[i]
                                .iter()
                                .fold((0., 0.), |(acc, total), &(j, length)| {
                                    let w = 1. / length.max(width * 0.015);
                                    (
                                        acc + w * if distance[j].is_finite() {
                                            smoothed[j]
                                        } else {
                                            0.
                                        },
                                        total + w,
                                    )
                                });
                        next[i] = if sum > 0. {
                            0.65 * priors[i] + 0.35 * average / sum
                        } else {
                            priors[i]
                        };
                        next[i] *= (1. - dist / limit).clamp(0., 1.);
                    }
                    std::mem::swap(&mut smoothed, &mut next);
                }
                smoothed
                    .into_iter()
                    .zip(distance)
                    .enumerate()
                    .filter_map(|(vertex, (w, d))| {
                        (d.is_finite() && w > 1e-4).then(|| Attachment {
                            vertex,
                            lever: to_local(skin.rest[vertex]) - scapula_pivot,
                            weight: 0.5 * w.clamp(0., 1.),
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Some(Chain {
                label: blade.name,
                thorax,
                clavicle: clavicle.anchor,
                arm,
                arm_axis: rig_map.rest_rotations[arm].conjugate() * arm_direction,
                rest,
                attachments,
                pose: None,
            })
        })
        .collect();
        Ok(Self {
            chains,
            strength: 0.75,
            binding_ms: start.elapsed().as_secs_f64() * 1000.,
            elapsed_ms: 0.,
        })
    }

    pub(super) fn reset(&mut self) {
        self.elapsed_ms = 0.;
        for chain in &mut self.chains {
            chain.pose = None;
        }
    }

    pub(super) fn joint(
        &mut self,
        id: usize,
        worlds: &[Mat4],
        local: &[Transform],
        offsets: &[Vec3],
        current: &mut Transform,
        units: f32,
    ) {
        let Some(chain) = self
            .chains
            .iter_mut()
            .find(|chain| id == chain.clavicle || id == chain.arm)
        else {
            return;
        };
        if id == chain.arm {
            if let Some((counter, _, _)) = chain.pose {
                current.rotation = counter * current.rotation;
            }
            return;
        }
        if offsets
            .get(id)
            .is_some_and(|angle| angle.length_squared() > 1e-8)
            || !offsets
                .get(chain.arm)
                .is_some_and(|angle| angle.length_squared() > 1e-8)
        {
            return;
        }
        let start = std::time::Instant::now();
        let thorax = worlds[chain.thorax];
        let parent_rotation = orthogonal_rotation(thorax);
        let local_clavicle = current.rotation.normalize();
        let arm = local[chain.arm];
        if JointTransform::new(thorax * current.matrix())
            .dual
            .is_none()
            || JointTransform::new(thorax).dual.is_none()
        {
            return;
        }
        let angle = offsets[chain.arm] * (std::f32::consts::PI / 180.);
        let manual = Quat::from_euler(EulerRot::XYZ, angle.x, angle.y, angle.z);
        let arm_direction = local_clavicle * (arm.rotation * manual * chain.arm_axis);
        let clavicle_vector = parent_rotation.conjugate()
            * (thorax * current.matrix()).transform_vector3(arm.translation)
            / units;
        let Some(solution) =
            shoulder_girdle::solve(chain.rest, arm_direction, clavicle_vector, self.strength)
        else {
            return;
        };
        let correction = Quat::from_array(solution.clavicle);
        current.rotation = correction * current.rotation;
        let counter = local_clavicle.conjugate() * correction.conjugate() * local_clavicle;
        let scapula = Quat::from_array(solution.scapula);
        let pivot = chain.rest.scapula_pivot;
        chain.pose = Some((
            counter,
            SupportFrame {
                origin: parent_rotation
                    * (Vec3::from_array(solution.slide) + pivot - scapula * pivot),
                rotation: (parent_rotation * scapula).normalize(),
            },
            solution,
        ));
        self.elapsed_ms += start.elapsed().as_secs_f64() * 1000.;
    }

    pub(super) fn apply_attachments(&self, worlds: &[Mat4], points: &mut [Vec3]) {
        for chain in &self.chains {
            let Some((_, _, solution)) = chain.pose else {
                continue;
            };
            let rotation = Quat::from_array(solution.scapula);
            let torso = orthogonal_rotation(worlds[chain.thorax]);
            let slide = Vec3::from_array(solution.slide);
            for attachment in &chain.attachments {
                let delta = slide + rotation * attachment.lever - attachment.lever;
                points[attachment.vertex] += torso * delta * attachment.weight;
            }
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.strength > 0. && !self.chains.is_empty()
    }
}

pub(super) fn orthogonal_rotation(world: Mat4) -> Quat {
    let x = world.x_axis.truncate().normalize_or(Vec3::X);
    let y = world.y_axis.truncate();
    let y = (y - x * y.dot(x)).normalize_or(x.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y))).normalize()
}

impl ImportedRig {
    pub(crate) fn rebuild_functional_girdle(&mut self, surface: &Surface) -> Result<(), String> {
        if std::env::var("KAF_FUNCTIONAL_GIRDLE").is_ok_and(|mode| mode == "1") {
            let mut mode = FunctionalGirdle::build(self, surface)?;
            if let Some(old) = &self.functional_girdle { mode.strength = old.strength; }
            self.functional_girdle = Some(mode);
        }
        Ok(())
    }

    pub(crate) fn functional_girdle_strength(&mut self) -> Option<&mut f32> {
        self.functional_girdle
            .as_mut()
            .map(|mode| &mut mode.strength)
    }

    pub(crate) fn mesh_bone_frame(&self, bone: &MeshBone) -> (Vec3, Quat) {
        let (origin, rotation) = self.rigid_joint_frame(bone.anchor);
        self.functional_girdle
            .as_ref()
            .and_then(|mode| mode.chains.iter().find(|c| c.label == bone.name))
            .and_then(|chain| chain.pose)
            .map_or((origin, rotation), |(_, frame, _)| {
                (origin + frame.origin, frame.rotation)
            })
    }

    pub(crate) fn girdle_metrics(&self) -> serde_json::Value {
        use serde_json::json;
        self.functional_girdle.as_ref().map_or(serde_json::Value::Null, |mode| {
            let chains: Vec<_> = mode.chains.iter().map(|chain| json!({
                "side": chain.label, "arm": chain.arm, "clavicle": chain.clavicle,
                "attachment_count": chain.attachments.len(),
                "pose": chain.pose.map(|(_,_,pose)| pose)
            })).collect();
            json!({"elapsed_ms": mode.elapsed_ms, "binding_ms": mode.binding_ms, "chains": chains})
        })
    }
}
