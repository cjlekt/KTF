use glam::{Quat, Vec2, Vec3};

pub const ELBOW_MAX: f32 = 145.0;
pub const KNEE_MAX: f32 = 135.0;
const ARC_STEPS: usize = 48;
const END_EASE: f32 = 0.13;
const SLEEVE_STEPS: usize = 80;
const DEPTH_STEPS: usize = 20;
const SLEEVE_MIN: f32 = -0.39;
const SLEEVE_MAX: f32 = 0.52;
const DEPTH_MIN: f32 = -0.27;
const DEPTH_MAX: f32 = 0.15;

#[derive(PartialEq, Clone, Copy)]
pub struct Pose {
    pub left_elbow: f32,
    pub right_elbow: f32,
    pub left_knee: f32,
    pub right_knee: f32,
    pub muscle_tone: f32,
    pub calf_compression: f32,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            left_elbow: 0.0,
            right_elbow: 0.0,
            left_knee: 0.0,
            right_knee: 0.0,
            muscle_tone: 0.70,
            calf_compression: 0.0,
        }
    }
}

#[derive(Default)]
struct MuscleSample {
    displacement: Vec3,
    firmness: f32,
}

struct Elbow {
    pivot: Vec3,
    side: f32,
    angle: f32,
    forearm: Quat,
    tone: f32,
}

struct ArmSleeve([[f32; SLEEVE_STEPS + 1]; DEPTH_STEPS + 1]);

impl Elbow {
    fn new(side: f32, degrees: f32, tone: f32) -> Self {
        let angle = degrees.clamp(0.0, ELBOW_MAX).to_radians();
        Self {
            // The hinge sits slightly ahead of the neutral shaft of the bundled arm.
            pivot: Vec3::new(side * 1.09, 1.63, 0.369),
            side,
            angle,
            forearm: Quat::from_rotation_y(-side * angle),
            tone: tone.clamp(0.0, 1.0),
        }
    }

    fn distal_point(&self, point: Vec3) -> Vec3 {
        self.pivot + self.forearm * (point - self.pivot)
    }

    fn tissue(&self, point: Vec3) -> MuscleSample {
        let x = point.x * self.side;
        if !(0.51..1.62).contains(&x) || point.y < 1.20 {
            return MuscleSample::default();
        }

        let bend = (self.angle * 0.5).sin();
        let activation = bend * self.tone;
        let radial = Vec3::new(0.0, point.y - 1.637, point.z - 0.304);
        let radial_direction = radial.normalize_or_zero();
        let anterior = ramp(radial_direction.z, -0.27, 0.76);
        let posterior = ramp(-radial_direction.z, -0.18, 0.86);
        let arm_gate = ramp(point.y, 1.20, 1.43) * ramp(x, 0.70, 0.79);
        let elbow_gate = 1.0 - ramp(x, 0.98, 1.075);

        let shortened = 1.0 - 0.23 * activation;
        let biceps = belly((x - (0.83 - 0.043 * activation)) / (0.245 * shortened))
            * anterior
            * elbow_gate
            * arm_gate;
        let triceps = belly((x - 0.78) / 0.24) * posterior * elbow_gate * arm_gate;
        let forearm =
            belly((x - 1.29) / 0.28) * (0.34 + 0.66 * posterior) * ramp(x, 1.12, 1.21) * arm_gate;

        // A shorter muscle belly expands across its length. The radius factor
        // approximates the area change of a near-volume-preserving segment.
        let biceps_expand = shortened.sqrt().recip() - 1.0;
        let antagonist = fiber_change(
            radial,
            Vec3::X * self.side,
            x - 0.76,
            1.0 + bend * (0.08 + 0.08 * self.tone),
            triceps,
        );
        let support_shift =
            1.55 * radial.length() * biceps_expand * biceps + 0.013 * activation * forearm;
        let shortening = Vec3::X * self.side * (-0.020 * activation * biceps);
        let muscular =
            (0.55 * biceps.max(triceps).max(forearm) + 0.35 * activation * biceps).clamp(0.0, 1.0);
        let bony_contact = 0.86 * belly((x - 1.12) / 0.105) * posterior * arm_gate;
        let firmness = muscular.max(bony_contact);
        MuscleSample {
            displacement: radial_direction * support_shift + shortening + antagonist,
            firmness,
        }
    }

    fn surface_section(&self, axial: f32, depth: f32, lateral: f32) -> Vec2 {
        let back = (-depth).max(0.0);
        let inward = depth.max(0.0);
        let half = 0.143 + 0.049 * ramp(inward, 0.0, 0.10);
        let t = ((axial + half) / (2.0 * half)).clamp(0.0, 1.0);
        let weight = ramp(t, 0.0, 1.0);
        let turn_rate = self.angle * 3.0 * t * (1.0 - t) / half;
        let mut shaped_depth = depth;
        if inward > 0.0 && turn_rate > 1.0e-5 {
            let limit = 0.78 / turn_rate;
            let shoulder = 0.22 * limit;
            let excess = (inward - (limit - shoulder)).max(0.0);
            let compressed = inward - excess * excess / (excess + shoulder);
            let pressure = ramp(turn_rate * compressed, 0.33, 0.71);
            let crease = belly((t - 0.53) / 0.125);
            shaped_depth = compressed - 0.0095 * crease * pressure;
        } else if back > 0.0 {
            let tip = belly((axial - 0.038) / 0.103)
                * ramp(back, 0.07, 0.16)
                * belly((lateral - 0.008) / 0.14);
            shaped_depth -= 0.020 * (self.angle * 0.5).sin() * tip;
        }
        let (sin, cos) = (self.angle * weight).sin_cos();
        Vec2::new(
            axial * cos - shaped_depth * sin,
            axial * sin + shaped_depth * cos,
        )
    }

    fn surface_point(&self, rest: Vec3, tissue: MuscleSample, sleeve: &ArmSleeve) -> Vec3 {
        if self.angle == 0.0 {
            return rest;
        }
        let point = rest + tissue.displacement;
        let offset = point - self.pivot;
        let reference = offset.x * self.side;
        let axial = sleeve.slide(reference, offset.z);
        let moved = self.surface_section(axial, offset.z, offset.y);
        self.pivot + Vec3::new(self.side * moved.x, offset.y, moved.y)
    }
}

impl ArmSleeve {
    fn new(elbow: &Elbow) -> Self {
        let mut samples = [[0.0; SLEEVE_STEPS + 1]; DEPTH_STEPS + 1];
        if elbow.angle == 0.0 {
            return Self(samples);
        }
        let step = (SLEEVE_MAX - SLEEVE_MIN) / SLEEVE_STEPS as f32;
        for (row, map) in samples.iter_mut().enumerate() {
            let depth = DEPTH_MIN + (DEPTH_MAX - DEPTH_MIN) * row as f32 / DEPTH_STEPS as f32;
            let mut length = [0.0; SLEEVE_STEPS + 1];
            let mut previous = elbow.surface_section(SLEEVE_MIN, depth, 0.008);
            for i in 1..=SLEEVE_STEPS {
                let next = elbow.surface_section(SLEEVE_MIN + i as f32 * step, depth, 0.008);
                length[i] = length[i - 1] + next.distance(previous);
                previous = next;
            }
            // Distribute surface length over a longer span without changing the bone transform.
            let mut segment = 1;
            for (i, axial) in map.iter_mut().enumerate() {
                let target = length[SLEEVE_STEPS] * i as f32 / SLEEVE_STEPS as f32;
                while segment < SLEEVE_STEPS && length[segment] < target {
                    segment += 1;
                }
                let proportion = (target - length[segment - 1])
                    / (length[segment] - length[segment - 1]).max(1.0e-6);
                *axial = SLEEVE_MIN + (segment as f32 - 1.0 + proportion) * step;
            }
        }
        Self(samples)
    }

    fn slide(&self, axial: f32, depth: f32) -> f32 {
        if !(SLEEVE_MIN..SLEEVE_MAX).contains(&axial) {
            return axial;
        }
        let s = ((axial - SLEEVE_MIN) / (SLEEVE_MAX - SLEEVE_MIN)) * SLEEVE_STEPS as f32;
        let d =
            ((depth - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN)).clamp(0.0, 1.0) * DEPTH_STEPS as f32;
        let i = (s as usize).min(SLEEVE_STEPS - 1);
        let j = (d as usize).min(DEPTH_STEPS - 1);
        let low = self.0[j][i] + (self.0[j][i + 1] - self.0[j][i]) * (s - i as f32);
        let high = self.0[j + 1][i] + (self.0[j + 1][i + 1] - self.0[j + 1][i]) * (s - i as f32);
        let fitted = low + (high - low) * (d - j as f32);
        let response = 0.92 - 0.43 * ramp(depth, -0.026, 0.06);
        let boundary = ramp(axial, SLEEVE_MIN, SLEEVE_MIN + 0.105)
            * (1.0 - ramp(axial, SLEEVE_MAX - 0.105, SLEEVE_MAX));
        axial + (fitted - axial) * response * boundary
    }
}

fn belly(t: f32) -> f32 {
    (1.0 - t * t).max(0.0).powi(2)
}

struct Joint {
    pivot: Vec3,
    along: Vec3,
    inward: Vec3,
    half_span: f32,
    angle: f32,
    arc: [Vec2; ARC_STEPS + 1],
}

impl Joint {
    fn new(pivot: Vec3, along: Vec3, inward: Vec3, half_span: f32, degrees: f32) -> Self {
        let mut result = Self {
            pivot,
            along,
            inward,
            half_span,
            angle: degrees.to_radians(),
            arc: [Vec2::ZERO; ARC_STEPS + 1],
        };
        let ds = 2.0 * half_span / ARC_STEPS as f32;
        for i in 0..ARC_STEPS {
            let t = (i as f32 + 0.5) / ARC_STEPS as f32;
            let turn = result.angle * turn_fraction(t);
            result.arc[i + 1] = result.arc[i] + ds * Vec2::new(turn.cos(), turn.sin());
        }
        result
    }

    fn frame(&self, axial: f32) -> (Vec3, Vec3) {
        let t = ((axial + self.half_span) / (2.0 * self.half_span)).clamp(0.0, 1.0);
        let sample = t * ARC_STEPS as f32;
        let index = (sample.floor() as usize).min(ARC_STEPS - 1);
        let angle = self.angle * turn_fraction(t);
        let (sin, cos) = angle.sin_cos();
        let along = self.along * cos + self.inward * sin;
        let inward = self.inward * cos - self.along * sin;
        let arc = self.arc[index].lerp(self.arc[index + 1], sample - index as f32);
        let center = self.pivot
            + self.along * (arc.x - self.half_span)
            + self.inward * arc.y
            + along * (axial - self.half_span).max(0.0);
        (center, inward)
    }

    fn bend(&self, point: Vec3) -> Vec3 {
        let offset = point - self.pivot;
        let reference_axial = offset.dot(self.along);
        if self.angle == 0.0 {
            return point;
        }
        let depth = offset.dot(self.inward);
        let side = offset - self.along * reference_axial - self.inward * depth;
        let slide_window = 1.0 - (reference_axial / (2.45 * self.half_span)).powi(2);
        let load = (-depth).max(0.0) * self.angle / (2.0 * self.half_span * (1.0 - END_EASE));
        let slide = 0.70 * load / (1.0 + load) * slide_window.max(0.0).powi(2);
        // Feed skin into the outside of the bend from the adjoining limb.
        // Fade the slide to zero before reaching the torso or the rigid ends.
        let axial = reference_axial * (1.0 - slide);
        if axial <= -self.half_span {
            return point + self.along * (axial - reference_axial);
        }
        let (center, inner_normal) = self.frame(axial);
        if axial >= self.half_span || depth <= 0.0 {
            return center + inner_normal * depth + side;
        }

        let t = (axial + self.half_span) / (2.0 * self.half_span);
        let rate = ramp(t, 0.0, END_EASE) * ramp(1.0 - t, 0.0, END_EASE);
        let curvature = rate * self.angle / (2.0 * self.half_span * (1.0 - END_EASE));
        // Softly flatten the inner thickness before it can cross the center of curvature.
        let limit = 0.82 / curvature.max(1.0e-5);
        let shoulder = 0.24 * limit;
        let extra = (depth - (limit - shoulder)).max(0.0);
        let packed = depth - extra * extra / (extra + shoulder);

        // Three shallow creases sit across the shortening direction, weighted by local squeeze.
        let compression = curvature * packed;
        let intensity = ramp(compression, 0.22, 0.67) * ramp(self.angle, 0.45, 1.55);
        let taper = ramp(t, 0.16, 0.32) * ramp(1.0 - t, 0.16, 0.32);
        let fold_phase = (t - 0.5) * std::f32::consts::TAU * 4.0;
        let recess = (0.5 + 0.5 * fold_phase.cos()).powi(3);
        let depth = packed - 0.011 * intensity * taper * recess;
        center + inner_normal * depth + side
    }
}

// Integrated smoothstep ramps preserve arc length and bring curvature to zero at the joins.
fn turn_fraction(t: f32) -> f32 {
    if t > 1.0 - END_EASE {
        return 1.0 - turn_fraction(1.0 - t);
    }
    if t < END_EASE {
        let s = t / END_EASE;
        END_EASE * s.powi(3) * (1.0 - 0.5 * s) / (1.0 - END_EASE)
    } else {
        (t - 0.5 * END_EASE) / (1.0 - END_EASE)
    }
}

pub(crate) fn fiber_change(
    radial: Vec3,
    axis: Vec3,
    from_center: f32,
    length_ratio: f32,
    weight: f32,
) -> Vec3 {
    // For approximately constant volume, cross-sectional area varies as 1 / length.
    let radius_change = length_ratio.sqrt().recip() - 1.0;
    weight * (radial * radius_change + axis * (from_center * (length_ratio - 1.0)))
}

fn leg_tissue(knee: &Joint, side: f32, point: Vec3, tone: f32) -> MuscleSample {
    let bend = (0.5 * knee.angle).sin();
    let axial = (point - knee.pivot).dot(knee.along);
    let leg_gate = ramp(point.x * side, 0.035, 0.17);
    let thigh = belly((axial + 0.43) / 0.38) * leg_gate;
    let calf = belly((axial - 0.37) / 0.25) * leg_gate;

    let thigh_radial = Vec3::new(point.x - side * 0.31, 0.0, point.z - 0.39);
    let calf_radial = Vec3::new(point.x - side * 0.42, 0.0, point.z - 0.42);
    let depth = thigh_radial.normalize_or_zero().dot(knee.inward);
    let calf_depth = calf_radial.normalize_or_zero().dot(knee.inward);
    let hamstring = thigh * ramp(depth, -0.10, 0.78);
    let quadriceps = thigh * ramp(-depth, -0.10, 0.78);
    let gastrocnemius = calf * ramp(calf_depth, -0.25, 0.80);
    let activation = bend * tone;

    let worked = fiber_change(
        thigh_radial,
        knee.along,
        axial + 0.43,
        1.0 - (0.07 * bend + 0.19 * activation),
        hamstring,
    );
    let stretched = fiber_change(
        thigh_radial,
        knee.along,
        axial + 0.43,
        1.0 + (0.11 * bend + 0.07 * activation),
        quadriceps,
    );
    let calf_change = fiber_change(
        calf_radial,
        knee.along,
        axial - 0.37,
        1.0 - (0.05 * bend + 0.12 * activation),
        gastrocnemius,
    );
    MuscleSample {
        displacement: worked + stretched + calf_change,
        firmness: (0.25 * thigh.max(calf)
            + activation * (0.44 * hamstring + 0.29 * quadriceps + 0.30 * gastrocnemius))
            .clamp(0.0, 1.0),
    }
}

const CALF_BAND_Y: f32 = -1.23;
const CALF_BAND_HALF_LENGTH: f32 = 0.22;

fn calf_axis(y: f32) -> Vec3 {
    Vec3::new(0.435 - 0.17 * (y - CALF_BAND_Y), y, 0.323)
}

fn compress_calf(point: Vec3, amount: f32) -> Vec3 {
    let offset = point.y - CALF_BAND_Y;
    let t = offset / CALF_BAND_HALF_LENGTH;
    if amount == 0.0 || t.abs() >= 1.0 {
        return point;
    }

    // Move material away from the band. The compact axial field fixes both ends.
    let load = 0.52 * amount;
    let envelope = 1.0 - t * t;
    let y = point.y + load * offset * envelope.powi(3);
    let axial_stretch = 1.0 + load * envelope.powi(2) * (1.0 - 7.0 * t * t);
    // The inverse area change makes the local volume ratio exactly one.
    let radial = (point - calf_axis(point.y)) * axial_stretch.sqrt().recip();
    calf_axis(y) + radial
}

/// Approximates the deforming muscle support beneath the simulated skin of the demo.
struct MuscleLayer {
    elbows: [Elbow; 2],
    sleeves: [ArmSleeve; 2],
    knees: [Joint; 2],
    tone: f32,
    calf_compression: f32,
}

impl MuscleLayer {
    fn new(pose: Pose) -> Self {
        let elbows = [pose.elbow(-1.0), pose.elbow(1.0)];
        let sleeves = [ArmSleeve::new(&elbows[0]), ArmSleeve::new(&elbows[1])];
        Self {
            elbows,
            sleeves,
            knees: [pose.knee(-1.0), pose.knee(1.0)],
            tone: pose.muscle_tone.clamp(0.0, 1.0),
            calf_compression: pose.calf_compression.clamp(0.0, 1.0),
        }
    }

    fn support_at(&self, rest: Vec3) -> (Vec3, f32) {
        let side = usize::from(rest.x >= 0.0);
        if rest.x.abs() > 0.70 && rest.y > 1.20 {
            let elbow = &self.elbows[side];
            let tissue = elbow.tissue(rest);
            let firmness = tissue.firmness;
            (
                elbow.surface_point(rest, tissue, &self.sleeves[side]),
                firmness,
            )
        } else {
            let knee = &self.knees[side];
            let sign = if side == 0 { -1.0 } else { 1.0 };
            let tissue = leg_tissue(knee, sign, rest, self.tone);
            let mut support = rest + tissue.displacement;
            if side == 1 {
                support = compress_calf(support, self.calf_compression);
            }
            (knee.bend(support), tissue.firmness)
        }
    }
}

impl Pose {
    pub fn driver_pose(self) -> [[f32; 4]; 4] {
        [
            self.left_elbow,
            self.right_elbow,
            self.left_knee,
            self.right_knee,
        ]
        .map(|degrees| Quat::from_rotation_x(degrees.to_radians()).to_array())
    }

    fn elbow(self, side: f32) -> Elbow {
        let angle = if side > 0.0 {
            self.left_elbow
        } else {
            self.right_elbow
        };
        Elbow::new(side, angle, self.muscle_tone)
    }

    fn knee(self, side: f32) -> Joint {
        let angle = if side > 0.0 {
            self.left_knee
        } else {
            self.right_knee
        };
        Joint::new(
            Vec3::new(side * 0.36, -0.79, 0.40),
            -Vec3::Y,
            -Vec3::Z,
            0.27,
            angle.clamp(0.0, KNEE_MAX),
        )
    }

    pub fn unpose_sculpt(
        self,
        rest: &[Vec3],
        deltas: &[(usize, Vec3)],
    ) -> Option<Vec<(usize, Vec3)>> {
        let muscles = MuscleLayer::new(self);
        deltas
            .iter()
            .map(|&(index, delta)| {
                let point = rest[index];
                let base = muscles.support_at(point).0;
                let step = 0.001;
                let derivative = |axis| (muscles.support_at(point + step * axis).0 - base) / step;
                let matrix = glam::Mat3::from_cols(
                    derivative(Vec3::X),
                    derivative(Vec3::Y),
                    derivative(Vec3::Z),
                );
                crate::sculpt::inverse_delta(matrix, delta).map(|local| (index, local))
            })
            .collect()
    }

    pub fn positions(self, rest: &[Vec3]) -> Vec<Vec3> {
        let mut support = Vec::with_capacity(rest.len());
        self.solve_support(rest, &mut support, &mut []);
        support
    }

    pub fn solve_support(self, rest: &[Vec3], support: &mut Vec<Vec3>, firmness: &mut [f32]) {
        let muscles = MuscleLayer::new(self);
        support.clear();
        for (i, &point) in rest.iter().enumerate() {
            let (posed, density) = muscles.support_at(point);
            if let Some(firmness) = firmness.get_mut(i) {
                *firmness = density;
            }
            support.push(posed);
        }
    }

    pub fn bones(self) -> impl Iterator<Item = [Vec3; 2]> {
        let upper = Vec3::new(0.0, 1.55, 0.30);
        let pelvis = Vec3::new(0.0, 0.39, 0.34);
        let core = [[Vec3::new(0.0, 1.90, 0.30), upper], [upper, pelvis]];
        core.into_iter()
            .chain([-1.0_f32, 1.0].into_iter().flat_map(move |side| {
                let shoulder = Vec3::new(side * 0.47, 1.66, 0.30);
                let hip = Vec3::new(side * 0.23, 0.38, 0.36);
                let elbow = self.elbow(side);
                let knee = self.knee(side);
                let wrist = elbow.distal_point(Vec3::new(side * 1.77, 1.59, 0.27));
                let ankle = knee.bend(Vec3::new(side * 0.48, -1.77, 0.36));
                let elbow_center = elbow.pivot;
                let knee_center = knee.frame(0.0).0;
                [
                    [upper, shoulder],
                    [shoulder, elbow_center],
                    [elbow_center, wrist],
                    [pelvis, hip],
                    [hip, knee_center],
                    [knee_center, ankle],
                ]
            }))
    }
}

fn ramp(value: f32, start: f32, end: f32) -> f32 {
    let t = ((value - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Surface;

    #[test]
    fn posing_moves_distal_segments_rigidly_and_keeps_the_torso() {
        let body = Surface::body();
        let pose = Pose {
            left_elbow: 62.0,
            left_knee: 50.0,
            ..Pose::default()
        };
        let moved = pose.positions(&body.rest);
        assert!(body
            .rest
            .iter()
            .zip(&moved)
            .filter(|(p, _)| p.x.abs() < 0.7 && p.y > 0.0)
            .all(|(p, q)| p == q));
        assert!(body
            .rest
            .iter()
            .zip(&moved)
            .any(|(p, q)| p.x > 1.8 && p.distance(*q) > 0.5));
        assert!(body
            .rest
            .iter()
            .zip(&moved)
            .any(|(p, q)| p.x > 0.0 && p.y < -1.7 && p.distance(*q) > 0.5));

        let [a, b] = [Vec3::new(1.63, 1.61, 0.3), Vec3::new(1.8, 1.58, 0.28)];
        let endpoints = pose.positions(&[a, b]);
        assert!((a.distance(b) - endpoints[0].distance(endpoints[1])).abs() < 1e-6);
    }

    #[test]
    fn deep_flexion_preserves_the_centerline_and_separates_inner_and_outer_strain() {
        let joint = Pose {
            left_knee: KNEE_MAX,
            ..Pose::default()
        }
        .knee(1.0);
        let center = joint.pivot;
        let length = |depth: f32| {
            (0..48)
                .map(|i| {
                    let a = -joint.half_span + (2.0 * joint.half_span / 48.0) * i as f32;
                    let b = a + 2.0 * joint.half_span / 48.0;
                    joint
                        .bend(center + joint.along * a + joint.inward * depth)
                        .distance(joint.bend(center + joint.along * b + joint.inward * depth))
                })
                .sum::<f32>()
        };
        let straight = 2.0 * joint.half_span;
        assert!((length(0.0) - straight).abs() < 0.001);
        assert!(length(0.09) < straight * 0.8);
        assert!(length(-0.09) > straight * 1.12);
        let a = joint.bend(center + joint.along * 0.40);
        let b = joint.bend(center + joint.along * 0.50);
        let direction = (b - a).normalize();
        assert!((direction.dot(joint.along) - KNEE_MAX.to_radians().cos()).abs() < 1e-5);
    }

    #[test]
    fn elbow_uses_a_fixed_hinge_and_rigid_forearm_length() {
        let hinge = Vec3::new(1.09, 1.63, 0.369);
        let wrist = Vec3::new(1.77, 1.59, 0.27);
        let ulnar_marker = Vec3::new(1.56, 1.61, 0.25);
        for angle in [0.0, 40.0, 90.0, ELBOW_MAX] {
            let elbow = Elbow::new(1.0, angle, 0.70);
            assert_eq!(elbow.distal_point(hinge), hinge);
            let w = elbow.distal_point(wrist);
            assert!((w.distance(hinge) - wrist.distance(hinge)).abs() < 1.0e-6);
            assert!(
                (w.distance(elbow.distal_point(ulnar_marker)) - wrist.distance(ulnar_marker)).abs()
                    < 1.0e-6
            );
            let axis = (elbow.distal_point(hinge + Vec3::X) - hinge).normalize();
            assert!((axis.x - angle.to_radians().cos()).abs() < 1.0e-6);
        }
    }

    #[test]
    fn calf_band_moves_volume_to_both_sides_of_the_compressed_region() {
        let radius = 0.12;
        let radius_at = |t: f32| {
            let y = CALF_BAND_Y + t * CALF_BAND_HALF_LENGTH;
            let start = calf_axis(y) + radius * Vec3::X;
            let end = compress_calf(start, 1.0);
            end.distance(calf_axis(end.y))
        };

        assert!(radius_at(0.0) < radius * 0.84);
        assert!(radius_at(-0.65) > radius * 1.16);
        assert!(radius_at(0.65) > radius * 1.16);
        assert!((radius_at(1.0) - radius).abs() < 1e-6);
        assert!((radius_at(-1.0) - radius).abs() < 1e-6);

        let body = crate::data::Surface::body();
        let compressed_pose = Pose {
            calf_compression: 1.0,
            ..Pose::default()
        };
        let compressed = compressed_pose.positions(&body.rest);
        let mut baseline_volume = 0.0;
        let mut compressed_volume = 0.0;
        // The radial flux has zero flux through the two open axial ends.
        let flux = |[a, b, c]: [Vec3; 3]| {
            let center = (a + b + c) / 3.0;
            (b - a).cross(c - a).dot(center - calf_axis(center.y)) * 0.25
        };
        for face in body.faces() {
            if face.iter().any(|&i| {
                let p = body.rest[i];
                p.x > 0.0 && (p.y - CALF_BAND_Y).abs() <= CALF_BAND_HALF_LENGTH
            }) {
                for edge in face[1..].windows(2) {
                    let triangle = [face[0], edge[0], edge[1]];
                    baseline_volume += flux(triangle.map(|i| body.rest[i]));
                    compressed_volume += flux(triangle.map(|i| compressed[i]));
                }
            }
        }
        let relative_error = (compressed_volume / baseline_volume - 1.0).abs();
        assert!(
            baseline_volume.abs() > 0.01 && relative_error < 0.02,
            "{relative_error:.5}"
        );
        assert!(body.rest.iter().zip(&compressed).all(|(rest, posed)| {
            (rest.x > 0.0 && (rest.y - CALF_BAND_Y).abs() < CALF_BAND_HALF_LENGTH) || rest == posed
        }));
    }

    #[test]
    fn arm_tone_builds_a_firmer_belly_without_moving_the_wrist_or_torso() {
        let passive = Pose {
            left_elbow: 100.0,
            muscle_tone: 0.0,
            ..Pose::default()
        };
        let active = Pose {
            muscle_tone: 1.0,
            ..passive
        };
        let points = [
            Vec3::new(0.80, 1.65, 0.44),
            Vec3::new(1.78, 1.63, 0.30),
            Vec3::new(0.36, 1.55, 0.41),
        ];
        let weak = passive.positions(&points);
        let mut strong = Vec::new();
        let mut firmness = [0.0; 3];
        active.solve_support(&points, &mut strong, &mut firmness);
        assert!(strong[0].z > weak[0].z + 0.013);
        assert!(firmness[0] > 0.65);
        assert_eq!(strong[1..], weak[1..]);
        assert_eq!(
            active.bones().collect::<Vec<_>>(),
            passive.bones().collect::<Vec<_>>()
        );
    }
}
