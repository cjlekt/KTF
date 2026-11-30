use glam::{Mat3, Quat, Vec3};
use serde::Serialize;

#[derive(Clone, Copy)]
pub(crate) struct SupportFrame {
    pub origin: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Copy)]
pub(crate) struct ThoraxPatch {
    pub center: Vec3,
    pub basis: Mat3,
    pub width: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct ShoulderRest {
    pub patch: ThoraxPatch,
    pub arm_direction: Vec3,
    pub scapula_pivot: Vec3,
    pub acromion: Vec3,
    pub side: f32,
    pub coupling: f32,
}

#[derive(Clone, Copy, Serialize)]
pub(crate) struct JointSolution {
    pub slide: [f32; 3],
    pub scapula: [f32; 4],
    pub clavicle: [f32; 4],
    pub slide_angle_deg: f32,
    pub shoulder_shift: [f32; 3],
    pub acromial_residual: f32,
    pub length_error: f32,
}

fn limited(q: Quat, limit: f32) -> Quat {
    let axis = q.to_scaled_axis();
    Quat::from_scaled_axis(axis.clamp_length_max(limit))
}

pub(crate) fn solve(
    rest: ShoulderRest,
    arm_direction: Vec3,
    clavicle_vector: Vec3,
    strength: f32,
) -> Option<JointSolution> {
    let patch = rest.patch;
    let [right, up, forward] = [patch.basis.x_axis, patch.basis.y_axis, patch.basis.z_axis];
    let direction = arm_direction.try_normalize()?;
    let clavicle_axis = clavicle_vector.try_normalize()?;
    let perpendicular = right * rest.side;
    // KTF-INVARIANT KTF-044: a simple thoracic patch is calibrated for
    // reachable shoulder directions. Fade procedural assistance on deep
    // medial stress poses without clamping or changing the authored arm.
    let t = ((direction.dot(perpendicular) + 0.90) / 0.32).clamp(0., 1.);
    let strength = strength.clamp(0., 1.) * t * t * (3. - 2. * t);
    let elevation =
        direction.dot(up).clamp(-1., 1.).asin() - rest.arm_direction.dot(up).clamp(-1., 1.).asin();
    let excursion = (direction - rest.arm_direction).dot(forward).clamp(-1., 1.);
    if elevation.abs() + excursion.abs() < 1e-5 || strength == 0. {
        return None;
    }
    // KTF-DOC KTF-043: slide on an elliptical thoracic patch at constant local
    // radial offset. The bind position includes the soft-tissue separation.
    let pivot = patch.basis.transpose() * (rest.scapula_pivot - patch.center);
    let width = patch.width;
    let rx = width * 0.43;
    let rz = width * 0.28;
    let radial = (pivot.x / rx).hypot(pivot.z / rz).max(0.1);
    let theta = (pivot.x / rx).atan2(-pivot.z / rz);
    let slide_angle =
        (0.21 * excursion - 0.07 * elevation).clamp(-0.19, 0.19) * rest.side * strength;
    let (sin0, cos0) = theta.sin_cos();
    let (sin1, cos1) = (theta + slide_angle).sin_cos();
    let slide = patch.basis
        * Vec3::new(
            radial * rx * (sin1 - sin0),
            width * (0.055 * elevation).clamp(-0.040, 0.055) * strength,
            radial * rz * (cos0 - cos1),
        );
    let upward = (0.34 * elevation + 0.04 * excursion.abs() * elevation).clamp(-0.22, 0.41);
    let tilt = (0.15 * elevation - 0.045 * excursion).clamp(-0.14, 0.20);
    let scapula = Quat::from_axis_angle(up, slide_angle)
        * Quat::from_axis_angle(perpendicular.cross(up), upward * strength)
        * Quat::from_axis_angle(perpendicular, tilt * strength);
    let lever = rest.acromion - rest.scapula_pivot;
    let acromion_travel = slide + scapula * lever - lever;
    let target = (clavicle_vector + acromion_travel * rest.coupling).try_normalize()?;
    let to_target = limited(Quat::from_rotation_arc(clavicle_axis, target), 0.19);
    let axial = ((0.19 + 0.065 * excursion) * elevation).clamp(-0.13, 0.27) * strength;
    let clavicle = (to_target * Quat::from_axis_angle(clavicle_axis, axial)).normalize();
    let span = clavicle * clavicle_vector;
    let shift = span - clavicle_vector;
    Some(JointSolution {
        slide: slide.to_array(),
        scapula: scapula.normalize().to_array(),
        clavicle: clavicle.to_array(),
        slide_angle_deg: slide_angle.to_degrees(),
        shoulder_shift: shift.to_array(),
        acromial_residual: (shift - acromion_travel).length(),
        length_error: (clavicle_vector.length() - span.length()).abs(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_slide_clavicle_length_and_common_rigid_motion() {
        let rest = ShoulderRest {
            patch: ThoraxPatch {
                center: Vec3::ZERO,
                basis: Mat3::IDENTITY,
                width: 1.,
            },
            arm_direction: Vec3::X,
            scapula_pivot: Vec3::new(0.24, -0.2, -0.28),
            acromion: Vec3::new(0.47, 0.02, -0.07),
            side: 1.,
            coupling: 0.58,
        };
        let arm = Vec3::new(0.35, 0.9, 0.3);
        let span = Vec3::new(0.42, 0.06, -0.06);
        let a = solve(rest, arm, span, 1.).unwrap();
        assert!(a.length_error < 1e-6);
        assert!(a.slide_angle_deg.abs() <= 0.19_f32.to_degrees());
        assert!(Vec3::from(a.shoulder_shift).length() > 1e-4);
        assert!(solve(rest, Vec3::X, span, 1.).is_none());
        assert!(solve(rest, Vec3::NEG_X, span, 1.).is_none());
        let r = Quat::from_rotation_x(0.57);
        let rotated = ShoulderRest {
            patch: ThoraxPatch {
                basis: Mat3::from_quat(r),
                ..rest.patch
            },
            arm_direction: r * rest.arm_direction,
            scapula_pivot: r * rest.scapula_pivot,
            acromion: r * rest.acromion,
            ..rest
        };
        let b = solve(rotated, r * arm, r * span, 1.).unwrap();
        assert!((r * Vec3::from(a.shoulder_shift)).distance(Vec3::from(b.shoulder_shift)) < 1e-6);
    }
}
