use std::{
    fs,
    io::{self, BufWriter, Write},
    path::Path,
};

use glam::{Mat3, Vec3};

use crate::{
    data::Surface,
    dynamic_normals::DynamicNormals,
    physics::Material,
    rig::{Pose, ELBOW_MAX, KNEE_MAX},
};

#[derive(Clone, Copy, Default)]
pub struct PrincipalStrain {
    pub min: f32,
    pub max: f32,
    // Undirected lines in the reference tangent plane. Zero at equal eigenvalues.
    pub min_axis: Vec3,
    pub max_axis: Vec3,
}

impl PrincipalStrain {
    pub fn from_tensor(normal: Vec3, tensor: Mat3) -> Self {
        let u = normal.any_orthonormal_vector();
        let v = normal.cross(u);
        let eu = tensor * u;
        let a = u.dot(eu);
        let b = v.dot(eu);
        let c = v.dot(tensor * v);
        let mean = 0.5 * (a + c);
        let delta = 0.5 * (a - c);
        let radius = delta.hypot(b);
        let (min_axis, max_axis) = if radius > 1.0e-5 {
            let theta = 0.5 * b.atan2(delta);
            let (sin, cos) = theta.sin_cos();
            (-u * sin + v * cos, u * cos + v * sin)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };
        Self {
            min: mean - radius,
            max: mean + radius,
            min_axis,
            max_axis,
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub enum StrainView {
    #[default]
    Off,
    Minimum,
    Maximum,
}

impl StrainView {
    pub fn enabled(self) -> bool {
        self != Self::Off
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Minimum => "Minimum principal",
            Self::Maximum => "Maximum principal",
        }
    }

    pub fn encode(self, value: PrincipalStrain) -> f32 {
        let principal = if self == Self::Minimum {
            value.min
        } else {
            value.max
        };
        (0.5 + principal * 2.0).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy)]
enum Joint {
    Elbow,
    Knee,
}

impl Joint {
    fn name(self) -> &'static str {
        match self {
            Self::Elbow => "elbow",
            Self::Knee => "knee",
        }
    }

    fn angles(self) -> [i32; 6] {
        match self {
            Self::Elbow => [0, 30, 60, 90, 120, ELBOW_MAX as i32],
            Self::Knee => [0, 30, 60, 90, 120, KNEE_MAX as i32],
        }
    }

    fn pose(self, left: bool, angle: i32) -> Pose {
        let mut pose = Pose::default();
        let target = match (self, left) {
            (Self::Elbow, true) => &mut pose.left_elbow,
            (Self::Elbow, false) => &mut pose.right_elbow,
            (Self::Knee, true) => &mut pose.left_knee,
            (Self::Knee, false) => &mut pose.right_knee,
        };
        *target = angle as f32;
        pose
    }

    fn region(self, p: Vec3, left: bool) -> Option<&'static str> {
        if (p.x > 0.0) != left {
            return None;
        }
        // Model-space ROIs in the bundled body's T-pose.
        let (inside, midline) = match self {
            Self::Elbow => (
                (p.x.abs() - 1.09).abs() < 0.16 && (p.y - 1.63).abs() < 0.23,
                0.30,
            ),
            Self::Knee => (
                (p.y + 0.79).abs() < 0.16 && (0.09..0.68).contains(&p.x.abs()),
                0.40,
            ),
        };
        if !inside {
            return None;
        }
        if p.z > midline + 0.025 {
            Some("anterior")
        } else if p.z < midline - 0.025 {
            Some("posterior")
        } else {
            None
        }
    }
}

fn percentile(values: &mut [f32], p: f32) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    let index = ((values.len() - 1) as f32 * p).round() as usize;
    values[index]
}

pub fn write_report(folder: &Path) -> io::Result<()> {
    fs::create_dir_all(folder)?;
    let surface = Surface::body();
    let mut analyzer = DynamicNormals::new(&surface);
    let mask = vec![1.0; surface.rest.len()];
    let material = Material::default();

    let mut field = BufWriter::new(fs::File::create(folder.join("joint-strain-field.csv"))?);
    let mut summary = BufWriter::new(fs::File::create(folder.join("joint-strain-summary.csv"))?);
    writeln!(field, "joint,side,angle_deg,roi,vertex,rest_x_ktf,rest_y_ktf,rest_z_ktf,dx_ktf,dy_ktf,dz_ktf,e_min_green_lagrange,e_max_green_lagrange,min_axis_x,min_axis_y,min_axis_z,max_axis_x,max_axis_y,max_axis_z")?;
    writeln!(summary, "joint,side,angle_deg,roi,samples,p10_e_min,p50_e_min,p50_e_max,p90_e_max,p90_displacement_ktf")?;

    for joint in [Joint::Elbow, Joint::Knee] {
        for (left, side) in [(true, "left"), (false, "right")] {
            for angle in joint.angles() {
                let posed = joint.pose(left, angle).positions(&surface.rest);
                analyzer.measure(&surface, &posed, &material, &mask, 1.0);
                let samples: Vec<_> = analyzer.principal_strains().collect();
                for roi in ["anterior", "posterior"] {
                    let mut min = Vec::new();
                    let mut max = Vec::new();
                    let mut distance = Vec::new();
                    for (i, (&rest, (&position, value))) in surface
                        .rest
                        .iter()
                        .zip(posed.iter().zip(&samples))
                        .enumerate()
                    {
                        if joint.region(rest, left) != Some(roi) {
                            continue;
                        }
                        let delta = position - rest;
                        let lo = value.min_axis;
                        let hi = value.max_axis;
                        min.push(value.min);
                        max.push(value.max);
                        distance.push(delta.length());
                        writeln!(field,
                            "{},{side},{angle},{roi},{i},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.7},{:.7},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                            joint.name(), rest.x, rest.y, rest.z, delta.x, delta.y, delta.z,
                            value.min, value.max, lo.x, lo.y, lo.z, hi.x, hi.y, hi.z)?;
                    }
                    if min.is_empty() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Empty ROI: {} {side} {roi}", joint.name()),
                        ));
                    }
                    writeln!(
                        summary,
                        "{},{side},{angle},{roi},{},{:.7},{:.7},{:.7},{:.7},{:.6}",
                        joint.name(),
                        min.len(),
                        percentile(&mut min, 0.1),
                        percentile(&mut min, 0.5),
                        percentile(&mut max, 0.5),
                        percentile(&mut max, 0.9),
                        percentile(&mut distance, 0.9)
                    )?;
                }
            }
        }
    }
    field.flush()?;
    summary.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn strain_separates_rotated_compression_and_extension() {
        let angle = Quat::from_rotation_z(0.37);
        let basis = Mat3::from_quat(angle);
        let tensor = basis * Mat3::from_diagonal(Vec3::new(0.23, -0.14, 0.0)) * basis.transpose();
        let value = PrincipalStrain::from_tensor(Vec3::Z, tensor);
        assert!((value.min + 0.14).abs() < 1.0e-6);
        assert!((value.max - 0.23).abs() < 1.0e-6);
        assert!(value.min_axis.dot(angle * Vec3::Y).abs() > 0.99999);
        assert!(value.max_axis.dot(angle * Vec3::X).abs() > 0.99999);
    }

    #[test]
    fn strain_does_not_report_an_axis_for_an_isotropic_tangent() {
        let value = PrincipalStrain::from_tensor(Vec3::Y, Mat3::from_diagonal(Vec3::splat(0.08)));
        assert_eq!(value.min_axis, Vec3::ZERO);
        assert_eq!(value.max_axis, Vec3::ZERO);
        assert!((value.min - 0.08).abs() < 1.0e-6);
    }
}
