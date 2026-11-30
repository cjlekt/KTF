use std::time::Instant;

use glam::{DVec3, Vec3};
use serde::Serialize;

#[derive(Clone, Copy)]
struct Triangle {
    id: usize,
    corners: [usize; 3],
    inverse: [f64; 3],
    rest_quality: f64,
}

#[derive(Serialize)]
struct Strain {
    min_stretch: f64,
    max_stretch: f64,
    area_ratio: f64,
    shear: Option<f64>,
    inverted: Option<bool>,
}

impl Triangle {
    fn new(id: usize, corners: [usize; 3], positions: &[Vec3]) -> Option<Self> {
        let [a, b, c] = corners.map(|index| positions[index].as_dvec3());
        let e1 = b - a;
        let e2 = c - a;
        let x = e1.length();
        let area = e1.cross(e2).length();
        let rest_quality = area
            / e1.length_squared()
                .max(e2.length_squared())
                .max((c - b).length_squared());
        if !rest_quality.is_finite() || rest_quality < 1e-8 {
            return None;
        }
        let u = e1.dot(e2) / x;
        let h = area / x;
        Some(Self {
            id,
            corners,
            inverse: [x.recip(), -u / (x * h), h.recip()],
            rest_quality,
        })
    }

    fn evaluate(self, positions: &[Vec3], oriented_normal: Option<DVec3>) -> Option<Strain> {
        let [a, b, c] = self.corners.map(|index| positions[index].as_dvec3());
        let [xx, xy, yy] = self.inverse;
        let x = (b - a) * xx;
        let y = (b - a) * xy + (c - a) * yy;
        let a = x.length_squared();
        let b = x.dot(y);
        let c = y.length_squared();
        let cross = x.cross(y);
        let area = cross.length();
        let maximum = ((a + c + (a - c).hypot(2. * b)) * 0.5).sqrt();
        if !maximum.is_finite() || !area.is_finite() {
            return None;
        }
        // KTF-DOC KTF-039: multiplying the singular values gives area change.
        // Dividing by the larger value avoids cancellation in compressed triangles.
        Some(Strain {
            min_stretch: if maximum > 0. { area / maximum } else { 0. },
            max_stretch: maximum,
            area_ratio: area,
            shear: (a > 0. && c > 0.).then(|| (b / (a * c).sqrt()).clamp(-1., 1.)),
            inverted: oriented_normal
                .and_then(DVec3::try_normalize)
                .filter(|_| area > 1e-10)
                .map(|normal| cross.dot(normal) < 0.),
        })
    }
}

pub(crate) struct SurfaceDiagnostics {
    elements: Vec<Triangle>,
    labels: Vec<Option<String>>,
    invalid_rest: usize,
    count: usize,
}

#[derive(Serialize)]
pub(crate) struct SurfaceMetrics {
    pub elements: usize,
    invalid_rest: usize,
    invalid_pose: usize,
    degenerate: usize,
    critical: usize,
    poorly_conditioned_rest: usize,
    max_stretch_poor_rest: Option<f64>,
    min_stretch: f64,
    max_stretch: f64,
    min_area_ratio: f64,
    max_area_ratio: f64,
    max_abs_shear: f64,
    max_residual: f64,
    geometry_ms: f64,
    events: Vec<Event>,
}

#[derive(Serialize)]
struct Event {
    id: &'static str,
    task: &'static str,
    frame: usize,
    severity: &'static str,
    algorithm: &'static str,
    face: usize,
    vertices: [usize; 3],
    joint_regions: [Option<String>; 3],
    metrics: Option<Strain>,
    residual: f64,
    rest_quality: f64,
    conditioned: bool,
    limits: Limits,
    correction: &'static str,
    source: (&'static str, &'static str, u32),
    elapsed_ms: f64,
}

#[derive(Clone, Copy, Serialize)]
struct Limits {
    minimum: f64,
    maximum: f64,
    area_minimum: f64,
    area_maximum: f64,
    shear: f64,
}

const PROBE_LIMITS: Limits = Limits {
    minimum: 0.25,
    maximum: 2.5,
    area_minimum: 0.10,
    area_maximum: 3.,
    shear: 0.85,
};
const EVENT_LIMIT: usize = 24;
const WEAK_REST_QUALITY: f64 = 1e-4;

impl SurfaceDiagnostics {
    pub(crate) fn new(surface: &crate::data::Surface, labels: Vec<Option<String>>) -> Self {
        let mut invalid_rest = 0;
        let elements = surface
            .body_faces
            .iter()
            .enumerate()
            .filter_map(|(id, face)| {
                let corners = <[usize; 3]>::try_from(face.as_ref()).ok()?;
                let triangle = Triangle::new(id, corners, &surface.rest);
                invalid_rest += usize::from(triangle.is_none());
                triangle
            })
            .collect();
        Self {
            elements,
            labels,
            invalid_rest,
            count: surface.rest.len(),
        }
    }

    pub(crate) fn measure(&self, frame: usize, positions: &[Vec3]) -> SurfaceMetrics {
        assert_eq!(positions.len(), self.count);
        let start = Instant::now();
        let mut result = SurfaceMetrics {
            elements: self.elements.len(),
            invalid_rest: self.invalid_rest,
            invalid_pose: 0,
            degenerate: 0,
            critical: 0,
            poorly_conditioned_rest: 0,
            max_stretch_poor_rest: None,
            min_stretch: 1.,
            max_stretch: 1.,
            min_area_ratio: 1.,
            max_area_ratio: 1.,
            max_abs_shear: 0.,
            max_residual: 0.,
            geometry_ms: 0.,
            events: Vec::with_capacity(EVENT_LIMIT),
        };
        let limits = PROBE_LIMITS;
        let mut low_confidence = Vec::with_capacity(4);
        for &element in &self.elements {
            let metrics = element.evaluate(positions, None);
            let conditioned = element.rest_quality >= WEAK_REST_QUALITY;
            result.poorly_conditioned_rest += usize::from(!conditioned);
            let (rank, invalid) = if let Some(strain) = &metrics {
                let shear = strain.shear.unwrap_or_default().abs();
                if conditioned {
                    result.min_stretch = result.min_stretch.min(strain.min_stretch);
                    result.max_stretch = result.max_stretch.max(strain.max_stretch);
                    result.min_area_ratio = result.min_area_ratio.min(strain.area_ratio);
                    result.max_area_ratio = result.max_area_ratio.max(strain.area_ratio);
                    result.max_abs_shear = result.max_abs_shear.max(shear);
                } else {
                    result.max_stretch_poor_rest = Some(
                        result
                            .max_stretch_poor_rest
                            .map_or(strain.max_stretch, |old| old.max(strain.max_stretch)),
                    );
                }
                let residual = (1. - strain.min_stretch / limits.minimum)
                    .max(strain.max_stretch / limits.maximum - 1.)
                    .max(1. - strain.area_ratio / limits.area_minimum)
                    .max(strain.area_ratio / limits.area_maximum - 1.)
                    .max(shear / limits.shear - 1.)
                    .max(0.);
                let degenerate = strain.min_stretch < 1e-4;
                result.degenerate += usize::from(degenerate);
                (residual, degenerate)
            } else {
                result.invalid_pose += 1;
                (f64::MAX, true)
            };
            result.critical += usize::from(invalid);
            if conditioned || invalid {
                result.max_residual = result.max_residual.max(rank);
            }
            if rank == 0. && !invalid {
                continue;
            }
            // KTF-RISK KTF-040: a skinny reference triangle can magnify float
            // noise at the bind pose. Keep its evidence in a separate quota.
            let (events, capacity) = if conditioned || invalid {
                (&mut result.events, EVENT_LIMIT - 4)
            } else {
                (&mut low_confidence, 4)
            };
            let index = events.partition_point(|other: &Event| {
                (other.severity == "critical", other.residual) >= (invalid, rank)
            });
            if index >= capacity {
                continue;
            }
            if events.len() == capacity {
                events.pop();
            }
            events.insert(
                index,
                Event {
                    id: "KTF-039",
                    task: "skinning.surface",
                    frame,
                    severity: if invalid {
                        "critical"
                    } else if conditioned {
                        "detected"
                    } else {
                        "uncertain_reference"
                    },
                    algorithm: "triangle_deformation_gradient",
                    face: element.id,
                    vertices: element.corners,
                    joint_regions: element
                        .corners
                        .map(|id| self.labels.get(id).cloned().flatten()),
                    metrics,
                    residual: rank,
                    rest_quality: element.rest_quality,
                    conditioned,
                    limits,
                    correction: "observation_only",
                    source: (file!(), "SurfaceDiagnostics::measure", line!()),
                    elapsed_ms: 0.,
                },
            );
        }
        result.events.extend(low_confidence);
        result.geometry_ms = start.elapsed().as_secs_f64() * 1000.;
        for event in &mut result.events {
            event.elapsed_ms = result.geometry_ms;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_gradient_measures_directional_strain_and_explicit_orientation() {
        let rest = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let triangle = Triangle::new(0, [0, 1, 2], &rest).unwrap();
        let moved = rest.map(|p| glam::Quat::from_rotation_x(2.3) * p + Vec3::Z);
        let rigid = triangle.evaluate(&moved, None).unwrap();
        assert!((rigid.min_stretch - 1.).abs() < 1e-6);
        assert!(rigid.inverted.is_none());
        let strain = triangle
            .evaluate(&[Vec3::ZERO, Vec3::X * 2., -Vec3::Y * 0.5], Some(DVec3::Z))
            .unwrap();
        assert_eq!(
            (strain.min_stretch, strain.max_stretch, strain.area_ratio),
            (0.5, 2., 1.)
        );
        assert_eq!(strain.inverted, Some(true));
        assert!(Triangle::new(0, [0, 1, 1], &rest).is_none());
    }
}
