use glam::Vec3;

use super::{Model, SurfacePoint};
use crate::surface_snap::Index;

pub(super) enum MirrorPoint {
    Center,
    Partner(SurfacePoint),
}

pub(super) struct SurfaceSymmetry {
    origin: Vec3,
    normal: Vec3,
    rest: Index,
}

impl SurfaceSymmetry {
    pub(super) fn new(model: &Model) -> Self {
        let (origin, normal) = model.rig.rest_symmetry_plane();
        Self {
            origin,
            normal,
            rest: Index::for_rest_display(&model.surface),
        }
    }

    pub(super) fn mirror(&self, anchor: SurfacePoint) -> Option<MirrorPoint> {
        // The unposed surface is normalized to an extent of 4.3 KTF units.
        const CENTER_TOLERANCE: f32 = 0.004;
        const MAX_PROJECTION_GAP: f32 = 0.10;

        let point = anchor.position(self.rest.triangle(anchor.triangle)?);
        let side = (point - self.origin).dot(self.normal);
        if side.abs() <= CENTER_TOLERANCE {
            return Some(MirrorPoint::Center);
        }

        let reflected = point - 2.0 * side * self.normal;
        let hit = self.rest.nearest(reflected, MAX_PROJECTION_GAP, None)?;
        let hit_side = (hit.point - self.origin).dot(self.normal);
        if hit_side * side >= 0.0 {
            return None;
        }

        let [a, b, c] = self.rest.triangle(hit.face)?;
        let normal = (b - a).cross(c - a);
        let weights = Vec3::new(
            (b - hit.point).cross(c - hit.point).dot(normal),
            (c - hit.point).cross(a - hit.point).dot(normal),
            (a - hit.point).cross(b - hit.point).dot(normal),
        )
        .max(Vec3::ZERO);
        let sum = weights.element_sum();
        if !sum.is_finite() || sum <= f32::MIN_POSITIVE {
            return None;
        }
        Some(MirrorPoint::Partner(SurfacePoint {
            triangle: hit.face,
            barycentric: (weights / sum).to_array(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{body_mesh::BodyMesh, data::Surface};

    #[test]
    fn surface_point_symmetry_uses_the_rest_plane_and_render_order() {
        let origin = Vec3::new(0.6, 0.1, -0.5);
        let normal = Vec3::new(0.8, 0.0, 0.6);
        let across = normal.cross(Vec3::Y);
        let transform = |p: Vec3| origin + normal * p.x + Vec3::Y * p.y + across * p.z;
        let rest = [
            Vec3::new(-1., 0., 0.),
            Vec3::new(0., 0., 0.),
            Vec3::new(0., 1., 0.),
            Vec3::new(1., 0., 0.),
        ]
        .map(transform)
        .to_vec();
        let surface = Surface {
            rest,
            quads: Vec::new(),
            body_faces: vec![Box::from([0, 1, 2]), Box::from([1, 3, 2])],
        };
        let symmetry = SurfaceSymmetry {
            origin,
            normal,
            rest: Index::for_rest_display(&surface),
        };
        let display = Index::for_display(&BodyMesh::new(&surface, &[0.; 4]));
        for id in 0..6 {
            assert_eq!(symmetry.rest.triangle(id), display.triangle(id));
        }
        let anchor = SurfacePoint {
            triangle: 0,
            barycentric: [0.2, 0.3, 0.5],
        };
        let expected = transform(Vec3::new(0.2 + 0.5 / 3.0, 0.5 / 3.0, 0.));
        let Some(MirrorPoint::Partner(partner)) = symmetry.mirror(anchor) else {
            panic!("expected an opposite-side mesh attachment");
        };
        assert!(
            partner
                .position(display.triangle(partner.triangle).unwrap())
                .distance(expected)
                < 1e-5
        );
        assert!(matches!(
            symmetry.mirror(SurfacePoint {
                triangle: 1,
                barycentric: [0.5, 0.5, 0.]
            }),
            Some(MirrorPoint::Center)
        ));
    }
}
