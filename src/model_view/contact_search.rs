use std::collections::BTreeSet;

use glam::Vec3;

use super::anatomy_project::{MarkedSurfacePoint, SurfacePoint};

#[derive(Clone, Copy)]
pub(super) struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

impl Bounds {
    pub(super) fn triangle([a, b, c]: [Vec3; 3]) -> Self {
        Self {
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub(super) fn padded(self, distance: f32) -> Self {
        Self {
            min: self.min - Vec3::splat(distance),
            max: self.max + Vec3::splat(distance),
        }
    }

    pub(super) fn overlaps(self, other: Self) -> bool {
        !self.min.cmpgt(other.max).any() && !self.max.cmplt(other.min).any()
    }
}

pub(super) struct ContactSearch {
    attachments: Vec<SurfacePoint>,
    near_markings: Vec<bool>,
    pub(super) rest_centers: Vec<Vec3>,
    pub(super) marked_faces: usize,
}

impl ContactSearch {
    pub(super) fn new(
        chest_faces: &[[usize; 3]],
        patch: &[[usize; 3]],
        marks: &[MarkedSurfacePoint],
        rest: &[Vec3],
    ) -> Option<Self> {
        let patch_vertices: BTreeSet<_> = patch.iter().flatten().copied().collect();
        let near_markings: Vec<_> = chest_faces
            .iter()
            .map(|face| face.iter().any(|id| patch_vertices.contains(id)))
            .collect();
        let marked_faces = near_markings.iter().filter(|&&inside| inside).count();
        if marked_faces == 0 {
            return None;
        }
        Some(Self {
            attachments: marks.iter().map(|point| point.attachment).collect(),
            near_markings,
            rest_centers: chest_faces
                .iter()
                .map(|face| face.map(|id| rest[id]).into_iter().sum::<Vec3>() / 3.0)
                .collect(),
            marked_faces,
        })
    }

    pub(super) fn matches(&self, marks: &[MarkedSurfacePoint]) -> bool {
        self.attachments
            .iter()
            .copied()
            .eq(marks.iter().map(|point| point.attachment))
    }

    pub(super) fn prepare(&self, faces: &[[usize; 3]], points: &[Vec3]) -> Option<PreparedSearch> {
        if faces.len() != self.near_markings.len() {
            return None;
        }
        // Numerical padding protects the early rejection before the existing narrow phase.
        const FACE_PAD: f32 = 0.00001;
        const REGION_PAD: f32 = 0.025;
        let mut bounds = Vec::with_capacity(faces.len());
        let mut marked = None::<Bounds>;
        for (face, &in_region) in faces.iter().zip(&self.near_markings) {
            let triangle = face.map(|id| points[id]);
            if triangle.iter().any(|point| !point.is_finite()) {
                return None;
            }
            let face = Bounds::triangle(triangle);
            bounds.push(face);
            if in_region {
                marked = Some(marked.map_or(face, |region| region.union(face)));
            }
        }
        Some(PreparedSearch {
            bounds,
            marked: marked?.padded(REGION_PAD),
            face_pad: FACE_PAD,
        })
    }

    pub(super) fn rejects(&self, face: usize, reaches_region: bool) -> bool {
        !reaches_region && self.near_markings[face]
    }
}

pub(super) struct PreparedSearch {
    pub(super) bounds: Vec<Bounds>,
    pub(super) marked: Bounds,
    pub(super) face_pad: f32,
}
