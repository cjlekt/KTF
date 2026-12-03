use serde::Serialize;

use super::anatomy_project::{Document, SurfacePoint, SurfacePointId};
use crate::body_mesh::BodyMesh;

#[derive(Serialize)]
pub(super) struct BoneLandmarkInput {
    pub version: u32,
    pub coordinates: BoneLandmarkCoordinates,
    pub points: Vec<BoneLandmark>,
    pub pairs: Vec<[SurfacePointId; 2]>,
}

#[derive(Serialize)]
pub(super) struct BoneLandmarkCoordinates {
    pub axes: &'static str,
    pub origin: &'static str,
    pub unit: &'static str,
}

#[derive(Serialize)]
pub(super) struct BoneLandmark {
    pub id: SurfacePointId,
    pub position: [f32; 3],
    #[serde(flatten)]
    pub attachment: SurfacePoint,
}

impl BoneLandmarkInput {
    pub(super) fn from_mesh(
        document: &Document,
        mesh: &BodyMesh,
        meters_per_model_unit: f32,
    ) -> Result<Self, String> {
        let points = document
            .surface_points
            .iter()
            .map(|point| {
                let triangle = mesh
                    .triangle_positions(point.attachment.triangle)
                    .ok_or("Опорная точка ссылается на отсутствующий треугольник.")?;
                let position = point.attachment.position(triangle) * meters_per_model_unit;
                if !position.is_finite() {
                    return Err("Не удалось вычислить координаты опорной точки.");
                }
                Ok(BoneLandmark {
                    id: point.id,
                    position: position.to_array(),
                    attachment: point.attachment,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let pairs = document
            .surface_point_pairs
            .iter()
            .map(|&[a, b]| {
                points
                    .get(a)
                    .zip(points.get(b))
                    .map(|(a, b)| [a.id, b.id])
                    .ok_or("Некорректная пара опорных точек.")
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            version: 1,
            coordinates: BoneLandmarkCoordinates {
                axes: "right-handed glTF XYZ, Y up",
                origin: "center of the bind-pose model bounds",
                unit: "meter",
            },
            points,
            pairs,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use glam::Vec3;

    use super::*;
    use crate::{
        imported_rig::ImportedRig,
        model_view::{anatomy_project::Project, arm_joints},
    };

    #[test]
    #[ignore = "requires a local KAF_LANDMARK_CONTROL_PROJECT"]
    fn bone_landmark_input_reads_saved_markings_and_follows_pose() {
        let path = PathBuf::from(std::env::var_os("KAF_LANDMARK_CONTROL_PROJECT").unwrap());
        let raw: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let raw_points: Vec<SurfacePoint> =
            serde_json::from_value(raw["anatomy"]["surface_points"].clone()).unwrap();
        assert!(!raw_points.is_empty());
        let project = Project::open(&path).unwrap();
        let (mut rig, surface) = ImportedRig::load(&project.resource.path).unwrap();
        project.validate_rig(&rig, surface.rest.len()).unwrap();

        let mask = vec![0.0; surface.rest.len()];
        let mut mesh = BodyMesh::new(&surface, &mask);
        project
            .anatomy
            .validate_surface_points(mesh.indices.len() / 3)
            .unwrap();
        let scale = rig.world_units_per_ktf_unit;
        let configuration = project.anatomy.current();
        rig.preserve_volume = configuration.components.preserve_volume;
        rig.shoulder_assist_enabled = configuration.components.shoulder_assist;
        let mut offsets = vec![Vec3::ZERO; rig.node_count()];
        rig.manual_translation_mm.resize(offsets.len(), Vec3::ZERO);
        for (&id, edit) in &configuration.manual {
            offsets[id] = Vec3::from_array(edit.rotation_deg);
            rig.manual_translation_mm[id] = Vec3::from_array(edit.translation_mm);
        }
        let points = rig.evaluate(None, 0.0, &offsets);
        mesh.update(&surface, &points, &mask, false);
        let saved_pose = BoneLandmarkInput::from_mesh(&project.anatomy, &mesh, scale).unwrap();
        assert_eq!(saved_pose.points.len(), raw_points.len());
        for (point, original) in saved_pose.points.iter().zip(raw_points) {
            assert!(point.attachment == original);
        }
        let raw_pairs: Vec<[usize; 2]> =
            serde_json::from_value(raw["anatomy"]["surface_point_pairs"].clone()).unwrap();
        assert_eq!(
            saved_pose.pairs,
            raw_pairs
                .iter()
                .map(|pair| pair.map(|index| saved_pose.points[index].id))
                .collect::<Vec<_>>(),
        );

        let shoulder = arm_joints(&rig)[0].expect("control model has a left shoulder");
        offsets[shoulder].x += 25.0;
        let points = rig.evaluate(None, 0.0, &offsets);
        mesh.update(&surface, &points, &mask, false);
        let posed = BoneLandmarkInput::from_mesh(&project.anatomy, &mesh, scale).unwrap();
        let mut moved = 0;
        for (a, b) in saved_pose.points.iter().zip(&posed.points) {
            assert_eq!(a.id, b.id);
            assert!(a.attachment == b.attachment);
            moved += usize::from(
                Vec3::from_array(a.position).distance(Vec3::from_array(b.position)) > 1e-5,
            );
        }
        assert!(moved > 0);
        println!(
            "Saved KAF landmarks: {} points, {} pairs, {moved} points follow the pose change",
            saved_pose.points.len(),
            saved_pose.pairs.len()
        );
        if let Some(output) = std::env::var_os("KAF_LANDMARK_CONTROL_OUTPUT") {
            let file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)
                .unwrap();
            serde_json::to_writer_pretty(file, &saved_pose).unwrap();
        }
    }
}
