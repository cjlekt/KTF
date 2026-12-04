use std::{fs, path::PathBuf, time::Instant};

use glam::Vec3;
use serde_json::json;

use super::{
    anatomy_project::Project, arm_joints, edges_cross_face, BodyContact, BodyMesh, ChestGravity,
    ImportedRig, Model, PosePaint, Surface,
};
use crate::surface_snap::Index;

pub(super) struct Measurement {
    torso_faces: Vec<Box<[usize]>>,
    pub(super) arm_faces: Vec<[usize; 3]>,
    axis: Vec3,
}

impl Measurement {
    pub(super) fn new(model: &Model, axis: Vec3, forearm: usize) -> Self {
        let (moving, _) = model.rig.body_contact_groups(&model.surface.rest);
        let weights = model.rig.joint_weights(forearm);
        let map = model.rig.retarget();
        let hips = map.joints[crate::motion::JointRole::Hips as usize].unwrap();
        let bind = model.rig.anatomy_bind().collect::<Vec<_>>();
        let point = |id| bind.iter().find(|row| row.0 == id).unwrap().1[0];
        let hip = point(hips);
        let left = point(model.arms[0].unwrap());
        let right = point(model.arms[2].unwrap());
        let top = (left + right) * 0.5;
        let up = (top - hip).normalize();
        let side = up.cross(axis).normalize();
        let h = top.distance(hip);
        let width = left.distance(right);
        let rest = &model.surface.rest;
        let torso_faces = model
            .surface
            .body_faces
            .iter()
            .filter(|face| {
                let center =
                    face.iter().map(|&id| rest[id]).sum::<Vec3>() / face.len() as f32 - hip;
                face.iter().all(|&id| !moving[id])
                    && center.dot(side).abs() <= 0.57 * width
                    && (-0.45 * h..=1.18 * h).contains(&center.dot(up))
            })
            .cloned()
            .collect();
        let arm_faces = model
            .surface
            .body_faces
            .iter()
            .filter_map(|face| {
                let [a, b, c] = *face.as_ref() else {
                    return None;
                };
                ([a, b, c].iter().all(|&i| weights[i] >= 0.5)).then_some([a, b, c])
            })
            .collect();
        Self {
            torso_faces,
            arm_faces,
            axis,
        }
    }

    pub(super) fn depth(&self, points: &[Vec3], units: f32, refine: bool) -> (f32, Option<f32>) {
        let torso = Index::new(&Surface {
            rest: points.to_vec(),
            body_faces: self.torso_faces.clone(),
            quads: Vec::new(),
        });
        // A sample must be between the opposite, correctly wound surfaces of the
        // measured torso. Distance is then to the actual posed 3D triangles.
        let penetrate = |p: Vec3| {
            const SPAN: f32 = 3.0;
            const EPSILON: f32 = 0.00015;
            let front = torso.ray(p + SPAN * self.axis, -self.axis, SPAN - EPSILON, None)?;
            let front_gap = SPAN - front.distance;
            if front.normal.dot(self.axis) <= 0.05 {
                return None;
            }
            let back = torso.ray(p - SPAN * self.axis, self.axis, SPAN - EPSILON, None)?;
            if back.normal.dot(self.axis) >= -0.05 {
                return None;
            }
            torso
                .nearest(p, front_gap.min(SPAN - back.distance) + EPSILON, None)
                .map(|hit| hit.distance)
        };
        let scan = |div: usize| {
            let mut deepest: f32 = 0.0;
            for ids in &self.arm_faces {
                let [a, b, c] = ids.map(|id| points[id]);
                for i in 0..=div {
                    for j in 0..=div - i {
                        let s = i as f32 / div as f32;
                        let t = j as f32 / div as f32;
                        if let Some(depth) = penetrate(a + s * (b - a) + t * (c - a)) {
                            deepest = deepest.max(depth);
                        }
                    }
                }
            }
            deepest * units
        };
        (scan(2), refine.then(|| scan(4)))
    }

    fn transverse_crossings(&self, model: &Model, points: &[Vec3]) -> usize {
        let mut count = 0;
        model.leg_contact.crossings(&model.surface, points, |a, b| {
            if self.arm_faces.binary_search(&a).is_ok()
                && (edges_cross_face(a.map(|id| points[id]), b.map(|id| points[id]))
                    || edges_cross_face(b.map(|id| points[id]), a.map(|id| points[id])))
            {
                count += 1;
            }
            false
        });
        count
    }
}

#[test]
#[ignore = "requires a copy of the marked project and a dedicated output directory"]
fn landmark_forearm_stop_on_saved_scene() {
    assert!(!crate::ipc_contact::enabled());
    let path = PathBuf::from(std::env::var_os("KAF_FOREARM_COPY").unwrap());
    let output = PathBuf::from(std::env::var_os("KAF_FOREARM_OUTPUT").unwrap());
    let project = Project::open(&path).unwrap();
    assert_eq!(project.anatomy.surface_points.len(), 271);
    assert_eq!(project.anatomy.surface_point_pairs.len(), 135);
    assert_eq!(project.resource.subdivision, 0);
    let comparing_search = std::env::var_os("KAF_CONTACT_OPT_COMPARE").is_some();
    let make_model = |limit: bool, search: bool| {
        let (mut rig, surface) = ImportedRig::load(&project.resource.path).unwrap();
        project.validate_rig(&rig, surface.rest.len()).unwrap();
        rig.bone_profiles = project.geometric_profiles.clone();
        rig.rebuild_functional_girdle(&surface).unwrap();
        let mask = vec![0.0; surface.rest.len()];
        let mut model = Model {
            paint: PosePaint::default(),
            forearm_stop: None,
            marker_contact: None,
            adaptive: true,
            bindings: rig.tissue_bindings(rig.breast_joints()),
            breasts: rig.breast_joints(),
            gravity: ChestGravity::new(&rig, &surface),
            leg_contact: BodyContact::new(&rig, &surface),
            arms: arm_joints(&rig),
            contact: None,
            skin: None,
            joint: None,
            offsets: vec![Vec3::ZERO; rig.node_count()],
            mesh: BodyMesh::new(&surface, &mask),
            mask,
            rig,
            surface,
        };
        project
            .anatomy
            .validate_surface_points(model.mesh.indices.len() / 3)
            .unwrap();
        model.paint.bind(&model.rig, &model.surface);
        let saved_layers = Project::open(&path).unwrap().geometry_layers;
        for (layer, snapshot) in model.paint.layers.iter_mut().zip(saved_layers) {
            layer.validate_edit(&snapshot).unwrap();
            layer.apply_project_edit(snapshot);
        }
        let mut config = project.anatomy.current().clone();
        assert!(config.components.contact);
        config.components.forearm_stop = limit;
        config.components.contact_search_hint = search;
        model.apply_anatomy_configuration(&config, &project.anatomy.surface_points);
        model
    };
    let build = Instant::now();
    let mut baseline = make_model(comparing_search, false);
    let mut limited = make_model(true, comparing_search);
    let search_faces = limited
        .leg_contact
        .search
        .as_ref()
        .map(|search| search.marked_faces);
    if comparing_search {
        assert!(
            search_faces.is_some(),
            "the annotated region must reach the contact search"
        );
    }
    let setup_ms = build.elapsed().as_secs_f64() * 1000.0;
    let stop = limited.forearm_stop.as_ref().expect("marked torso patch");
    let [side, up, front] = stop.axes_for_audit();
    let (mark_count, patch_count, probe_count) = stop.coverage_for_audit();
    let (upper, lower) = (limited.arms[0].unwrap(), limited.arms[1].unwrap());
    assert_eq!((upper, lower), (44, 41));
    let mut metric = Measurement::new(&baseline, front, lower);
    metric.arm_faces.sort_unstable();
    assert!(!metric.arm_faces.is_empty() && !metric.torso_faces.is_empty());
    let tail = baseline
        .rig
        .anatomy_bind()
        .find(|(id, ..)| *id == lower)
        .unwrap()
        .2[1];
    let shoulder = Vec3::new(25.376892, -37.40985, -82.35675);
    let elbow = Vec3::new(103.254814, 0.0, -54.445595);
    let mut commands = vec![("neutral", Vec3::ZERO, Vec3::ZERO)];
    for f in [0.25, 0.5, 0.75] {
        commands.push(("approach", f * shoulder, f * elbow));
    }
    for step in 0..=7 {
        commands.push(("approach", shoulder, elbow - Vec3::Z * (5.0 * step as f32)));
    }
    let close = elbow - Vec3::Z * 25.0;
    for degrees in [0.0, 5.0, 10.0, 15.0] {
        commands.push(("slide", shoulder, close + Vec3::X * degrees));
    }
    for degrees in [5.0, 10.0, 15.0, 20.0, 25.0] {
        commands.push((
            "release",
            shoulder,
            close + Vec3::X * 15.0 + Vec3::Z * degrees,
        ));
    }
    for f in [0.75, 0.5, 0.25, 0.0] {
        commands.push(("withdraw", f * shoulder, f * (elbow + Vec3::X * 15.0)));
    }
    let mut report = vec![];
    let mut snapshots = Vec::new();
    let units = baseline.rig.world_units_per_ktf_unit * 1000.0;
    for (index, (phase, a, b)) in commands.into_iter().enumerate() {
        let mut frames = vec![];
        let mut reference = None;
        let modes = if comparing_search {
            ["guard", "local"]
        } else {
            ["standard", "guard"]
        };
        for (mode, model) in [(modes[0], &mut baseline), (modes[1], &mut limited)] {
            model.offsets[upper] = a;
            model.offsets[lower] = b;
            let capture = mode != "standard" && matches!(index, 4 | 8 | 11 | 13 | 16 | 20);
            crate::contact_profile::begin(capture);
            let start = Instant::now();
            let points = model.resolve_pose();
            model.update_pose_mesh(&points, true);
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let trace = crate::contact_profile::finish();
            if comparing_search {
                if mode == "guard" {
                    reference = Some(points.clone());
                } else {
                    let expected = reference.take().unwrap();
                    assert!(
                        expected.iter().zip(&points).all(|(a, b)| {
                            a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)
                        }),
                        "the accelerated search changed the final mesh at frame {index}"
                    );
                }
            }
            let (depth, refined) = metric.depth(&points, units, matches!(index, 4..=20));
            let crossings = metric.transverse_crossings(model, &points);
            let p = model.rig.anatomy_point(upper, [0.0; 3]);
            let q = model.rig.anatomy_point(lower, [0.0; 3]);
            let wrist = model.rig.anatomy_point(lower, tail);
            let stats = model
                .forearm_stop
                .as_ref()
                .map(|stop| stop.last)
                .unwrap_or_default();
            let row = json!({"mode":mode, "ms":ms, "independent_depth_mm":depth,
                "refined_depth_mm":refined, "transverse_crossings":crossings, "guard_ms":stats.ms,
                "guard_skinning_ms":stats.skinning_ms, "profile":trace.ms,
                "fallback_iterations":model.leg_contact.fallback_iterations.get(),
                "proxy_before_mm":stats.before*units, "proxy_after_mm":stats.after*units,
                "corrected":stats.corrected, "bone_lengths_mm":[p.distance(q)*units,q.distance(wrist)*units],
                "wrist_local_mm":[wrist.dot(side)*units,wrist.dot(up)*units,wrist.dot(front)*units]});
            frames.push(row);
            if matches!(index, 7..=14) {
                snapshots.push(json!({"index":index, "mode":mode, "vertices": points.iter().map(|p| p.to_array()).collect::<Vec<_>>() }));
            }
            if capture {
                for (stage, vertices) in trace.snapshots.into_iter().chain([("final", points)]) {
                    snapshots.push(json!({"index":index, "mode":mode, "stage":stage,
                        "vertices":vertices.iter().map(|p| p.to_array()).collect::<Vec<_>>() }));
                }
            }
        }
        eprintln!(
            "{index:2} {phase:8} {:.3}°  depth {:.2}/{:.2} mm  correction={}  {:.1}/{:.1} ms",
            b.z,
            frames[0]["independent_depth_mm"].as_f64().unwrap(),
            frames[1]["independent_depth_mm"].as_f64().unwrap(),
            frames[1]["corrected"],
            frames[0]["ms"].as_f64().unwrap(),
            frames[1]["ms"].as_f64().unwrap()
        );
        report.push(
            json!({"index":index,"phase":phase,"upper_xyz_deg":a.to_array(),
            "forearm_xyz_deg":b.to_array(),"frames":frames}),
        );
    }
    let number = |value: &serde_json::Value| value.as_f64().unwrap();
    let n = |index: usize, mode: usize, key: &str| number(&report[index]["frames"][mode][key]);
    let wrist = |index: usize| {
        let value = &report[index]["frames"][1]["wrist_local_mm"];
        Vec3::new(
            number(&value[0]) as f32,
            number(&value[1]) as f32,
            number(&value[2]) as f32,
        )
    };
    if !comparing_search {
        assert!(n(8, 0, "refined_depth_mm") > 10.0);
    }
    assert!(n(8, 1, "refined_depth_mm") < 2.0);
    assert!((wrist(15) - wrist(12)).truncate().length() > 5.0);
    assert!(wrist(20).z > wrist(15).z + 20.0);
    assert!(wrist(0).distance(wrist(report.len() - 1)) < 0.01);
    for row in &report {
        for joint in 0..2 {
            let neutral = number(&report[0]["frames"][1]["bone_lengths_mm"][joint]);
            let posed = number(&row["frames"][1]["bone_lengths_mm"][joint]);
            assert!((neutral - posed).abs() < 0.01);
        }
    }
    let record = json!({"project":path,"mark_count":mark_count,"patch_triangles":patch_count,
        "search_region_faces":search_faces,"identical_final_meshes_checked":comparing_search,
        "forearm_probes":probe_count,"setup_models_ms":setup_ms,"torso_faces":metric.torso_faces.len(),
        "forearm_faces":metric.arm_faces.len(),"unit_scale_mm":units,
        "axes":[side.to_array(),up.to_array(),front.to_array()],"frames":report});
    serde_json::to_writer_pretty(
        fs::File::create(output.join("measurements.json")).unwrap(),
        &record,
    )
    .unwrap();
    serde_json::to_writer(
        fs::File::create(output.join("mesh-frames.json")).unwrap(),
        &json!({"frames":snapshots, "faces":baseline.surface.body_faces,
            "torso":metric.torso_faces, "forearm":metric.arm_faces}),
    )
    .unwrap();
}
