use std::{env, fs, path::PathBuf, time::Instant};

use glam::{Quat, Vec3};
use serde_json::json;

use super::{find_constraint, project, project_with_support, Constraint, MarkerContact, Probe};
use crate::model_view::{anatomy_project::SurfacePoint, shoulder_fold_validation, Model};

#[test]
fn normal_projection_preserves_a_tangent_and_excludes_distal_joints() {
    let pivots = [Vec3::ZERO, Vec3::X, 2. * Vec3::X];
    let (before, residual, turns) = project(
        &[Constraint {
            point: Vec3::X - 0.01 * Vec3::Y,
            surface: Vec3::X,
            normal: Vec3::Y,
            segment: 0,
        }],
        pivots,
    );
    assert!(before > 0.009 && residual < 0.0004);
    assert_eq!(&turns[1..], &[Quat::IDENTITY; 2]);
    assert!(((turns[0] * Vec3::X).x - 1.).abs() < 0.0001);
}

fn request(model: &mut Model, shoulder: Vec3, elbow: Vec3) {
    model.offsets.fill(Vec3::ZERO);
    let [Some(a), Some(b), ..] = model.arms else {
        panic!("no left arm")
    };
    model.offsets[a] = shoulder;
    model.offsets[b] = elbow;
}

fn wrist(model: &Model) -> Vec3 {
    let lower = model.arms[1].unwrap();
    model
        .rig
        .anatomy_point(model.rig.hand_joint(lower).unwrap(), [0.; 3])
}

fn lengths(model: &Model) -> [f32; 2] {
    let s = model.rig.anatomy_point(model.arms[0].unwrap(), [0.; 3]);
    let e = model.rig.anatomy_point(model.arms[1].unwrap(), [0.; 3]);
    [s.distance(e), e.distance(wrist(model))]
}

#[test]
#[ignore = "physical A/B using a separate copy of the marked project"]
fn edits_change_real_bone_contact_on_the_marked_project() {
    let input = PathBuf::from(env::var_os("KAF_LIVE_CONTROL").unwrap());
    let tagged = PathBuf::from(env::var_os("KAF_LIVE_TAGGED_MESH").unwrap());
    let output = PathBuf::from(env::var_os("KAF_MARKER_OUTPUT").unwrap());
    let (mut original, mut model) = shoulder_fold_validation::model(&input, &tagged);
    assert_eq!(original.anatomy.surface_points.len(), 271);
    let components = &mut original.anatomy.current_mut().components;
    components.marker_contact = true;
    let active = original.anatomy.current().clone();
    model.apply_anatomy_configuration(&active, &original.anatomy.surface_points);
    let contact = model.marker_contact.as_ref().unwrap();
    let coverage = contact.coverage();
    let parts = contact.parts;
    assert_eq!(coverage.0 + coverage.1, 271);
    assert!(coverage.0 > 0 && coverage.1 > 0);
    eprintln!("271 original: {coverage:?}, moving segments {parts:?}");

    let shoulder = Vec3::new(25.376892, -37.40985, -82.35675);
    let elbow = Vec3::new(103.254814, 0.0, -54.445595);
    let units = model.rig.world_units_per_ktf_unit * 1000.;
    let shapes: Vec<_> = (0..=14)
        .map(|i| (shoulder, elbow + Vec3::Z * (18.0 - 3.0 * i as f32)))
        .collect();
    let mut choice = None;
    // Search only the narrow fixed contact trajectory from the forearm fixture.
    for &(a, b) in &shapes {
        request(&mut model, a, b);
        crate::contact_profile::begin(true);
        model.resolve_pose();
        let trace = crate::contact_profile::finish();
        let posed = &trace.snapshots["stock_bones"];
        let contact = model.marker_contact.as_mut().unwrap();
        contact
            .index
            .refit_contact_triangles(&contact.triangles, posed);
        let chain = &mut contact.chains[0];
        let base = chain.contacts.clone();
        let original_manual = contact.last.manual_contacts;
        let weights = model.rig.contact_chain_weights(&[chain.joints]);
        let rest = &model.surface.rest;
        let pivots = chain.joints.map(|id| {
            id.map(|id| model.rig.rigid_joint_frame(id).0)
                .unwrap_or_default()
        });
        let mut depth = 0.0_f32;
        let mut candidate = None;
        for (face, &ids) in contact.triangles.iter().enumerate() {
            for segment in [1, 2] {
                if ids.iter().any(|&id| weights[id][0][segment] < 0.84) {
                    continue;
                }
                let mut probe = Probe {
                    ids,
                    blend: [1. / 3.; 3],
                    segment,
                    rest: Vec3::ZERO,
                };
                probe.rest = probe.position(rest);
                let Some(hit) = find_constraint(
                    &contact.index,
                    &contact.triangles,
                    rest,
                    posed,
                    probe,
                    &chain.opposing,
                    &chain.opposing,
                ) else {
                    continue;
                };
                let d = (hit.surface - hit.point).dot(hit.normal);
                if d > depth {
                    depth = d;
                    candidate = Some((face, hit));
                }
            }
        }
        let Some((face, hit)) = candidate else {
            continue;
        };
        let mut extra = base.clone();
        extra.insert(original_manual, hit);
        let (_, _, with_extra) = project_with_support(&extra, original_manual + 1, pivots);
        let without = if base.is_empty() {
            [Quat::IDENTITY; 3]
        } else {
            project_with_support(&base, original_manual, pivots).2
        };
        let delta = with_extra
            .iter()
            .zip(without)
            .map(|(a, b)| a.angle_between(b))
            .fold(0., f32::max);
        if delta > 0.003 {
            choice = Some((
                a,
                b,
                SurfacePoint {
                    triangle: 3 * face,
                    barycentric: [0., 0., 1.],
                },
            ));
            break;
        }
    }
    let (a, b, added) = choice.expect("no arm probe differed from existing contacts");
    let far = SurfacePoint {
        triangle: 0,
        barycentric: [0., 0., 1.],
    };
    assert!(added.triangle != far.triangle);
    let pass = |model: &mut Model, project: &super::super::anatomy_project::Project, a, b| {
        model.apply_anatomy_configuration(&active, &project.anatomy.surface_points);
        request(model, a, b);
        let timer = Instant::now();
        let points = model.resolve_pose();
        let ms = timer.elapsed().as_secs_f64() * 1000.;
        let c = model.marker_contact.as_ref().unwrap();
        let values = json!({
            "marker_ms":c.last.ms,"full_ms":ms,"proxy_before_mm":c.last.before*units,
            "proxy_after_mm":c.last.after*units,"point_contacts":c.last.manual_contacts,
            "patch_contacts":c.last.support_contacts,"wrist_mm":(wrist(model)*units).to_array()
        });
        (points, wrist(model), lengths(model), values)
    };
    let (_, mut no_points) = shoulder_fold_validation::model(&input, &tagged);
    let (_, mut no_points_enabled) = shoulder_fold_validation::model(&input, &tagged);
    no_points_enabled.apply_anatomy_configuration(&active, &[]);
    request(&mut no_points, a, b);
    request(&mut no_points_enabled, a, b);
    assert_eq!(no_points.resolve_pose(), no_points_enabled.resolve_pose());
    assert!(no_points_enabled.marker_contact.is_none());

    let (_, mut clean) = shoulder_fold_validation::model(&input, &tagged);
    let (_, mut experiment) = shoulder_fold_validation::model(&input, &tagged);
    let neutral_old = pass(&mut clean, &original, Vec3::ZERO, Vec3::ZERO);
    let neutral_free = pass(&mut experiment, &original, Vec3::ZERO, Vec3::ZERO);
    assert_eq!(neutral_old.0, neutral_free.0);
    let baseline = pass(&mut clean, &original, a, b);
    let added_index = original.anatomy.add_surface_point(added, None).unwrap();
    let with_point = pass(&mut experiment, &original, a, b);
    let difference = baseline.1.distance(with_point.1) * units;
    eprintln!(
        "Added point {added_index} in triangle {}: wrist delta {difference:.3} mm; A {} B {}",
        added.triangle, baseline.3, with_point.3
    );
    assert!(
        difference > 0.2,
        "manual probe did not move wrist observably"
    );
    assert!(with_point.3["point_contacts"].as_u64().unwrap() >= 1);
    let axes =
        super::super::forearm_stop::ForearmStop::new(&clean, &original.anatomy.surface_points)
            .unwrap()
            .axes_for_audit();
    let metric =
        super::super::forearm_stop_audit::Measurement::new(&clean, axes[2], clean.arms[1].unwrap());
    let measured_depth = [
        metric.depth(&baseline.0, units, true),
        metric.depth(&with_point.0, units, true),
    ];
    eprintln!("Independent forearm depth A/B: {measured_depth:?}");

    let free_with = pass(&mut experiment, &original, 0.15 * a, 0.15 * b);

    // Reuse the same model through moving and removal, exactly as the editor
    // reuses it on a pending pose update. Neutral clears the gesture history.
    original.anatomy.surface_points[added_index].attachment = far;
    pass(&mut experiment, &original, Vec3::ZERO, Vec3::ZERO);
    let moved = pass(&mut experiment, &original, a, b);
    original.anatomy.remove_surface_point(added_index);
    pass(&mut experiment, &original, Vec3::ZERO, Vec3::ZERO);
    let removed = pass(&mut experiment, &original, a, b);
    let (_, mut free_model) = shoulder_fold_validation::model(&input, &tagged);
    let free_without = pass(&mut free_model, &original, 0.15 * a, 0.15 * b);
    assert_eq!(baseline.0, removed.0, "removal changed the baseline result");
    assert_eq!(
        free_with.0, free_without.0,
        "manual probe influenced free motion"
    );
    assert!(moved.1.distance(baseline.1) * units < 0.1);
    assert!(with_point
        .2
        .iter()
        .zip(baseline.2)
        .all(|(&x, y)| (x - y).abs() * units < 0.01));
    fs::write(output.join("marker-ab.json"), serde_json::to_vec_pretty(&json!({
        "coverage":coverage,"segments":parts,"measured_depth_mm":measured_depth,"point":{"triangle":added.triangle,"barycentric":added.barycentric},
        "shoulder_xyz":a.to_array(),"forearm_xyz":b.to_array(),"wrist_difference_mm":difference,
        "baseline":baseline.3,"with":with_point.3,"after_move":moved.3,"after_delete":removed.3,
        "free_before":free_without.3,"free_after":free_with.3
    })).unwrap()).unwrap();
}

#[test]
#[ignore = "short release and slide on the marked project with the proven hand probe"]
fn marked_hand_slides_releases_and_preserves_chain_lengths() {
    let input = PathBuf::from(env::var_os("KAF_LIVE_CONTROL").unwrap());
    let tagged = PathBuf::from(env::var_os("KAF_LIVE_TAGGED_MESH").unwrap());
    let output = PathBuf::from(env::var_os("KAF_MARKER_OUTPUT").unwrap());
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("marker-ab.json")).unwrap()).unwrap();
    let (mut original, mut model) = shoulder_fold_validation::model(&input, &tagged);
    original.anatomy.current_mut().components.marker_contact = true;
    original
        .anatomy
        .add_surface_point(
            serde_json::from_value(record["point"].clone()).unwrap(),
            None,
        )
        .unwrap();
    let config = original.anatomy.current().clone();
    model.apply_anatomy_configuration(&config, &original.anatomy.surface_points);
    assert_eq!(model.marker_contact.as_ref().unwrap().parts[2], 1);

    let axes =
        super::super::forearm_stop::ForearmStop::new(&model, &original.anatomy.surface_points)
            .unwrap()
            .axes_for_audit();
    let [side, up, front] = axes;
    let units = model.rig.world_units_per_ktf_unit * 1000.;
    let shoulder =
        Vec3::from_array(serde_json::from_value(record["shoulder_xyz"].clone()).unwrap());
    let forearm = Vec3::from_array(serde_json::from_value(record["forearm_xyz"].clone()).unwrap());
    let rows = [
        ("neutral", Vec3::ZERO, Vec3::ZERO),
        ("approach", shoulder * 0.6, forearm * 0.6),
        ("contact", shoulder, forearm),
        ("slide", shoulder, forearm + 3. * Vec3::X),
        ("slide", shoulder, forearm + 6. * Vec3::X),
        ("release", shoulder * 0.80, (forearm + 6. * Vec3::X) * 0.80),
        ("withdraw", shoulder * 0.40, forearm * 0.40),
        ("neutral", Vec3::ZERO, Vec3::ZERO),
    ];
    let mut trace = Vec::new();
    let mut wrist_positions = Vec::new();
    let mut rest_lengths = [0.; 2];
    let metric =
        super::super::forearm_stop_audit::Measurement::new(&model, front, model.arms[1].unwrap());
    for (i, (phase, a, b)) in rows.into_iter().enumerate() {
        request(&mut model, a, b);
        let mesh = model.resolve_pose();
        model.update_pose_mesh(&mesh, true);
        let c = model.marker_contact.as_ref().unwrap();
        let now = lengths(&model);
        if i == 0 {
            rest_lengths = now;
        }
        assert!(now
            .iter()
            .zip(rest_lengths)
            .all(|(&x, y)| (x - y).abs() * units < 0.01));
        let p = wrist(&model);
        wrist_positions.push(Vec3::new(p.dot(side), p.dot(up), p.dot(front)) * units);
        trace.push(json!({
            "phase":phase,"wrist_mm":wrist_positions[i].to_array(),
            "before_mm":c.last.before*units,"after_mm":c.last.after*units,
            "point_contacts":c.last.manual_contacts,"depth_mm":metric.depth(&mesh, units, false).0,
            "marker_ms":c.last.ms
        }));
    }
    let sliding = (wrist_positions[4] - wrist_positions[2])
        .truncate()
        .length();
    let max_slide_step = wrist_positions[2..5]
        .windows(2)
        .map(|p| p[0].distance(p[1]))
        .fold(0.0, f32::max);
    let release_distance = (wrist_positions[6] - wrist_positions[4]).length();
    assert!(trace[2]["point_contacts"].as_u64().unwrap() > 0);
    assert!(sliding > 5.0 && max_slide_step < 65.0);
    assert!(release_distance > 20.0);
    assert_eq!(trace[7]["point_contacts"], 0);
    assert!(wrist_positions[0].distance(wrist_positions[7]) < 0.01);
    fs::write(
        output.join("marker-slide.json"),
        serde_json::to_vec_pretty(&json!({
            "slide_mm":sliding,"max_slide_step_mm":max_slide_step,
            "release_mm":release_distance,"frames":trace
        }))
        .unwrap(),
    )
    .unwrap();
}
