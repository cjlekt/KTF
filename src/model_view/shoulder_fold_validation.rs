use std::{
    collections::{BTreeMap, HashMap},
    env, fs,
    path::{Path, PathBuf},
};

use glam::Vec3;
use serde_json::json;

use super::{
    anatomy_project::Project, arm_joints, forearm_stop::ForearmStop, BodyContact, BodyMesh,
    ChestGravity, ImportedRig, Model, PosePaint,
};

pub(super) fn model(path: &Path, tagged: &Path) -> (Project, Model) {
    let project = Project::open(path).unwrap();
    assert_eq!(project.resource.subdivision, 0);
    let import_start = std::time::Instant::now();
    let (mut rig, surface) = ImportedRig::load(&project.resource.path).unwrap();
    eprintln!(
        "load model: {:.2} ms",
        import_start.elapsed().as_secs_f64() * 1000.0
    );
    {
        let (tags, other) = ImportedRig::load(tagged).unwrap();
        let key = |v: Vec3| v.to_array().map(f32::to_bits);
        let ids: HashMap<_, _> = surface
            .rest
            .iter()
            .enumerate()
            .map(|(i, &v)| (key(v), i))
            .collect();
        for face in tags.appearance.author_faces {
            let mapped: Vec<_> = face.iter().map(|&id| ids[&key(other.rest[id])]).collect();
            rig.appearance.author_faces.push(mapped.into_boxed_slice());
        }
        assert!(!rig.appearance.author_faces.is_empty());
        rig.name = "жт скелет KTF.glb".into();
    }
    project.validate_rig(&rig, surface.rest.len()).unwrap();
    rig.bone_profiles = project.geometric_profiles.clone();
    rig.rebuild_functional_girdle(&surface).unwrap();
    let mask = vec![0.0; surface.rest.len()];
    let mut mesh = BodyMesh::new(&surface, &mask);
    mesh.set_imported_uv(&rig.appearance.face_uv);
    project
        .anatomy
        .validate_surface_points(mesh.indices.len() / 3)
        .unwrap();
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
        joint: project.anatomy.selected.last().copied(),
        offsets: vec![Vec3::ZERO; rig.node_count()],
        mask,
        rig,
        surface,
        mesh,
    };
    model.paint.bind(&model.rig, &model.surface);
    for (layer, snapshot) in model
        .paint
        .layers
        .iter_mut()
        .zip(Project::open(path).unwrap().geometry_layers)
    {
        layer.validate_edit(&snapshot).unwrap();
        layer.apply_project_edit(snapshot);
    }
    let mut configuration = project.anatomy.current().clone();
    if env::var_os("KAF_AUDIT_USE_MARKER_CONTACT").is_some() {
        configuration.components.marker_contact = true;
    }
    assert!(configuration.components.contact);
    assert!(
        !configuration.components.forearm_stop && !configuration.components.contact_search_hint
    );
    model.apply_anatomy_configuration(&configuration, &project.anatomy.surface_points);
    (project, model)
}

fn raw(points: &[Vec3]) -> Vec<[f32; 3]> {
    points.iter().map(|p| p.to_array()).collect()
}

#[test]
#[ignore = "read-only gradual trajectory on a copy of the captured scene"]
fn compare_saved_shoulder_trajectory() {
    use std::{
        io::{BufWriter, Write},
        time::Instant,
    };

    assert!(!crate::ipc_contact::enabled());
    let path = PathBuf::from(env::var_os("KAF_LIVE_CONTROL").unwrap());
    let output = PathBuf::from(env::var_os("KAF_LIVE_OUTPUT").unwrap());
    let tagged = PathBuf::from(env::var_os("KAF_LIVE_TAGGED_MESH").unwrap());
    let (_, mut raw_rig) = model(&path, &tagged);
    let (project, mut resolved) = model(&path, &tagged);
    let saved = project.anatomy.current();
    assert_eq!(project.anatomy.surface_points.len(), 271);
    assert_eq!(project.anatomy.surface_point_pairs.len(), 135);
    assert_eq!(saved.manual.len(), 1);
    let arm = resolved.arms[0].unwrap();
    assert_eq!(arm, 44);
    assert_eq!(saved.manual[&arm].translation_mm, [0.0; 3]);
    let target = Vec3::from_array(saved.manual[&arm].rotation_deg);
    assert!(target.z < -400.0);
    let steps = (target.abs().max_element() / 5.0).ceil() as usize;
    let limit = env::var("KAF_LIVE_STOP_STEP")
        .ok()
        .map_or(steps, |v| v.parse().unwrap());
    assert!(limit <= steps);
    let axes = ForearmStop::new(&resolved, &project.anatomy.surface_points)
        .unwrap()
        .axes_for_audit();
    let upper = resolved.arms[0].unwrap();
    let lower = resolved.arms[1].unwrap();
    let forearm_metric = super::forearm_stop_audit::Measurement::new(&resolved, axes[2], lower);
    let mut upper_metric = super::forearm_stop_audit::Measurement::new(&resolved, axes[2], upper);
    let binds: BTreeMap<_, _> = resolved
        .rig
        .anatomy_bind()
        .map(|(i, b, _)| (i, b[0]))
        .collect();
    let direction = binds[&lower] - binds[&upper];
    upper_metric.arm_faces.retain(|ids| {
        ids.iter().all(|&id| {
            (resolved.surface.rest[id] - binds[&upper]).dot(direction)
                >= 0.3 * direction.length_squared()
        })
    });
    assert!(!upper_metric.arm_faces.is_empty());
    let vertices = resolved.surface.rest.len();
    let binds: BTreeMap<_, _> = resolved
        .rig
        .anatomy_bind()
        .map(|(id, points, _)| (id, points.map(|p| p.to_array())))
        .collect();
    let stage_names = [
        "raw_skin",
        "stock_bones",
        "before_pressure",
        "pressure",
        "sweep",
        "final",
    ];
    let geometry = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("mesh.f32"))
        .unwrap();
    let mut geometry = BufWriter::with_capacity(2 * 1024 * 1024, geometry);
    let mut commands = Vec::with_capacity(limit + 1);
    let total = Instant::now();
    for step in 0..=limit {
        let fraction = step as f32 / steps as f32;
        let angles = target * fraction;
        raw_rig.offsets[arm] = angles;
        resolved.offsets[arm] = angles;
        let raw_skin = raw_rig.rig.evaluate(None, 0.0, &raw_rig.offsets);
        crate::contact_profile::begin(true);
        let frame_start = Instant::now();
        let points = resolved.resolve_pose();
        let elapsed_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
        let trace = crate::contact_profile::finish();
        let stock_bones = &trace.snapshots["stock_bones"];
        if resolved.marker_contact.is_none() {
            assert_eq!(stock_bones, &trace.snapshots["after_bones"]);
        }
        let pressure = &trace.snapshots["pressure"];
        for positions in [
            &raw_skin,
            stock_bones,
            &trace.snapshots["posed"],
            pressure,
            trace.snapshots.get("sweep").unwrap_or(pressure),
            &points,
        ] {
            assert_eq!(positions.len(), vertices);
            geometry
                .write_all(bytemuck::cast_slice(&raw(positions)))
                .unwrap();
        }
        let units = resolved.rig.world_units_per_ktf_unit * 1000.0;
        let refined = matches!(step, 11 | 12 | 15..=18 | 23..=25 | 33);
        let forearm_depth = forearm_metric.depth(&points, units, refined);
        let upper_depth = upper_metric.depth(&points, units, refined);
        let pose_points =
            [upper, lower, 43, 42].map(|id| resolved.rig.anatomy_point(id, [0.0; 3]).to_array());
        let marker = resolved.marker_contact.as_ref().map(|contact| {
            json!({
                "ms": contact.last.ms,
                "manual_contacts": contact.last.manual_contacts,
                "support_contacts": contact.last.support_contacts,
                "before_mm": contact.last.before * units,
                "after_mm": contact.last.after * units,
            })
        });
        let command = json!({
            "marker":marker,
            "forearm_depth_mm": forearm_depth, "upper_depth_mm": upper_depth,
            "pose_points": pose_points,
            "step":step,"angle_xyz_deg":angles.to_array(),"motion_fraction":fraction,
            "contact_ms":elapsed_ms,"profile":trace.ms,
            "fallback_iterations":resolved.leg_contact.fallback_iterations.get(),
            "history_persisted":step != 0,
        });
        commands.push(command);
        if step % 10 == 0 || step == limit {
            eprintln!(
                "step {step}/{limit}, original-axis Z={:.3}°, {:.1} ms",
                angles.z, elapsed_ms
            );
        }
        if step == limit {
            resolved.update_pose_mesh(&points, true);
        }
    }
    geometry.flush().unwrap();
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("trajectory.json"))
        .unwrap();
    let document = json!({
        "source_project":path,"requested_pose":saved.manual,"components":saved.components,
        "axes":axes.map(|a| a.to_array()),"mm_per_unit":resolved.rig.world_units_per_ktf_unit*1000.0,
        "rest":raw(&resolved.surface.rest),"faces":resolved.surface.body_faces,
        "author_faces":resolved.rig.appearance.author_faces,"binds":binds,
        "declared_steps":steps,"commands":commands,"vertex_count":vertices,"stages":stage_names,
        "position_joint_ids":[upper, lower, 43, 42],
        "elapsed_seconds":total.elapsed().as_secs_f64(),
    });
    serde_json::to_writer(file, &document).unwrap();
}
