use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

pub(super) type BoneId = usize;
pub(super) type NodeId = u64;
pub(super) type Joints = [[f32; 3]; 2];

#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct BoneEdit {
    pub rotation_deg: [f32; 3],
    pub translation_mm: [f32; 3],
    pub joints_local_mm: Option<Joints>,
}

impl BoneEdit {
    fn valid(self) -> bool {
        let valid = |values: &[f32]| {
            values
                .iter()
                .all(|value| (-100_000.0..=100_000.0).contains(value))
        };
        valid(&self.rotation_deg)
            && valid(&self.translation_mm)
            && self
                .joints_local_mm
                .is_none_or(|joints| joints.iter().all(|p| valid(p)))
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct BonePose {
    pub manual: BoneEdit,
    pub translation_parent_m: [f32; 3],
    pub orientation_parent_xyzw: [f32; 4],
    pub joints_local_mm: Joints,
}

#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) enum Unit {
    #[default]
    Percent,
    Degrees,
    Millimeters,
}

impl Unit {
    pub fn label(self) -> &'static str {
        match self {
            Self::Percent => "%",
            Self::Degrees => "°",
            Self::Millimeters => "мм",
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct PoseSlot {
    pub parameter: f32,
    pub bones: BTreeMap<BoneId, BonePose>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Poses {
    pub unit: Unit,
    pub range: [f32; 2],
    pub range_unit: Unit,
    pub slots: Vec<PoseSlot>,
}

impl Default for Poses {
    fn default() -> Self {
        Self {
            unit: Unit::Percent,
            range: [0., 90.],
            range_unit: Unit::Degrees,
            slots: [0., 50., 100.]
                .map(|parameter| PoseSlot {
                    parameter,
                    bones: BTreeMap::new(),
                })
                .into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) enum Motion {
    Rotation,
    Translation,
    Distortion,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) enum Activation {
    InRange,
    Above,
    Below,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) enum Interpolation {
    Linear,
    Smooth,
    Custom,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Bone,
    Pose,
    Condition,
    Response,
    Connection,
    Curve,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) enum Data {
    Bone {
        bone: BoneId,
    },
    Pose {
        poses: Poses,
    },
    Condition {
        source: BoneId,
        motion: Motion,
        axis: u8,
        positive: bool,
        start: f32,
        end: f32,
        activation: Activation,
    },
    Response {
        target: BoneId,
        motion: Motion,
        axis: u8,
        positive: bool,
        magnitude: f32,
    },
    Connection {
        bones: [BoneId; 2],
        points: [u8; 2],
    },
    Curve {
        interpolation: Interpolation,
        midpoint: f32,
    },
}

impl Data {
    pub fn kind(&self) -> Kind {
        match self {
            Self::Bone { .. } => Kind::Bone,
            Self::Pose { .. } => Kind::Pose,
            Self::Condition { .. } => Kind::Condition,
            Self::Response { .. } => Kind::Response,
            Self::Connection { .. } => Kind::Connection,
            Self::Curve { .. } => Kind::Curve,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Node {
    pub data: Data,
    pub scope: Vec<BoneId>,
    pub xy: [f32; 2],
    pub collapsed: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(super) struct Link {
    pub from: NodeId,
    pub to: NodeId,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct Graph {
    pub nodes: BTreeMap<NodeId, Node>,
    pub links: BTreeSet<Link>,
    next_id: NodeId,
}

impl Graph {
    pub fn add(&mut self, data: Data, scope: &[BoneId], xy: [f32; 2]) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        self.nodes.insert(
            id,
            Node {
                data,
                scope: scope.to_vec(),
                xy,
                collapsed: false,
            },
        );
        id
    }

    pub fn bone(&mut self, bone: BoneId, xy: [f32; 2]) -> NodeId {
        if let Some((&id, _)) = self
            .nodes
            .iter()
            .find(|(_, n)| matches!(n.data, Data::Bone { bone: id } if id == bone))
        {
            return id;
        }
        self.add(Data::Bone { bone }, &[bone], xy)
    }

    pub fn connect(&mut self, from: NodeId, to: NodeId) -> Result<(), &'static str> {
        let link = Link { from, to };
        if !self.valid_link(link) {
            return Err("Кость, Положения, Условие и Кривая подключаются к Соединению. Соединение подключается к Реакции.");
        }
        self.links.insert(link);
        Ok(())
    }

    fn valid_link(&self, link: Link) -> bool {
        let kind = |id| self.nodes.get(&id).map(|node| node.data.kind());
        match (kind(link.from), kind(link.to)) {
            (Some(Kind::Connection), Some(Kind::Response)) => true,
            (Some(Kind::Bone), Some(Kind::Connection)) => {
                matches!(
                    (&self.nodes[&link.from].data, &self.nodes[&link.to].data),
                    (Data::Bone { bone }, Data::Connection { bones, .. }) if bones.contains(bone)
                )
            }
            (Some(Kind::Pose | Kind::Condition | Kind::Curve), Some(Kind::Connection)) => true,
            _ => false,
        }
    }

    pub fn remove(&mut self, id: NodeId) {
        self.nodes.remove(&id);
        self.links.retain(|link| link.from != id && link.to != id);
    }

    pub fn visible(&self, selected: &[BoneId]) -> BTreeSet<NodeId> {
        let mut visible: BTreeSet<_> = self
            .nodes
            .iter()
            .filter_map(|(&id, node)| {
                let relevant = match &node.data {
                    Data::Connection { bones, .. } => {
                        bones.iter().any(|bone| selected.contains(bone))
                    }
                    Data::Condition { source, .. } if selected.contains(source) => true,
                    Data::Response { target, .. } if selected.contains(target) => true,
                    _ => node.scope.iter().any(|bone| selected.contains(bone)),
                };
                relevant.then_some(id)
            })
            .collect();
        // Include neighbors of matching nodes, without following an entire skeleton's graph.
        let connections: BTreeSet<_> = visible
            .iter()
            .copied()
            .chain(self.links.iter().filter_map(|link| {
                if visible.contains(&link.from)
                    && self.nodes[&link.to].data.kind() == Kind::Connection
                {
                    Some(link.to)
                } else if visible.contains(&link.to)
                    && self.nodes[&link.from].data.kind() == Kind::Connection
                {
                    Some(link.from)
                } else {
                    None
                }
            }))
            .filter(|id| self.nodes[id].data.kind() == Kind::Connection)
            .collect();
        visible.extend(connections.iter().copied());
        for link in &self.links {
            if connections.contains(&link.from) || connections.contains(&link.to) {
                visible.extend([link.from, link.to]);
            }
        }
        visible
    }
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct Components {
    pub contact: bool,
    pub folds: bool,
    pub preserve_volume: bool,
    pub shoulder_assist: bool,
    pub adaptive: bool,
    pub gravity: f32,
    pub chest_pressure: f32,
    pub repulsion: f32,
    pub functional_strength: Option<f32>,
}

impl Default for Components {
    fn default() -> Self {
        Self {
            contact: false,
            folds: false,
            preserve_volume: true,
            shoulder_assist: false,
            adaptive: false,
            gravity: 0.,
            chest_pressure: 1.,
            repulsion: 0.,
            functional_strength: None,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Configuration {
    pub name: String,
    pub components: Components,
    pub manual: BTreeMap<BoneId, BoneEdit>,
    pub graph: Graph,
}

impl Configuration {
    pub fn new(name: String, components: Components) -> Self {
        Self {
            name,
            components,
            manual: BTreeMap::new(),
            graph: Graph::default(),
        }
    }

    pub fn restore(&mut self, poses: &BTreeMap<BoneId, BonePose>) {
        for (&id, pose) in poses {
            self.manual.insert(id, pose.manual);
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Document {
    pub main: Configuration,
    pub experiments: Vec<Configuration>,
    pub active: Option<usize>,
    pub selected: Vec<BoneId>,
}

impl Document {
    pub fn new(main: Components) -> Self {
        Self {
            main: Configuration::new("Основная".into(), main),
            experiments: Vec::new(),
            active: None,
            selected: Vec::new(),
        }
    }

    pub fn current(&self) -> &Configuration {
        self.active.map_or(&self.main, |i| &self.experiments[i])
    }

    pub fn current_mut(&mut self) -> &mut Configuration {
        match self.active {
            Some(i) => &mut self.experiments[i],
            None => &mut self.main,
        }
    }

    fn validate(&self, expected: &[BoneId]) -> Result<(), &'static str> {
        let bone = |id: &BoneId| expected.contains(id);
        let unique = |ids: &[BoneId]| ids.iter().collect::<BTreeSet<_>>().len() == ids.len();
        if self
            .active
            .is_some_and(|active| active >= self.experiments.len())
            || !self.selected.iter().all(bone)
            || !unique(&self.selected)
        {
            return Err("Некорректная конфигурация проекта или список выделения.");
        }
        for config in std::iter::once(&self.main).chain(&self.experiments) {
            let graph = &config.graph;
            let mut seen_bones = BTreeSet::new();
            let c = config.components;
            if !(0.0..=1.0).contains(&c.gravity)
                || !(0.0..=2.0).contains(&c.chest_pressure)
                || !(0.0..=0.5).contains(&c.repulsion)
                || c.functional_strength
                    .is_some_and(|v| !(0.0..=1.0).contains(&v))
                || !config
                    .manual
                    .iter()
                    .all(|(id, edit)| bone(id) && edit.valid())
                || graph.next_id == NodeId::MAX
                || graph
                    .nodes
                    .last_key_value()
                    .is_some_and(|(&id, _)| id >= graph.next_id)
                || !graph.links.iter().all(|&link| graph.valid_link(link))
            {
                return Err("Некорректные идентификаторы костей или связи графа.");
            }
            for node in graph.nodes.values() {
                let valid = match &node.data {
                    Data::Bone { bone: id } => bone(id) && seen_bones.insert(*id),
                    Data::Pose { poses } => {
                        poses.range_unit != Unit::Percent
                            && poses.range.iter().all(|value| value.is_finite())
                            && poses.slots.iter().all(|slot| {
                                let parameter_valid = if poses.unit == Unit::Percent {
                                    (0.0..=100.0).contains(&slot.parameter)
                                } else {
                                    slot.parameter.is_finite()
                                };
                                parameter_valid
                                    && slot.bones.iter().all(|(id, pose)| {
                                        bone(id)
                                            && pose.manual.valid()
                                            && pose
                                                .orientation_parent_xyzw
                                                .iter()
                                                .all(|value| value.is_finite())
                                            && pose
                                                .translation_parent_m
                                                .iter()
                                                .all(|value| value.is_finite())
                                            && pose
                                                .joints_local_mm
                                                .iter()
                                                .flatten()
                                                .all(|value| value.is_finite())
                                    })
                            })
                    }
                    Data::Connection { bones, points } => {
                        unique(bones)
                            && bones.iter().all(bone)
                            && points.iter().all(|&point| point < 2)
                    }
                    Data::Condition {
                        source,
                        motion,
                        axis,
                        start,
                        end,
                        ..
                    } => {
                        bone(source)
                            && *axis < 3
                            && *motion != Motion::Distortion
                            && start.is_finite()
                            && end.is_finite()
                    }
                    Data::Response {
                        target,
                        axis,
                        magnitude,
                        ..
                    } => bone(target) && *axis < 3 && (0.0..=100_000.0).contains(magnitude),
                    Data::Curve { midpoint, .. } => (0.0..=1.0).contains(midpoint),
                };
                if !valid
                    || !node.scope.iter().all(bone)
                    || !node.xy.iter().all(|value| value.is_finite())
                {
                    return Err("Некорректные данные ноды.");
                }
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Resource {
    pub path: PathBuf,
    pub subdivision: usize,
    pub rig_signature: String,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Project {
    format: String,
    version: u32,
    coordinates: serde_json::Value,
    pub resource: Resource,
    pub anatomy: Document,
    pub geometric_profiles: crate::geometric_bones::Profiles,
    pub geometry_layers: [crate::sculpt::EditFile; 2],
    pub evaluated: serde_json::Value,
    pub skeleton_and_automatic_weights: serde_json::Value,
    // Future manual weights are per vertex and use actual node IDs, independent of imports.
    pub manual_weights: BTreeMap<usize, BTreeMap<BoneId, f32>>,
}

impl Project {
    pub fn new(
        resource: Resource,
        anatomy: Document,
        geometric_profiles: crate::geometric_bones::Profiles,
        geometry_layers: [crate::sculpt::EditFile; 2],
        evaluated: serde_json::Value,
        skeleton_and_automatic_weights: serde_json::Value,
        manual_weights: BTreeMap<usize, BTreeMap<BoneId, f32>>,
    ) -> Self {
        Self {
            format: "KAF.VisualAnatomyProject".into(),
            version: 1,
            coordinates: coordinates(),
            resource,
            anatomy,
            geometric_profiles,
            geometry_layers,
            evaluated,
            skeleton_and_automatic_weights,
            manual_weights,
        }
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let file = fs::File::open(path).map_err(|e| e.to_string())?;
        let mut project: Self = serde_json::from_reader(std::io::BufReader::new(file))
            .map_err(|e| format!("Ошибка чтения проекта KAF: {e}"))?;
        if project.format != "KAF.VisualAnatomyProject"
            || project.version != 1
            || project.resource.subdivision > 1
        {
            return Err("Неподдерживаемый формат проекта KAF.".into());
        }
        if project.resource.path.is_relative() {
            project.resource.path = path
                .parent()
                .unwrap_or(Path::new("."))
                .join(&project.resource.path);
        }
        for profile in project.geometric_profiles.values() {
            profile.validate().map_err(str::to_owned)?;
        }
        Ok(project)
    }

    pub fn validate_rig(
        &self,
        rig: &crate::imported_rig::ImportedRig,
        vertices: usize,
    ) -> Result<(), String> {
        if self.resource.rig_signature != format!("{:016x}", rig.sculpt_signature()) {
            return Err(
                "Ресурс модели изменился. Для открытия нужен исходный скелет и исходная сетка."
                    .into(),
            );
        }
        self.anatomy.validate(&rig.joint_ids)?;
        if !self.manual_weights.iter().all(|(&vertex, weights)| {
            vertex < vertices
                && weights.iter().all(|(joint, weight)| {
                    rig.joint_ids.contains(joint) && (0.0..=1.0).contains(weight)
                })
        }) {
            return Err("Некорректные ручные веса.".into());
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        write_json(path, self)
    }

    pub fn export(mut self, path: &Path) -> Result<(), String> {
        self.format = "KAF.AnatomySettings".into();
        write_json(path, &self)
    }
}

fn coordinates() -> serde_json::Value {
    serde_json::json!({
        "bone_id": "glTF node index",
        "handedness": "right-handed, glTF Y up",
        "rotation": "local rest-relative intrinsic XYZ degrees",
        "orientation": "parent-relative quaternion XYZW",
        "manual_translation": "parent axes, millimeters",
        "joint_points": "bone-local, millimeters",
        "rig_translation": "glTF parent-local meters",
        "bind_matrices": "glTF column-major",
        "weight_vertex_order": "KTF imported welded vertex order, grouped by mesh",
        "pose_parameter_units": ["Percent", "Degrees", "Millimeters"]
    })
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let temp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer(&mut writer, value)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        fs::rename(&temp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{imported_rig::ImportedRig, sculpt::Sculpt};
    use glam::Vec3;

    #[test]
    fn anatomy_project_round_trip_keeps_graph_pose_and_experiment_isolated() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/motion-sample.glb");
        let (mut rig, surface) = ImportedRig::load(&source).unwrap();
        let [a, b] = [rig.joint_ids[0], rig.joint_ids[1]];
        let mut doc = Document::new(Components::default());
        doc.experiments.push(Configuration::new(
            "Плечевой пояс".into(),
            Components::default(),
        ));
        doc.active = Some(0);
        doc.selected = vec![a, b];
        let draft = doc.current_mut();
        let graph = &mut draft.graph;
        let bone = graph.bone(a, [0., 0.]);
        assert_eq!(graph.bone(a, [10., 20.]), bone);
        let other_bone = graph.bone(b, [0., 100.]);
        let connection = graph.add(
            Data::Connection {
                bones: [a, b],
                points: [1, 0],
            },
            &[a, b],
            [180., 45.],
        );
        let reaction = graph.add(
            Data::Response {
                target: b,
                motion: Motion::Translation,
                axis: 2,
                positive: false,
                magnitude: 42.,
            },
            &[a, b],
            [360., 45.],
        );
        graph.connect(bone, connection).unwrap();
        graph.connect(other_bone, connection).unwrap();
        graph.connect(connection, reaction).unwrap();
        assert!(graph.connect(reaction, bone).is_err());
        assert_eq!(graph.visible(&[a]).len(), 4);

        let edit = BoneEdit {
            rotation_deg: [36., 10., 0.],
            translation_mm: [10., -15., 20.],
            joints_local_mm: Some([[1., 2., 3.], [4., 5., 6.]]),
        };
        let mut rotations = vec![Vec3::ZERO; rig.node_count()];
        let mut positions = Vec::new();
        rig.evaluate_pose_into(&rotations, &mut positions);
        let before = rig.anatomy_local(a);
        rotations[a] = Vec3::from_array(edit.rotation_deg);
        rig.manual_translation_mm
            .resize(rig.node_count(), Vec3::ZERO);
        rig.manual_translation_mm[a] = Vec3::from_array(edit.translation_mm);
        rig.evaluate_pose_into(&rotations, &mut positions);
        let (translation, rotation) = rig.anatomy_local(a);
        assert!(
            (Vec3::from_array(translation)
                - Vec3::from_array(before.0)
                - Vec3::from_array(edit.translation_mm) * 0.001)
                .length()
                < 1e-6
        );
        assert_ne!(rotation, before.1);
        let mut poses = Poses::default();
        poses.slots[1].bones.insert(
            a,
            BonePose {
                manual: edit,
                translation_parent_m: translation,
                orientation_parent_xyzw: rotation,
                joints_local_mm: edit.joints_local_mm.unwrap(),
            },
        );
        let pose = graph.add(Data::Pose { poses }, &[a, b], [15., 220.]);
        graph.connect(pose, connection).unwrap();
        draft.manual.insert(a, BoneEdit::default());

        let file =
            std::env::temp_dir().join(format!("ktf-anatomy-test-{}.kaf.json", std::process::id()));
        let geometry = std::array::from_fn(|i| {
            let mut layer = Sculpt::default();
            layer.bind(
                &surface,
                rig.sculpt_signature() ^ (0x504f534500 + i as u64),
                rig.joint_ids.len(),
            );
            layer.project_edit()
        });
        let project = Project::new(
            Resource {
                path: source,
                subdivision: 0,
                rig_signature: format!("{:016x}", rig.sculpt_signature()),
            },
            doc,
            Default::default(),
            geometry,
            serde_json::Value::Null,
            rig.skinning_audit(),
            BTreeMap::new(),
        );
        project.save(&file).unwrap();
        project.save(&file).unwrap();
        let mut result = Project::open(&file).unwrap();
        let export = file.with_extension("settings.json");
        project.export(&export).unwrap();
        let settings: serde_json::Value =
            serde_json::from_slice(&fs::read(&export).unwrap()).unwrap();
        assert_eq!(settings["format"], "KAF.AnatomySettings");
        assert_eq!(settings["version"], 1);
        assert_eq!(settings["coordinates"]["bone_id"], "glTF node index");
        assert!(Project::open(&export).is_err());
        fs::remove_file(export).unwrap();
        fs::remove_file(file).unwrap();
        result.validate_rig(&rig, surface.rest.len()).unwrap();
        assert!(result.anatomy.main.graph.nodes.is_empty());
        let experiment = result.anatomy.current_mut();
        assert_eq!(experiment.graph.nodes[&pose].xy, [15., 220.]);
        assert_eq!(experiment.graph.links.len(), 4);
        let Data::Pose { poses } = &experiment.graph.nodes[&pose].data else {
            panic!("pose missing")
        };
        let saved = poses.slots[1].bones.clone();
        assert_eq!(poses.slots[1].parameter, 50.);
        experiment.restore(&saved);
        assert!(experiment.manual[&a] == edit);
        experiment.graph.remove(connection);
        assert!(experiment.graph.links.is_empty());
        result.resource.rig_signature = "changed".into();
        assert!(result.validate_rig(&rig, surface.rest.len()).is_err());
    }
}
