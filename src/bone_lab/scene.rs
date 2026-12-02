use super::library::{valid, Kind, Template};
use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

const LIMIT: usize = 96;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Bone {
    pub id: u64,
    pub template: String,
    pub mirrored: bool,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    pub lod: u8,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub edited: BTreeMap<u8, BTreeMap<usize, [f32; 3]>>,
}

impl Bone {
    pub fn shape<'a>(&'a self, template: &'a Template) -> impl Iterator<Item = Vec3> + 'a {
        let edits = self.edited.get(&template.lod);
        template.points.iter().enumerate().map(move |(i, point)| {
            edits
                .and_then(|map| map.get(&i))
                .map_or(*point, |p| (*p).into())
        })
    }

    pub fn set_vertex(&mut self, template: &Template, vertex: usize, p: Vec3) {
        if p == template.points[vertex] {
            if let Some(edits) = self.edited.get_mut(&template.lod) {
                edits.remove(&vertex);
                if edits.is_empty() {
                    self.edited.remove(&template.lod);
                }
            }
        } else {
            self.edited
                .entry(template.lod)
                .or_default()
                .insert(vertex, p.to_array());
        }
    }

    pub fn is_edited(&self) -> bool {
        self.edited.contains_key(&self.lod)
    }

    pub fn orientation(&self) -> Quat {
        let [x, y, z] = self.rotation_deg.map(f32::to_radians);
        Quat::from_euler(EulerRot::XYZ, x, y, z)
    }

    pub fn handed_scale(&self) -> Vec3 {
        Vec3::from(self.scale) * Vec3::new(if self.mirrored { -1.0 } else { 1.0 }, 1.0, 1.0)
    }

    pub fn transform(&self, point: Vec3) -> Vec3 {
        Vec3::from(self.position) + self.orientation() * (self.handed_scale() * point)
    }

    pub fn inverse_vector(&self, vector: Vec3) -> Vec3 {
        (self.orientation().conjugate() * vector) / self.handed_scale()
    }

    fn mirrored(&mut self) {
        self.mirrored = !self.mirrored;
        self.position[0] = -self.position[0];
        self.rotation_deg[1] = -self.rotation_deg[1];
        self.rotation_deg[2] = -self.rotation_deg[2];
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Scene {
    schema: u32,
    pub bones: Vec<Bone>,
    next_id: u64,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            schema: 2,
            bones: Vec::new(),
            next_id: 1,
        }
    }
}

fn scene_path(path: &Path) -> std::path::PathBuf {
    if path.to_string_lossy().ends_with(".bone-lab.json") {
        path.to_owned()
    } else {
        path.with_extension("bone-lab.json")
    }
}

impl Scene {
    fn insert(&mut self, mut bone: Bone) -> Result<u64, &'static str> {
        if self.bones.len() >= LIMIT {
            return Err("Достигнут лимит экземпляров лаборатории.");
        }
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or("Закончились идентификаторы.")?;
        bone.id = id;
        self.bones.push(bone);
        Ok(id)
    }

    pub fn add(&mut self, template: &Template) -> Result<u64, &'static str> {
        self.insert(Bone {
            id: 0,
            template: template.id.into(),
            mirrored: false,
            position: [0.0; 3],
            rotation_deg: [0.0; 3],
            scale: [1.0; 3],
            lod: template.lod,
            edited: BTreeMap::new(),
        })
    }

    pub fn copy(&mut self, id: u64, mirror: bool) -> Result<u64, &'static str> {
        let mut bone = self
            .bones
            .iter()
            .find(|bone| bone.id == id)
            .ok_or("Экземпляр не найден.")?
            .clone();
        if mirror {
            bone.mirrored();
        } else {
            bone.position[0] = (bone.position[0] + 0.04).min(10.0);
        }
        self.insert(bone)
    }

    pub fn assembly(templates: &[Template], lod: u8) -> Self {
        let template = |kind| {
            templates
                .iter()
                .find(|t| t.kind == kind && t.lod == lod)
                .unwrap()
        };
        let mut scene = Self::default();
        let thorax = template(Kind::RibCage);
        scene.add(thorax).unwrap();
        for kind in [Kind::Clavicle, Kind::Scapula, Kind::Humerus] {
            let t = template(kind);
            let id = scene.add(t).unwrap();
            scene.bones.last_mut().unwrap().position = (t.offset - thorax.offset).to_array();
            scene.copy(id, true).unwrap();
        }
        scene
    }

    pub fn validate(&self, templates: &[Template]) -> Result<(), &'static str> {
        if self.schema != 2 || self.next_id == 0 || self.bones.len() > LIMIT {
            return Err("Версия или размер сцены не поддерживаются.");
        }
        let mut ids = BTreeSet::new();
        for b in &self.bones {
            let t = templates
                .iter()
                .find(|t| t.id == b.template && t.lod == b.lod)
                .ok_or("Неизвестный шаблон.")?;
            if !ids.insert(b.id)
                || b.id == 0
                || b.id >= self.next_id
                || (b.mirrored && !t.kind.bilateral())
            {
                return Err("Некорректный идентификатор или сторона.");
            }
            if !b.position.iter().all(|v| v.is_finite() && v.abs() <= 10.0)
                || !b
                    .rotation_deg
                    .iter()
                    .all(|v| v.is_finite() && v.abs() <= 360.0)
                || !b.scale.iter().all(|&v| (0.01..=20.0).contains(&v))
            {
                return Err("Трансформация выходит за пределы лаборатории.");
            }
            for (&lod, edits) in &b.edited {
                let t = templates
                    .iter()
                    .find(|t| t.id == b.template && t.lod == lod)
                    .ok_or("Неизвестный уровень детализации.")?;
                if edits.keys().any(|&i| i >= t.points.len())
                    || !valid(t, &b.shape(t).collect::<Vec<_>>())
                {
                    return Err("Некорректная геометрия экземпляра.");
                }
            }
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        use std::{fs::OpenOptions, io::Write};
        let path = scene_path(path);
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp)
            .map_err(|e| e.to_string())?;
        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            serde_json::to_writer_pretty(&mut file, self)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp, &path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(temp);
        }
        result.map_err(|e| e.to_string())
    }

    pub fn load(path: &Path, templates: &[Template]) -> Result<Self, String> {
        use std::io::Read;
        // Limit even modified or manually authored inputs before JSON allocation.
        let file = std::fs::File::open(scene_path(path)).map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() > 5_000_000 {
            return Err("Файл лаборатории слишком велик.".into());
        }
        let scene: Self =
            serde_json::from_reader(file.take(5_000_001)).map_err(|e| e.to_string())?;
        scene.validate(templates)?;
        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bone_lab::library::templates;

    #[test]
    fn copies_and_reflections_leave_other_instances_and_template_intact() {
        let ts = templates();
        let t = &ts[2];
        let mut scene = Scene::default();
        let id = scene.add(t).unwrap();
        scene.bones[0].position = [0.11, 0.2, 0.01];
        scene.bones[0].scale = [0.8, 1.2, 1.4];
        scene.bones[0].rotation_deg = [19.0, -31.0, 7.0];
        scene.copy(id, true).unwrap();
        let [a, b] = scene.bones.as_slice() else {
            panic!()
        };
        for point in &t.points {
            let expected = a.transform(*point) * Vec3::new(-1.0, 1.0, 1.0);
            assert!(b.transform(*point).distance(expected) < 1e-6);
        }
        let p = t.points[0];
        scene.bones[1].set_vertex(t, 0, p + 1e-6 * Vec3::X);
        assert_eq!(scene.bones[0].shape(t).next(), Some(p));
        assert_ne!(scene.bones[1].shape(t).next(), Some(p));
        assert_eq!(t.points[0], p);
        let saved_edit = scene.bones[1].shape(t).next().unwrap();
        scene.bones[1].lod = 1;
        assert_eq!(scene.bones[1].shape(&ts[1]).next(), Some(ts[1].points[0]));
        scene.bones[1].lod = 2;
        assert_eq!(scene.bones[1].shape(t).next(), Some(saved_edit));
        assert!(scene.validate(&ts).is_ok());
    }

    #[test]
    fn assembly_and_atomic_file_roundtrip() {
        let ts = templates();
        let scene = Scene::assembly(&ts, 1);
        let working = Scene::assembly(&ts, super::super::library::ADAPTIVE);
        working.validate(&ts).unwrap();
        assert_eq!(working.bones.len(), scene.bones.len());
        for (reference, adaptive) in scene.bones.iter().zip(&working.bones) {
            assert_ne!(reference.lod, adaptive.lod);
            assert_eq!(reference.position, adaptive.position);
            assert_eq!(reference.mirrored, adaptive.mirrored);
        }
        assert_eq!(scene.bones.len(), 7);
        assert_eq!(scene.bones.iter().filter(|b| b.mirrored).count(), 3);
        let center = ts
            .iter()
            .find(|t| t.kind == Kind::RibCage && t.lod == 1)
            .unwrap()
            .offset;
        for i in [1, 3, 5] {
            let b = &scene.bones[i];
            let t = ts
                .iter()
                .find(|t| t.id == b.template && t.lod == b.lod)
                .unwrap();
            assert!(Vec3::from(b.position).distance(t.offset - center) < 1e-7);
        }
        assert!(scene.validate(&ts).is_ok());
        let path = std::env::temp_dir().join(format!("ktf-{}-lab-test.json", std::process::id()));
        scene.save(&path).unwrap();
        scene.save(&path).unwrap();
        let restored = Scene::load(&path, &ts).unwrap();
        assert_eq!(
            serde_json::to_value(restored).unwrap(),
            serde_json::to_value(scene).unwrap()
        );
        std::fs::remove_file(path.with_extension("bone-lab.json")).unwrap();
    }
}
