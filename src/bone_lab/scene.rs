use super::library::{valid, Kind, Template};
use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, path::Path};

const LIMIT: usize = 96;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Bone {
    pub id: u64,
    pub template: String,
    pub mirrored: bool,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edited: Option<Vec<[f32; 3]>>,
}

impl Bone {
    pub fn shape<'a>(&'a self, template: &'a Template) -> impl Iterator<Item = Vec3> + 'a {
        (0..template.points.len()).map(|i| {
            self.edited
                .as_ref()
                .map_or(template.points[i], |p| p[i].into())
        })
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
            schema: 1,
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
            edited: None,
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

    pub fn assembly(templates: &[Template]) -> Self {
        let template = |kind| templates.iter().find(|t| t.kind == kind).unwrap();
        let mut scene = Self::default();
        scene.add(template(Kind::RibCage)).unwrap();
        let clavicle = template(Kind::Clavicle);
        let scapula = template(Kind::Scapula);
        let humerus = template(Kind::Humerus);
        for (t, pos, rotation) in [
            (clavicle, Vec3::new(0.021, 0.108, 0.078), [0.0, 18.0, 3.0]),
            (scapula, Vec3::new(0.177, 0.085, 0.013), [0.0, 14.0, 0.0]),
            (humerus, Vec3::new(0.210, 0.082, 0.018), [0.0, -7.0, 7.0]),
        ] {
            let id = scene.add(t).unwrap();
            let bone = scene.bones.last_mut().unwrap();
            bone.position = pos.to_array();
            bone.rotation_deg = rotation;
            scene.copy(id, true).unwrap();
        }
        scene
    }

    pub fn validate(&self, templates: &[Template]) -> Result<(), &'static str> {
        if self.schema != 1 || self.next_id == 0 || self.bones.len() > LIMIT {
            return Err("Версия или размер сцены не поддерживаются.");
        }
        let mut ids = BTreeSet::new();
        for b in &self.bones {
            let t = templates
                .iter()
                .find(|t| t.id == b.template)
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
            if let Some(p) = &b.edited {
                if p.len() != t.points.len()
                    || !valid(t, &p.iter().copied().map(Vec3::from).collect::<Vec<_>>())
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
        let t = &ts[0];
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
        scene.bones[1].edited = Some(t.points.iter().map(|p| p.to_array()).collect());
        scene.bones[1].edited.as_mut().unwrap()[0][0] += 0.0001;
        assert_eq!(scene.bones[0].shape(t).next(), Some(p));
        assert_ne!(scene.bones[1].shape(t).next(), Some(p));
        assert_eq!(t.points[0], p);
        assert!(scene.validate(&ts).is_ok());
    }

    #[test]
    fn assembly_and_atomic_file_roundtrip() {
        let ts = templates();
        let scene = Scene::assembly(&ts);
        assert_eq!(scene.bones.len(), 7);
        assert_eq!(scene.bones.iter().filter(|b| b.mirrored).count(), 3);
        let point = |object: usize, joint: usize| {
            let b = &scene.bones[object];
            let t = ts.iter().find(|t| t.id == b.template).unwrap();
            b.transform(t.landmarks[joint].center)
        };
        for (clavicle, scapula, humerus, thorax_joint) in [(1, 3, 5, 1), (2, 4, 6, 0)] {
            let sc = point(clavicle, 0).distance(point(0, thorax_joint));
            let ac = point(clavicle, 1).distance(point(scapula, 1));
            let gh = point(humerus, 0).distance(point(scapula, 0));
            println!(
                "Assembly landmark distances: SC {:.1} mm, AC {:.1} mm, GH {:.1} mm",
                sc * 1000.,
                ac * 1000.,
                gh * 1000.
            );
            assert!(sc < 0.020 && ac < 0.025 && gh < 0.040);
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
