use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Region {
    pub name: String,
    pub influence_strength: f32,
    pub falloff: f32,
    pub direction: [f32; 3],
    pub attachment: f32,
    pub rigidity: f32,
    pub sliding: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Profile {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[usize; 3]>,
    #[serde(default)]
    pub quads: Vec<[usize; 4]>,
    pub face_regions: Vec<usize>,
    pub regions: Vec<Region>,
}

pub(crate) type Profiles = std::collections::BTreeMap<String, Profile>;

pub(crate) fn sidecar(model: &std::path::Path) -> std::path::PathBuf {
    model.with_extension("ktf-bones.json")
}

pub(crate) fn read_for_model(model: &std::path::Path) -> Result<Profiles, String> {
    let file = match std::fs::File::open(sidecar(model)) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Profiles::new()),
        Err(e) => return Err(e.to_string()),
    };
    let profiles: Profiles = serde_json::from_reader(file).map_err(|e| e.to_string())?;
    for profile in profiles.values() { profile.validate().map_err(str::to_owned)?; }
    Ok(profiles)
}

pub(crate) fn save_sidecar(path: &std::path::Path, profiles: &Profiles) -> Result<(), String> {
    use std::{fs::OpenOptions, io::Write};
    for profile in profiles.values() { profile.validate().map_err(str::to_owned)?; }
    let temporary = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let mut file = OpenOptions::new().create_new(true).write(true).open(&temporary)
        .map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        serde_json::to_writer_pretty(&mut file, profiles)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() { let _ = std::fs::remove_file(&temporary); }
    result.map_err(|e| e.to_string())
}

impl Profile {
    pub(crate) fn read(
        setting: &str,
        default: fn() -> Self,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let profile = if let Some(path) = std::env::var_os(setting) {
            serde_json::from_reader(std::fs::File::open(path)?)?
        } else {
            default()
        };
        profile.validate()?;
        Ok(profile)
    }

    pub(crate) fn scapula() -> Self {
        Self {
            vertices: vec![
                [0.14, 0.01, -0.195], // superior angle
                [0.26, 0.04, -0.175],
                [0.44, 0.015, -0.100], // superior rim of glenoid
                [0.45, -0.12, -0.112],
                [0.34, -0.25, -0.15],
                [0.20, -0.43, -0.165], // inferior angle
                [0.13, -0.30, -0.202],
                [0.12, -0.14, -0.206],
                [0.24, -0.13, -0.238], // scapular spine
                [0.51, 0.085, -0.105], // acromion
                [0.48, 0.11, -0.137],
            ],
            triangles: (0..8)
                .map(|i| [8, i, (i + 1) % 8])
                .chain([[1, 9, 2], [1, 10, 9]])
                .collect(),
            quads: Vec::new(),
            face_regions: vec![0, 0, 0, 1, 1, 1, 1, 0, 2, 2],
            regions: [
                ("spine", [1., 0.2, 0.], 0.65, 0.35),
                ("blade", [0., -1., 0.], 0.35, 0.70),
                ("acromion", [1., 0., 0.], 0.85, 0.15),
            ]
            .into_iter()
            .map(|(name, direction, attachment, sliding)| Region {
                name: name.into(),
                influence_strength: 1.,
                falloff: 0.15,
                direction,
                attachment,
                rigidity: 1.,
                sliding,
            })
            .collect(),
        }
    }

    pub(crate) fn clavicle() -> Self {
        let centers = [0., 0.091, 0.072, 0.01, -0.055, -0.043, 0.];
        let vertices = centers
            .iter()
            .enumerate()
            .flat_map(|(i, &curve)| {
                let u = i as f32 / 6.;
                let half = 0.055 - 0.018 * (std::f32::consts::PI * u).sin();
                [
                    [u, 0.07 * (std::f32::consts::PI * u).sin(), curve - half],
                    [u, 0.07 * (std::f32::consts::PI * u).sin(), curve + half],
                ]
            })
            .collect();
        Self {
            vertices,
            triangles: Vec::new(),
            quads: (0..6)
                .map(|i| [2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
                .collect(),
            face_regions: vec![0, 0, 1, 1, 2, 2],
            regions: ["sternal", "shaft", "acromial"]
                .into_iter()
                .enumerate()
                .map(|(i, name)| Region {
                    name: name.into(),
                    influence_strength: 0.8,
                    falloff: 0.16,
                    direction: [1., 0., 0.],
                    attachment: if i == 1 { 0.5 } else { 0.9 },
                    rigidity: 1.,
                    sliding: 0.,
                })
                .collect(),
        }
    }

    fn triangulated(&self) -> impl Iterator<Item = ([usize; 3], usize)> + '_ {
        self.triangles
            .iter()
            .copied()
            .zip(self.face_regions.iter().copied())
            .chain(
                self.quads
                    .iter()
                    .zip(self.face_regions.iter().skip(self.triangles.len()))
                    .flat_map(|(&[a, b, c, d], &region)| {
                        [([a, b, c], region), ([a, c, d], region)]
                    }),
            )
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.vertices.len() > 1024
            || self.triangles.len() > 2048
            || self.quads.len() > 1024
            || self.face_regions.is_empty()
            || self.face_regions.len() != self.triangles.len() + self.quads.len()
            || self
                .vertices
                .iter()
                .flatten()
                .any(|value| !value.is_finite() || value.abs() > 2.)
            || self.face_regions.iter().any(|&id| id >= self.regions.len())
        {
            return Err("Invalid geometric bone topology or coordinates");
        }
        for region in &self.regions {
            if region.name.is_empty()
                || !region.falloff.is_finite()
                || region.falloff <= 0.
                || !Vec3::from_array(region.direction)
                    .length_squared()
                    .is_finite()
                || Vec3::from_array(region.direction).length_squared() < 1e-8
                || [
                    region.influence_strength,
                    region.attachment,
                    region.rigidity,
                    region.sliding,
                ]
                .iter()
                .any(|v| !(0. ..=1.).contains(v))
            {
                return Err("Invalid geometric bone region parameters");
            }
        }
        for (face, _) in self.triangulated() {
            let [a, b, c] = face.map(|i| self.vertices.get(i).copied().map(Vec3::from_array));
            let (Some(a), Some(b), Some(c)) = (a, b, c) else {
                return Err("Geometric bone index outside its vertex array");
            };
            if (b - a).cross(c - a).length_squared() < 1e-12 {
                return Err("Geometric bone contains a degenerate triangle");
            }
        }
        Ok(())
    }
}

#[derive(Serialize)]
pub(crate) struct SurfacePoint {
    pub face: usize,
    pub region: usize,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub distance: f32,
}

#[derive(Clone, Serialize)]
pub(crate) struct MeshBone {
    pub name: &'static str,
    pub anchor: usize,
    pub virtual_anchor: bool,
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub quads: Vec<[usize; 4]>,
    pub edges: Vec<[usize; 2]>,
    pub face_regions: Vec<usize>,
    pub region_area: Vec<f32>,
    pub regions: Vec<Region>,
    #[serde(skip)]
    pub profile_to_local: Mat4,
}

impl MeshBone {
    pub(crate) fn new(
        name: &'static str,
        anchor: usize,
        virtual_anchor: bool,
        profile: &Profile,
        transform: impl Fn(Vec3) -> Vec3,
        direction: impl Fn(Vec3) -> Vec3,
        mirrored: bool,
    ) -> Self {
        let vertices: Vec<_> = profile
            .vertices
            .iter()
            .map(|&p| transform(Vec3::from_array(p)))
            .collect();
        let origin = transform(Vec3::ZERO);
        let profile_to_local = Mat4::from_cols(
            (transform(Vec3::X) - origin).extend(0.),
            (transform(Vec3::Y) - origin).extend(0.),
            (transform(Vec3::Z) - origin).extend(0.),
            origin.extend(1.),
        );
        let (mut triangles, face_regions): (Vec<_>, Vec<_>) = profile.triangulated().unzip();
        let mut quads = profile.quads.clone();
        if mirrored {
            for q in &mut quads {
                q.swap(1, 3);
            }
        }
        let mut edges = Vec::with_capacity(triangles.len() * 3);
        let mut region_area = vec![0.; profile.regions.len()];
        for (index, (face, &region)) in triangles.iter_mut().zip(&face_regions).enumerate() {
            if mirrored {
                face.swap(1, 2);
            }
            let [a, b, c] = face.map(|i| vertices[i]);
            region_area[region] += 0.5 * (b - a).cross(c - a).length();
            if index < profile.triangles.len() {
                for [a, b] in [[face[0], face[1]], [face[1], face[2]], [face[2], face[0]]] {
                    edges.push([a.min(b), a.max(b)]);
                }
            }
        }
        for &[a, b, c, d] in &quads {
            for [a, b] in [[a, b], [b, c], [c, d], [d, a]] {
                edges.push([a.min(b), a.max(b)]);
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let mut regions = profile.regions.clone();
        for region in &mut regions {
            region.direction = direction(Vec3::from_array(region.direction))
                .normalize_or_zero()
                .to_array();
        }
        Self {
            name,
            anchor,
            virtual_anchor,
            vertices: vertices.into_iter().map(|p| p.to_array()).collect(),
            triangles,
            quads,
            edges,
            face_regions,
            region_area,
            regions,
            profile_to_local,
        }
    }

    pub(crate) fn closest(&self, local: Vec3) -> Option<SurfacePoint> {
        self.triangles
            .iter()
            .enumerate()
            .filter_map(|(face, corners)| {
                let [a, b, c] = corners.map(|index| Vec3::from_array(self.vertices[index]));
                let normal = (b - a).cross(c - a).try_normalize()?;
                let point = crate::data::closest_on_face(local, a, b, c, normal);
                Some(SurfacePoint {
                    face,
                    region: self.face_regions[face],
                    point: point.to_array(),
                    normal: normal.to_array(),
                    distance: point.distance(local),
                })
            })
            .min_by(|a, b| a.distance.total_cmp(&b.distance))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_scapula_has_ten_faces_and_valid_nearest_surface() {
        let profile = Profile::scapula();
        profile.validate().unwrap();
        let bone = MeshBone::new("left", 1, true, &profile, |p| p, |d| d, false);
        assert_eq!(bone.triangles.len(), 10);
        assert!(bone.region_area.iter().all(|&area| area > 0.));
        let [a, b, c] = bone.triangles[4].map(|i| Vec3::from_array(bone.vertices[i]));
        let p = (a + b + c) / 3.;
        let hit = bone.closest(p).unwrap();
        assert_eq!(hit.face, 4);
        assert!(hit.distance < 1e-6);
        assert!((Vec3::from_array(hit.normal).length() - 1.).abs() < 1e-6);
    }

    #[test]
    fn invalid_indices_and_zero_area_are_rejected() {
        let mut profile = Profile::scapula();
        profile.triangles[8][0] = profile.vertices.len();
        assert!(profile.validate().is_err());
        profile.triangles[8] = [0; 3];
        assert!(profile.validate().is_err());
    }

    #[test]
    fn clavicle_keeps_six_quads_and_one_continuous_strip() {
        let profile = Profile::clavicle();
        profile.validate().unwrap();
        let bone = MeshBone::new("clavicle", 1, false, &profile, |p| p, |d| d, false);
        assert_eq!(
            (
                bone.vertices.len(),
                bone.quads.len(),
                bone.triangles.len(),
                bone.edges.len()
            ),
            (14, 6, 12, 19)
        );
        assert_eq!(bone.face_regions, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
        let p = Vec3::new(0.5, 0.07, 0.01);
        assert!(bone.closest(p).unwrap().distance < 1e-6);
    }
}
