use crate::{camera::plane_intersection, data::Surface, physics::Simulation};
use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Clone, Copy, PartialEq)]
pub enum Brush {
    Move,
    Inflate,
    Flatten,
    Smooth,
}

impl Brush {
    pub const ALL: [Self; 4] = [Self::Move, Self::Inflate, Self::Flatten, Self::Smooth];

    pub fn label(self) -> &'static str {
        match self {
            Self::Move => "Move",
            Self::Inflate => "Inflate",
            Self::Flatten => "Push in",
            Self::Smooth => "Smooth",
        }
    }
}

pub struct Stroke {
    center: Vec3,
    plane_normal: Vec3,
    selected: Vec<(usize, f32)>,
    original: BTreeMap<usize, Vec3>,
    brush: Brush,
    radius: f32,
    strength: f32,
}

impl Stroke {
    pub fn new(
        simulation: &Simulation,
        eye: Vec3,
        ray: Vec3,
        plane_normal: Vec3,
        brush: Brush,
        radius: f32,
        strength: f32,
    ) -> Option<Self> {
        let hit = simulation.pick(eye, ray)?;
        let selected = if brush == Brush::Move {
            simulation.sculpt_region(&hit, radius)
        } else {
            Vec::new()
        };
        let original = selected
            .iter()
            .map(|&(index, _)| (index, simulation.positions[index]))
            .collect();
        Some(Self {
            center: hit.point,
            plane_normal,
            selected,
            original,
            brush,
            radius,
            strength,
        })
    }

    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength.clamp(0.0, 2.0);
    }

    pub fn preview(
        &mut self,
        sim: &mut Simulation,
        eye: Vec3,
        ray: Vec3,
        elapsed: f32,
        baseline: &[Vec3],
        normals_only: bool,
    ) {
        let limit = if normals_only { 0.16 } else { 0.70 } * self.radius;
        if self.brush == Brush::Move {
            let Some(target) = plane_intersection(eye, ray, self.center, self.plane_normal) else {
                return;
            };
            let delta = ((target - self.center) * self.strength).clamp_length_max(limit);
            for &(index, weight) in &self.selected {
                sim.positions[index] = self.original[&index] + weight * delta;
            }
            return;
        }
        let Some(hit) = sim.pick(eye, ray) else {
            return;
        };
        let elapsed = elapsed.clamp(0.0, 0.05);
        let region = sim.sculpt_region(&hit, self.radius);
        let height = elapsed
            * self.strength
            * self.radius.max(0.035)
            * if normals_only { 0.35 } else { 1.25 };
        let smooth = 1.0 - (-elapsed * self.strength * 10.0).exp();
        let mut normals = Vec::new();
        if self.brush != Brush::Smooth {
            normals.resize(sim.positions.len(), Vec3::ZERO);
            sim.surface.normals(&sim.positions, &mut normals);
        }
        let deltas: Vec<_> = region
            .into_iter()
            .map(|(index, weight)| {
                let point = sim.positions[index];
                let delta = match self.brush {
                    Brush::Inflate => normals[index] * height,
                    Brush::Flatten => -normals[index] * height,
                    Brush::Smooth => (baseline[index] - point) * smooth,
                    Brush::Move => unreachable!(),
                };
                (index, point, weight * delta)
            })
            .collect();
        for (index, point, delta) in deltas {
            let before = *self.original.entry(index).or_insert(point);
            sim.positions[index] = if self.brush == Brush::Smooth {
                let next = point + delta;
                if next.distance_squared(baseline[index]) < 1.0e-8 {
                    baseline[index]
                } else {
                    next
                }
            } else {
                before + (point + delta - before).clamp_length_max(limit)
            };
        }
    }

    pub fn finish(self, positions: &mut [Vec3], commit: bool) -> Vec<(usize, Vec3)> {
        self.original
            .into_iter()
            .filter_map(|(index, before)| {
                let delta = positions[index] - before;
                positions[index] = before;
                (commit && delta.length_squared() > 1.0e-10).then_some((index, delta))
            })
            .collect()
    }
}

pub fn inverse_delta(matrix: Mat3, delta: Vec3) -> Option<Vec3> {
    let scale = matrix.x_axis.length() * matrix.y_axis.length() * matrix.z_axis.length();
    let determinant = matrix.determinant();
    if !scale.is_finite() || scale < 1.0e-12 || determinant.abs() <= 0.06 * scale {
        return None;
    }
    let local = matrix.inverse() * delta;
    (local.is_finite() && (matrix * local - delta).length_squared() < 1.0e-7).then_some(local)
}

#[derive(Clone, Copy)]
struct Change {
    index: usize,
    before: Vec3,
    after: Vec3,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Driver {
    pose: Vec<[f32; 4]>,
    offsets: Vec<(usize, [f32; 3])>,
}

fn driver_radius() -> f32 {
    28.0
}

fn pose_distance(pose: &[[f32; 4]], key: &[[f32; 4]]) -> f32 {
    if pose.is_empty() || pose.len() != key.len() {
        return f32::INFINITY;
    }
    let similarity = pose
        .iter()
        .zip(key)
        .map(|(&a, &b)| {
            glam::Quat::from_array(a)
                .dot(glam::Quat::from_array(b))
                .abs()
        })
        .fold(1.0_f32, f32::min);
    2.0 * similarity.clamp(0.0, 1.0).acos().to_degrees()
}

pub fn blend_drivers(drivers: &[Driver], radius: f32, pose: &[[f32; 4]], out: &mut [Vec3]) {
    out.fill(Vec3::ZERO);
    let mut weights = Vec::new();
    let mut coverage: f32 = 0.0;
    let mut total = 0.0;
    for driver in drivers {
        let angle = pose_distance(pose, &driver.pose);
        let u = (1.0 - angle / radius).clamp(0.0, 1.0);
        if u == 0.0 {
            continue;
        }
        let fade = u * u * (3.0 - 2.0 * u);
        let weight = fade / (angle * angle + 0.001);
        weights.push((driver, weight));
        coverage = coverage.max(fade);
        total += weight;
    }
    if total == 0.0 {
        return;
    }
    for (driver, weight) in weights {
        let amount = coverage * weight / total;
        for &(index, offset) in &driver.offsets {
            out[index] += Vec3::from(offset) * amount;
        }
    }
}

#[derive(Clone)]
enum Edit {
    Shape(Vec<Change>),
    Drivers {
        before: Vec<Driver>,
        after: Vec<Driver>,
    },
    Load {
        shape: Vec<Change>,
        before: (Vec<Driver>, f32),
        after: (Vec<Driver>, f32),
    },
}

#[derive(Serialize, Deserialize)]
pub(crate) struct EditFile {
    version: u32,
    mesh: String,
    offsets: Vec<(usize, [f32; 3])>,
    #[serde(default)]
    drivers: Vec<Driver>,
    #[serde(default = "driver_radius")]
    driver_radius: f32,
}

pub struct Sculpt {
    pub enabled: bool,
    pub stroke: Option<Stroke>,
    pub brush: Brush,
    pub radius: f32,
    pub strength: f32,
    pub path: String,
    pub status: String,
    pub dirty: bool,
    pub offsets: Vec<Vec3>,
    pub original: Vec<Vec3>,
    fingerprint: String,
    pub driver_brush: bool,
    pub drivers: Vec<Driver>,
    pub driver_radius: f32,
    key_channels: usize,
    undo: Vec<Edit>,
    redo: Vec<Edit>,
}

impl Default for Sculpt {
    fn default() -> Self {
        Self {
            enabled: false,
            stroke: None,
            brush: Brush::Move,
            radius: 0.18,
            strength: 0.55,
            path: String::new(),
            status: String::new(),
            dirty: false,
            offsets: Vec::new(),
            original: Vec::new(),
            fingerprint: String::new(),
            driver_brush: false,
            drivers: Vec::new(),
            driver_radius: driver_radius(),
            key_channels: 0,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }
}

impl Sculpt {
    pub fn bind(&mut self, surface: &Surface, rig_space: u64, key_channels: usize) {
        if !self.original.is_empty() {
            return;
        }
        self.original.clone_from(&surface.rest);
        self.key_channels = key_channels;
        self.offsets.resize(surface.rest.len(), Vec3::ZERO);
        let mut hash = 14695981039346656037_u64;
        let mut feed = |value: u64| {
            hash = (hash ^ value).wrapping_mul(1099511628211);
        };
        feed(rig_space);
        feed(surface.rest.len() as u64);
        for point in &surface.rest {
            for value in point.to_array() {
                feed(value.to_bits() as u64);
            }
        }
        for face in surface.faces() {
            feed(face.len() as u64);
            for &index in face {
                feed(index as u64);
            }
        }
        self.fingerprint = format!("{hash:016x}");
        self.path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("geometry-edits")
            .join(format!("{}.ktfgeo.json", self.fingerprint))
            .display()
            .to_string();
    }

    fn remember(&mut self, edit: Edit) {
        self.run(&edit, true);
        self.redo.clear();
        if self.undo.len() == 40 {
            self.undo.remove(0);
        }
        self.undo.push(edit);
        self.dirty = true;
    }

    fn differences(&self, values: impl IntoIterator<Item = (usize, Vec3)>) -> Vec<Change> {
        values
            .into_iter()
            .filter_map(|(index, after)| {
                let before = self.offsets[index];
                (after != before).then_some(Change {
                    index,
                    before,
                    after,
                })
            })
            .collect()
    }

    fn run(&mut self, edit: &Edit, forward: bool) {
        let changes = match edit {
            Edit::Shape(changes) => changes,
            Edit::Drivers { before, after } => {
                self.drivers
                    .clone_from(if forward { after } else { before });
                return;
            }
            Edit::Load {
                shape,
                before,
                after,
            } => {
                let (drivers, radius) = if forward { after } else { before };
                self.drivers.clone_from(drivers);
                self.driver_radius = *radius;
                shape
            }
        };
        for change in changes {
            self.offsets[change.index] = if forward { change.after } else { change.before };
        }
    }

    pub fn apply(&mut self, values: impl IntoIterator<Item = (usize, Vec3)>) -> bool {
        let changes = self.differences(values);
        if changes.is_empty() {
            return false;
        }
        self.remember(Edit::Shape(changes));
        true
    }

    pub fn record_driver(&mut self, pose: Vec<[f32; 4]>, changes: &[(usize, Vec3)]) {
        let before = self.drivers.clone();
        let mut after = before.clone();
        let exact = after
            .iter()
            .position(|key| pose_distance(&pose, &key.pose) < 0.40);
        let mut offsets = vec![Vec3::ZERO; self.offsets.len()];
        blend_drivers(&before, self.driver_radius, &pose, &mut offsets);
        for &(index, delta) in changes {
            offsets[index] += delta;
        }
        let driver = Driver {
            pose,
            offsets: sparse_offsets(&offsets),
        };
        if let Some(index) = exact {
            after[index] = driver;
        } else {
            after.push(driver);
        }
        self.remember(Edit::Drivers { before, after });
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        let Some(edit) = self.undo.pop() else {
            return false;
        };
        self.run(&edit, false);
        self.redo.push(edit);
        self.dirty = true;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(edit) = self.redo.pop() else {
            return false;
        };
        self.run(&edit, true);
        self.undo.push(edit);
        self.dirty = true;
        true
    }

    fn file(&self) -> &Path {
        Path::new(self.path.trim().trim_matches('"'))
    }

    fn read(&self, path: &Path) -> Result<EditFile, String> {
        let data = fs::read(path).map_err(|e| e.to_string())?;
        let edits: EditFile = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        self.validate_edit(&edits)?;
        Ok(edits)
    }

    pub(crate) fn validate_edit(&self, edits: &EditFile) -> Result<(), String> {
        if edits.version != 1 || edits.mesh != self.fingerprint {
            return Err("Edit file belongs to a different source mesh.".into());
        }
        if !(5.0..=90.0).contains(&edits.driver_radius) {
            return Err("Invalid Driver radius in edit file.".into());
        }
        if !valid_offsets(&edits.offsets, self.offsets.len())
            || edits.drivers.iter().any(|driver| {
                self.key_channels == 0
                    || driver.pose.len() != self.key_channels
                    || driver
                        .pose
                        .iter()
                        .any(|&q| !(0.99..=1.01).contains(&glam::Quat::from_array(q).length_squared()))
                    || !valid_offsets(&driver.offsets, self.offsets.len())
            })
        {
            return Err("Invalid vertices or Driver poses in edit file.".into());
        }
        Ok(())
    }

    pub(crate) fn project_edit(&self) -> EditFile {
        EditFile { version: 1, mesh: self.fingerprint.clone(), offsets: sparse_offsets(&self.offsets),
            drivers: self.drivers.clone(), driver_radius: self.driver_radius }
    }

    pub(crate) fn apply_project_edit(&mut self, file: EditFile) {
        self.offsets.fill(Vec3::ZERO);
        for (index, delta) in file.offsets { self.offsets[index] = Vec3::from(delta); }
        self.drivers = file.drivers;
        self.driver_radius = file.driver_radius;
        self.undo.clear();
        self.redo.clear();
        self.dirty = false;
    }

    pub fn load(&mut self) -> Result<bool, String> {
        let file = self.read(self.file())?;
        let mut offsets = vec![Vec3::ZERO; self.offsets.len()];
        for (index, delta) in file.offsets {
            offsets[index] = Vec3::from(delta);
        }
        let shape = self.differences(offsets.into_iter().enumerate());
        self.remember(Edit::Load {
            shape,
            before: (self.drivers.clone(), self.driver_radius),
            after: (file.drivers, file.driver_radius),
        });
        Ok(true)
    }

    pub fn save(&self) -> Result<(), String> {
        let path = self.file();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            return Err("Use a .ktfgeo.json file name.".into());
        }
        if path.exists() {
            self.read(path)?;
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let file = self.project_edit();
        let json = serde_json::to_vec(&file).map_err(|e| e.to_string())?;
        let temp = path.with_extension(format!("json.{}.tmp", std::process::id()));
        fs::write(&temp, json).map_err(|e| e.to_string())?;
        fs::rename(temp, path).map_err(|e| e.to_string())
    }
}

fn sparse_offsets(points: &[Vec3]) -> Vec<(usize, [f32; 3])> {
    points
        .iter()
        .enumerate()
        .filter(|(_, p)| **p != Vec3::ZERO)
        .map(|(i, p)| (i, p.to_array()))
        .collect()
}

fn valid_offsets(points: &[(usize, [f32; 3])], count: usize) -> bool {
    points
        .iter()
        .all(|&(index, offset)| index < count && Vec3::from(offset).is_finite())
        && points.windows(2).all(|pair| pair[0].0 < pair[1].0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paint_stroke_follows_surface_and_restores_the_preview_on_commit() {
        let surface = Surface::patch();
        let mut sim = Simulation::new(surface);
        let original = sim.positions.clone();
        let eye = Vec3::new(0.0, 0.0, 3.0);
        let ray = |x| (Vec3::new(x, 0.0, 0.0) - eye).normalize();
        let mut stroke =
            Stroke::new(&sim, eye, ray(-0.24), Vec3::Z, Brush::Inflate, 0.20, 0.8).unwrap();
        stroke.preview(&mut sim, eye, ray(-0.24), 0.04, &[], false);
        stroke.preview(&mut sim, eye, ray(0.24), 0.04, &[], false);
        let deltas = stroke.finish(&mut sim.positions, true);
        assert!(deltas.iter().any(|(i, _)| original[*i].x < -0.12));
        assert!(deltas.iter().any(|(i, _)| original[*i].x > 0.12));
        assert!(deltas.iter().all(|(i, _)| original[*i].length() < 0.65));
        assert_eq!(sim.positions, original);
    }

    #[test]
    fn smooth_restores_the_original_surface_under_the_brush() {
        let mut sim = Simulation::new(Surface::patch());
        let original = sim.positions.clone();
        let index = original
            .iter()
            .enumerate()
            .min_by(|a, b| {
                a.1.truncate()
                    .length_squared()
                    .total_cmp(&b.1.truncate().length_squared())
            })
            .unwrap()
            .0;
        sim.positions[index].z += 0.07;
        let eye = Vec3::Z * 3.0;
        let ray = (sim.positions[index] - eye).normalize();
        let mut stroke = Stroke::new(&sim, eye, ray, Vec3::Z, Brush::Smooth, 0.2, 1.0).unwrap();
        for _ in 0..45 {
            stroke.preview(&mut sim, eye, ray, 0.05, &original, false);
        }
        assert_eq!(sim.positions, original);
    }

    #[test]
    fn driver_blends_back_to_the_base_and_can_be_undone() {
        let mut sculpt = Sculpt::default();
        sculpt.bind(&Surface::patch(), 0, 1);
        let key = |degrees: f32| [glam::Quat::from_rotation_x(degrees.to_radians()).to_array()];
        sculpt.record_driver(key(91.0).to_vec(), &[(3, Vec3::Z * 0.08)]);
        let mut out = vec![Vec3::ZERO; sculpt.offsets.len()];
        let measure = |sculpt: &Sculpt, out: &mut [Vec3], angle| {
            blend_drivers(&sculpt.drivers, sculpt.driver_radius, &key(angle), out);
            out[3].z
        };
        assert!((measure(&sculpt, &mut out, 91.0) - 0.08).abs() < 1.0e-5);
        assert!((measure(&sculpt, &mut out, 105.0) - 0.04).abs() < 1.0e-4);
        assert_eq!(measure(&sculpt, &mut out, 0.0), 0.0);
        assert_eq!(sculpt.offsets[3], Vec3::ZERO);
        assert!(sculpt.undo());
        assert_eq!(measure(&sculpt, &mut out, 91.0), 0.0);
        assert!(sculpt.redo());
        assert!(measure(&sculpt, &mut out, 91.0) > 0.079);
    }
}
