use std::{
    collections::HashMap,
    ffi::OsString,
    num::NonZeroUsize,
    path::Path,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

use glam::{EulerRot, Mat4, Quat, Vec3};
use gltf::{
    animation::{util::ReadOutputs, Interpolation, Property},
    mesh::Mode,
};

use crate::{
    data::Surface,
    motion::{self, JointRole, MotionPose, MusclePair, ROLE_COUNT},
};
use glam::Mat3;

mod shoulder_weights;

fn rib_slide_step_ratio() -> f32 {
    #[cfg(test)]
    {
        if std::env::var_os("KAF_AUDIT_ORIGINAL_RIB_PROXY").is_some() {
            return 0.0;
        }
        if let Ok(value) = std::env::var("KAF_AUDIT_RIB_SLIDE_RATIO") {
            return value.parse().unwrap();
        }
    }
    1.15
}

#[derive(Clone, Copy)]
struct RibSlide {
    requested_axis: Vec3,
    forearm_axis: Vec3,
    resolved_axis: Vec3,
    resolved_turn: Quat,
}

mod functional_girdle;

#[derive(Clone, Copy)]
struct DirectionalPair {
    driver: usize,
    slots: [usize; 2],
    total: f32,
    base: f32,
    response: [f32; 4],
}

impl DirectionalPair {
    fn weights(self, motion: [f32; 4]) -> [f32; 2] {
        let share = self.base
            + self
                .response
                .iter()
                .zip(motion)
                .map(|(response, strength)| (response - self.base) * strength)
                .sum::<f32>();
        let arm = share.clamp(0., 1.) * self.total;
        [arm, self.total - arm]
    }
}

struct ShoulderMotion {
    joint: usize,
    axis: Vec3,
    inverse_length: f32,
    mix: [f32; 4],
}

fn directional_motion(
    rotation: Quat,
    translation: Vec3,
    axis: Vec3,
    inverse_length: f32,
) -> [f32; 4] {
    // KTF-DOC KTF-037: For q = swing * twist, projecting q.xyz onto the
    // twist axis gives sin(twist/2) * cos(swing/2). The other squared
    // components give sin(swing/2)^2. The weighted twist signal vanishes
    // at a perpendicular half turn, where the decomposition is ambiguous.
    let along = rotation.xyz().dot(axis);
    let translation_along = translation.dot(axis);
    let mut mix = [
        along * along,
        (rotation.xyz() - along * axis).length_squared(),
        (translation_along * inverse_length).powi(2),
        ((translation - translation_along * axis).length() * inverse_length).powi(2),
    ];
    let sum = mix.iter().sum::<f32>();
    for weight in &mut mix {
        *weight /= sum + 0.045;
    }
    mix
}

#[derive(Clone, Copy)]
struct Transform {
    translation: Vec3,
    rotation: Quat,
    scale: Vec3,
}

impl Transform {
    fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

struct Node {
    name: String,
    parent: Option<usize>,
    rest: Transform,
    weights: Vec<f32>,
}

#[derive(Clone, Copy)]
struct JointTransform {
    matrix: Mat4,
    dual: Option<(Quat, Quat, f32)>,
    follows_authored_arc: bool,
}

impl JointTransform {
    fn new(matrix: Mat4) -> Self {
        let axes = Mat3::from_mat4(matrix);
        let scale = axes.x_axis.length();
        let dual = if scale > 1e-8 {
            let rotation = axes * scale.recip();
            let orthogonality = rotation.transpose() * rotation;
            let error = (orthogonality - Mat3::IDENTITY)
                .to_cols_array()
                .into_iter()
                .map(f32::abs)
                .fold(0.0, f32::max);
            if error < 2e-4 && rotation.determinant() > 0.0 {
                let q = Quat::from_mat3(&rotation).normalize();
                let t = matrix.w_axis.truncate();
                Some((q, Quat::from_xyzw(t.x, t.y, t.z, 0.0) * q * 0.5, scale))
            } else {
                None
            }
        } else {
            None
        };
        Self { matrix, dual, follows_authored_arc: false }
    }

    fn follow_authored_arc(&mut self, rotation: Quat) {
        if let Some((real, dual, _)) = &mut self.dual {
            if real.dot(rotation) < 0. {
                *real = -*real;
                *dual = -*dual;
            }
            self.follows_authored_arc = true;
        }
    }
}

#[cfg(test)]
fn skin_transform(
    palette: &[JointTransform],
    weights: &[(usize, f32)],
    preserve_volume: bool,
) -> Mat4 {
    blend_skin(palette, weights, preserve_volume, None, false)
}

fn blend_skin(
    palette: &[JointTransform],
    weights: &[(usize, f32)],
    preserve_volume: bool,
    override_pair: Option<([usize; 2], [f32; 2])>,
    continuous_half_turn: bool,
) -> Mat4 {
    if let [(joint, _)] = *weights {
        return palette[joint].matrix;
    }
    let linear = || {
        weights.iter().fold(Mat4::ZERO, |sum, &(joint, weight)| {
            sum + palette[joint].matrix * weight_of_joint(override_pair, joint, weight)
        })
    };
    if let Some(&(joint, _)) = weights.iter().max_by(|a, b| a.1.total_cmp(&b.1)).filter(|_| preserve_volume) {
        // Align quaternion hemispheres before averaging rotations and their dual parts.
        let follows_authored_arc = palette[joint].follows_authored_arc;
        if let Some((anchor, _, _)) = palette[joint].dual {
            let mut real = Quat::from_array([0.0; 4]);
            let mut dual = real;
            let mut scale = 0.0;
            let mut all_rigid = true;
            let mut agreement: f32 = 1.;
            for &(joint, weight) in weights {
                let weight = weight_of_joint(override_pair, joint, weight);
                let Some((r, d, s)) = palette[joint].dual else {
                    all_rigid = false;
                    break;
                };
                let dot = r.dot(anchor);
                if continuous_half_turn {
                    agreement = agreement.min(dot.abs());
                }
                let signed = if !follows_authored_arc && dot < 0.0 { -weight } else { weight };
                real = real + r * signed;
                dual = dual + d * signed;
                scale += s * weight;
            }
            let length = real.length();
            if all_rigid && length > 1e-6 {
                let rotation = real * length.recip();
                let translation = (dual * (2.0 / length) * rotation.conjugate()).xyz();
                let transform = Mat4::from_scale_rotation_translation(
                    Vec3::splat(scale),
                    rotation,
                    translation,
                );
                if follows_authored_arc && length < 0.22 {
                    // KTF-RISK KTF-042: an authored full turn can cancel the
                    // real part. Shift the fallback to the cancellation region.
                    let t = ((length - 0.06) / 0.16).clamp(0., 1.);
                    let dq = t * t * (3. - 2. * t);
                    return linear() * (1. - dq) + transform * dq;
                }
                if !follows_authored_arc && continuous_half_turn && agreement < 0.16 {
                    // KTF-BUG KTF-038: the two shortest DQS arcs disagree near
                    // a relative half-turn. Blend toward the common LBS limit
                    // around the cut. This can shrink the joint under stress.
                    let t = agreement / 0.16;
                    let dq = t * t * (3. - 2. * t);
                    return linear() * (1. - dq) + transform * dq;
                }
                return transform;
            }
        }
    }
    linear()
}

fn weight_of_joint(pair: Option<([usize; 2], [f32; 2])>, joint: usize, base: f32) -> f32 {
    match pair {
        Some(([a, _], [x, _])) if joint == a => x,
        Some(([_, b], [_, y])) if joint == b => y,
        _ => base,
    }
}

struct Skin {
    joints: Vec<usize>,
    inverse_bind: Vec<Mat4>,
}

struct AuthoredArcs {
    frames: Vec<Quat>,
    bind_rotations: Vec<Vec<Option<Quat>>>,
    manual_lift: Option<Vec<Option<Quat>>>,
}

impl AuthoredArcs {
    fn new(nodes: &[Node], order: &[usize], skins: &[Skin]) -> Self {
        let mut frames = vec![Quat::IDENTITY; nodes.len()];
        let mut worlds = vec![Mat4::IDENTITY; nodes.len()];
        for &id in order {
            let node = &nodes[id];
            let parent = node.parent;
            frames[id] = parent.map_or(Quat::IDENTITY, |p| frames[p]) * node.rest.rotation.normalize();
            worlds[id] = parent.map_or(Mat4::IDENTITY, |p| worlds[p]) * node.rest.matrix();
        }
        let bind_rotations = skins.iter().map(|skin| {
            let mut reference = None;
            skin.joints.iter().zip(&skin.inverse_bind).map(|(&joint, &inverse)| {
                let (q, _, _) = JointTransform::new(worlds[joint] * inverse).dual?;
                let anchor = *reference.get_or_insert(q);
                let q = if q.dot(anchor) < 0. { -q } else { q };
                Some(frames[joint].normalize().conjugate() * q)
            }).collect()
        }).collect();
        let manual_lift = std::env::var("KAF_MANUAL_TWIST_HISTORY").is_ok_and(|flag| flag == "1")
            .then(|| vec![None; nodes.len()]);
        Self { frames, bind_rotations, manual_lift }
    }

    fn observe(&mut self, joint: usize, current: Quat) -> Quat {
        self.manual_lift.as_mut().map_or(current, |states| Self::lift(&mut states[joint], current))
    }

    fn lift(state: &mut Option<Quat>, current: Quat) -> Quat {
        // KTF-DOC KTF-045: quaternion sign is state of a continuous gesture.
        // A direct seek must clear that state before the first evaluation.
        let continuous = if state.is_some_and(|previous| previous.dot(current) < 0.) {
            -current
        } else {
            current
        };
        *state = Some(continuous);
        continuous
    }
}

struct Vertex {
    rest: Vec3,
    weights: Box<[(usize, f32)]>,
    adjusted_weights: Option<Box<[(usize, f32)]>>,
    directional: Option<NonZeroUsize>,
    morphs: Box<[Vec3]>,
}

impl Vertex {
    fn skin_weights(&self) -> &[(usize, f32)] {
        self.adjusted_weights.as_deref().unwrap_or(&self.weights)
    }
}

struct Mesh {
    node: usize,
    skin: Option<usize>,
    vertices: Vec<Vertex>,
}

struct Track {
    node: usize,
    property: Property,
    interpolation: Interpolation,
    width: usize,
    times: Vec<f32>,
    values: Vec<f32>,
}

impl Track {
    fn sample(&self, time: f32, out: &mut [f32]) {
        let stride = if self.interpolation == Interpolation::CubicSpline {
            3
        } else {
            1
        };
        let next = self.times.partition_point(|&key| key <= time);
        let a = next.saturating_sub(1);
        let b = next.min(self.times.len() - 1);
        let value_offset = if stride == 3 { 1 } else { 0 };
        let key = |frame: usize, part: usize| {
            let index = (frame * stride + part) * self.width;
            &self.values[index..index + self.width]
        };
        let first = key(a, value_offset);
        if a == b || self.interpolation == Interpolation::Step {
            out.copy_from_slice(first);
            return;
        }
        let second = key(b, value_offset);
        let duration = self.times[b] - self.times[a];
        let t = (time - self.times[a]) / duration;
        if stride == 3 {
            let exit = key(a, 2);
            let entry = key(b, 0);
            let tt = t * t;
            let ttt = tt * t;
            for i in 0..self.width {
                out[i] = (2.0 * ttt - 3.0 * tt + 1.0) * first[i]
                    + (ttt - 2.0 * tt + t) * duration * exit[i]
                    + (-2.0 * ttt + 3.0 * tt) * second[i]
                    + (ttt - tt) * duration * entry[i];
            }
        } else if self.property == Property::Rotation {
            let q = |key: &[f32]| Quat::from_array(key.try_into().unwrap()).normalize();
            out.copy_from_slice(&q(first).slerp(q(second), t).to_array());
        } else {
            for i in 0..self.width {
                out[i] = first[i] + (second[i] - first[i]) * t;
            }
        }
    }
}

pub struct Clip {
    pub name: String,
    pub duration: f32,
    tracks: Vec<Track>,
}

pub struct ImportedMaterial {
    pub base: [f32; 4],
    pub pbr: [f32; 4],
    pub emissive: [f32; 3],
    pub occlusion: f32,
    pub textures: [Option<usize>; 5],
}

pub struct ImportedAppearance {
    pub materials: Vec<ImportedMaterial>,
    pub images: Vec<Option<image::RgbaImage>>,
    pub face_material: Vec<Option<usize>>,
    pub face_uv: Vec<[[f32; 2]; 3]>,
    pub warnings: Vec<String>,
    pub reference_normal: bool,
    pub author_faces: Vec<Box<[usize]>>,
}

fn read_materials(
    document: &gltf::Document,
    folder: Option<&Path>,
    buffers: &[gltf::buffer::Data],
) -> ImportedAppearance {
    let mut warnings = Vec::new();
    let images = document
        .images()
        .map(|source| {
            let index = source.index();
            let loaded = gltf::image::Data::from_source(source.source(), folder, buffers)
                .ok()
                .and_then(rgba_image);
            if loaded.is_none() {
                warnings.push(format!("Image {} could not be decoded.", index + 1));
            }
            loaded
        })
        .collect();
    let mut materials = Vec::new();
    for material in document.materials() {
        let pbr = material.pbr_metallic_roughness();
        let normal = material.normal_texture();
        let occlusion = material.occlusion_texture();
        let textures = [
            pbr.base_color_texture()
                .map(|t| (t.texture().source().index(), t.tex_coord())),
            normal
                .as_ref()
                .map(|t| (t.texture().source().index(), t.tex_coord())),
            pbr.metallic_roughness_texture()
                .map(|t| (t.texture().source().index(), t.tex_coord())),
            occlusion
                .as_ref()
                .map(|t| (t.texture().source().index(), t.tex_coord())),
            material
                .emissive_texture()
                .map(|t| (t.texture().source().index(), t.tex_coord())),
        ]
        .map(|slot| {
            slot.and_then(|(id, uv)| {
                if uv == 0 {
                    Some(id)
                } else {
                    if !warnings
                        .iter()
                        .any(|s| s == "Only TEXCOORD_0 material textures are shown.")
                    {
                        warnings.push("Only TEXCOORD_0 material textures are shown.".into());
                    }
                    None
                }
            })
        });
        if material.alpha_mode() == gltf::material::AlphaMode::Blend
            && !warnings
                .iter()
                .any(|s| s == "Blended transparency is previewed as opaque.")
        {
            warnings.push("Blended transparency is previewed as opaque.".into());
        }
        materials.push(ImportedMaterial {
            base: pbr.base_color_factor(),
            pbr: [
                pbr.roughness_factor(),
                pbr.metallic_factor(),
                normal.as_ref().map_or(1.0, |t| t.scale()),
                if material.alpha_mode() == gltf::material::AlphaMode::Mask {
                    material.alpha_cutoff().unwrap_or(0.5)
                } else {
                    -1.0
                },
            ],
            emissive: material.emissive_factor(),
            occlusion: occlusion.map_or(0.0, |t| t.strength()),
            textures,
        });
    }
    let standard = [
        "KHR_materials_unlit",
        "KHR_texture_transform",
        "KHR_materials_clearcoat",
        "KHR_materials_sheen",
        "KHR_materials_transmission",
        "KHR_materials_ior",
        "KHR_materials_specular",
        "KHR_materials_emissive_strength",
    ];
    for ext in document
        .extensions_used()
        .filter(|ext| standard.contains(ext))
    {
        warnings.push(format!("{ext} uses the standard PBR fallback."));
    }
    ImportedAppearance {
        materials,
        images,
        face_material: Vec::new(),
        face_uv: Vec::new(),
        warnings,
        reference_normal: false,
        author_faces: Vec::new(),
    }
}

fn matches_reference_uv(appearance: &ImportedAppearance) -> bool {
    if !(45_000..=46_000).contains(&appearance.face_uv.len())
        || appearance.materials.iter().any(|m| m.textures[1].is_some())
    {
        return false;
    }
    let key = |uv: [f32; 2]| uv.map(|x| (x * 10_000.0).round() as i32);
    let reference: std::collections::HashSet<_> = include_bytes!("../assets/body.ktfuv")
        .chunks_exact(8)
        .map(|corner| {
            key([
                f32::from_le_bytes(corner[..4].try_into().unwrap()),
                f32::from_le_bytes(corner[4..].try_into().unwrap()),
            ])
        })
        .collect();
    let corners = appearance.face_uv.iter().flatten();
    let unmatched = corners
        .clone()
        .filter(|&&uv| !reference.contains(&key(uv)))
        .count();
    unmatched * 400 < appearance.face_uv.len() * 3
}

fn rgba_image(data: gltf::image::Data) -> Option<image::RgbaImage> {
    use gltf::image::Format::*;
    let (channels, bytes) = match data.format {
        R8 => (1, 1),
        R8G8 => (2, 1),
        R8G8B8 => (3, 1),
        R8G8B8A8 => (4, 1),
        R16 => (1, 2),
        R16G16 => (2, 2),
        R16G16B16 => (3, 2),
        R16G16B16A16 => (4, 2),
        R32G32B32FLOAT => (3, 4),
        R32G32B32A32FLOAT => (4, 4),
    };
    let mut rgba = Vec::new();
    for pixel in data.pixels.chunks_exact(channels * bytes) {
        let value = |i: usize| {
            let a = i * bytes;
            match bytes {
                1 => pixel[a],
                2 => (u16::from_ne_bytes(pixel[a..a + 2].try_into().unwrap()) >> 8) as u8,
                _ => (f32::from_ne_bytes(pixel[a..a + 4].try_into().unwrap()).clamp(0.0, 1.0)
                    * 255.0)
                    .round() as u8,
            }
        };
        let rgb = if channels < 3 {
            [value(0); 3]
        } else {
            [value(0), value(1), value(2)]
        };
        rgba.extend(rgb);
        rgba.push(match channels {
            2 => value(1),
            4 => value(3),
            _ => 255,
        });
    }
    image::RgbaImage::from_raw(data.width, data.height, rgba)
}

pub struct ImportedRig {
    pub name: String,
    pub joint_ids: Vec<usize>,
    pub clips: Vec<Clip>,
    pub skin_count: usize,
    pub appearance: ImportedAppearance,
    pub world_units_per_ktf_unit: f32,
    nodes: Vec<Node>,
    order: Vec<usize>,
    skins: Vec<Skin>,
    meshes: Vec<Mesh>,
    center: Vec3,
    local: Vec<Transform>,
    worlds: Vec<Mat4>,
    weights: Vec<Vec<f32>>,
    pose_scratch: Vec<f32>,
    palettes: Vec<Vec<JointTransform>>,
    authored_arcs: Option<AuthoredArcs>,
    functional_girdle: Option<functional_girdle::FunctionalGirdle>,
    pub(crate) bone_profiles: crate::geometric_bones::Profiles,
    pub(crate) bone_profile_path: Option<std::path::PathBuf>,
    shoulder_weights_ms: Option<f64>,
    calibrated_shoulder_patch: bool,
    left_chest_patch: Vec<shoulder_weights::ChestTransitionVertex>,
    left_chest_mix: f32,
    rib_slide: Option<RibSlide>,
    shoulder_motion: Vec<ShoulderMotion>,
    directional_pairs: Vec<DirectionalPair>,
    pub preserve_volume: bool,
    continuous_half_turn: bool,
    sculpt_offsets: Vec<Vec3>,
    drivers: Vec<crate::sculpt::Driver>,
    driver_radius: f32,
    pub driver_normals: Vec<Vec3>,
    pose_rotations: Vec<Quat>,
    pub(crate) manual_translation_mm: Vec<Vec3>,
    pub(crate) shoulder_assist_enabled: bool,
    evaluated_translation: Vec<Vec3>,
    evaluated_weight_adjustments: Vec<Option<(usize, usize, f32)>>,
    joint_parents: Vec<Option<usize>>,
}

pub struct Retarget {
    pub joints: [Option<usize>; ROLE_COUNT],
    pub flip_forward: bool,
    basis: Quat,
    rest_rotations: Vec<Quat>,
    rest_points: Vec<Vec3>,
    height: f32,
    arm_alignment: [Quat; 2],
}

impl Retarget {
    pub(crate) fn rest_rotation(&self, joint: usize) -> Quat {
        self.rest_rotations[joint]
    }

    pub fn set_joint(&mut self, role: JointRole, joint: Option<usize>) {
        if joint.is_some() {
            for slot in &mut self.joints {
                if *slot == joint {
                    *slot = None;
                }
            }
        }
        self.joints[role as usize] = joint;
        self.update_basis();
    }

    pub fn update_basis(&mut self) {
        use JointRole::*;
        let at = |role| self.joints[role as usize].map(|id| self.rest_points[id]);
        let shoulder_center = at(LeftUpperArm)
            .zip(at(RightUpperArm))
            .map(|(a, b)| (a + b) * 0.5);
        let leg_center = at(LeftThigh)
            .zip(at(RightThigh))
            .map(|(a, b)| (a + b) * 0.5);
        let up = shoulder_center
            .zip(leg_center)
            .or_else(|| at(Spine).zip(at(Hips)).map(|(s, h)| (s, h)))
            .map_or(Vec3::Y, |(s, h)| s - h)
            .normalize_or(Vec3::Y);
        let left = at(LeftThigh)
            .zip(at(RightThigh))
            .or_else(|| at(LeftUpperArm).zip(at(RightUpperArm)))
            .map_or(Vec3::X, |(l, r)| l - r);
        let mut x = (left - up * left.dot(up)).normalize_or(up.any_orthonormal_vector());
        if self.flip_forward {
            x = -x;
        }
        self.basis = Quat::from_mat3(&Mat3::from_cols(x, up, x.cross(up))).normalize();
        for (index, (sign, upper, lower)) in [
            (1.0, LeftUpperArm, LeftForearm),
            (-1.0, RightUpperArm, RightForearm),
        ]
        .into_iter()
        .enumerate()
        {
            self.arm_alignment[index] =
                at(upper).zip(at(lower)).map_or(Quat::IDENTITY, |(a, b)| {
                    let sign = if self.flip_forward { -sign } else { sign };
                    let v = (self.basis.conjugate() * (b - a)).normalize_or(Vec3::X * sign);
                    Quat::from_rotation_arc(v, Vec3::X * sign)
                });
        }
    }
}

impl ImportedRig {
    pub(crate) fn reset_rib_slide(&mut self) {
        self.rib_slide = None;
    }

    pub(crate) fn clear_manual_arc_history(&mut self) {
        self.reset_rib_slide();
        if let Some(history) = self.authored_arcs.as_mut().and_then(|arcs| arcs.manual_lift.as_mut()) {
            history.fill(None);
        }
    }

    pub fn motion_sample() -> Result<(Self, Surface), String> {
        let file = gltf::Gltf::from_slice(include_bytes!("../assets/motion-sample.glb"))
            .map_err(|error| error.to_string())?;
        let (mut rig, surface) = Self::load_document(file, None, "KTF motion sample".into())?;
        rig.rebuild_functional_girdle(&surface)?;
        Ok((rig, surface))
    }

    pub fn load(path: &Path) -> Result<(Self, Surface), String> {
        let filename = path
            .file_name()
            .ok_or("Choose a .glb, .gltf or .fbx file.")?
            .to_string_lossy()
            .into_owned();
        let (mut rig, surface) = match path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("glb" | "gltf") => Self::load_gltf(path, filename),
            Some("fbx") => {
                let path = path.canonicalize().map_err(|e| e.to_string())?;
                with_converted_fbx(&path, |converted| Self::load_gltf(converted, filename))
            }
            _ => Err("Supported formats: .glb, .gltf, .fbx".into()),
        }?;
        rig.bone_profiles = crate::geometric_bones::read_for_model(path)?;
        rig.bone_profile_path = Some(crate::geometric_bones::sidecar(path));
        rig.rebuild_functional_girdle(&surface)?;
        Ok((rig, surface))
    }

    fn load_gltf(path: &Path, name: String) -> Result<(Self, Surface), String> {
        let file = gltf::Gltf::open(path).map_err(|e| format!("Could not read model: {e}"))?;
        Self::load_document(file, path.parent(), name)
    }

    fn load_document(
        file: gltf::Gltf,
        folder: Option<&Path>,
        name: String,
    ) -> Result<(Self, Surface), String> {
        let document = file.document;
        if let Some(extension) = document.extensions_required().next() {
            return Err(format!(
                "Required glTF extension is unsupported: {extension}"
            ));
        }
        let data = gltf::import_buffers(&document, folder, file.blob)
            .map_err(|e| format!("Could not read geometry buffers: {e}"))?;
        let buffer = |buf: gltf::Buffer<'_>| data.get(buf.index()).map(|bytes| bytes.0.as_slice());

        let mut nodes: Vec<_> = document
            .nodes()
            .map(|node| {
                let (t, r, s) = node.transform().decomposed();
                let weights = node
                    .weights()
                    .or_else(|| node.mesh().and_then(|mesh| mesh.weights()))
                    .map(<[f32]>::to_vec)
                    .unwrap_or_else(|| {
                        let count = node
                            .mesh()
                            .and_then(|m| m.primitives().next())
                            .map_or(0, |p| p.morph_targets().count());
                        vec![0.0; count]
                    });
                Node {
                    name: node
                        .name()
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("Node {}", node.index())),
                    parent: None,
                    weights,
                    rest: Transform {
                        translation: t.into(),
                        rotation: Quat::from_array(r).normalize(),
                        scale: s.into(),
                    },
                }
            })
            .collect();
        for node in document.nodes() {
            for child in node.children() {
                if nodes[child.index()].parent.replace(node.index()).is_some() {
                    return Err("The node hierarchy has a node with more than one parent.".into());
                }
            }
        }

        let mut order = Vec::with_capacity(nodes.len());
        let mut stack: Vec<_> = document
            .nodes()
            .filter(|n| nodes[n.index()].parent.is_none())
            .collect();
        while let Some(node) = stack.pop() {
            order.push(node.index());
            stack.extend(node.children());
        }
        if order.len() != nodes.len() {
            return Err("The model's node hierarchy has a cycle.".into());
        }

        let scene = document
            .default_scene()
            .or_else(|| document.scenes().next())
            .ok_or("The model has no scene.")?;
        let mut included = vec![false; nodes.len()];
        stack.extend(scene.nodes());
        while let Some(node) = stack.pop() {
            if std::mem::replace(&mut included[node.index()], true) {
                continue;
            }
            stack.extend(node.children());
        }

        let skins = document
            .skins()
            .map(|skin| {
                let joints: Vec<_> = skin.joints().map(|node| node.index()).collect();
                let inverse_bind: Vec<_> = skin
                    .reader(buffer)
                    .read_inverse_bind_matrices()
                    .map(|values| values.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                    .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
                if inverse_bind.len() != joints.len() {
                    return Err("A skin has inconsistent inverse bind matrices.");
                }
                Ok(Skin {
                    joints,
                    inverse_bind,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut appearance = read_materials(&document, folder, &data);
        let mut meshes = Vec::new();
        let mut faces = Vec::new();
        let mut vertex_count = 0;
        let mut used_skins = vec![false; skins.len()];
        for node in document.nodes().filter(|n| included[n.index()]) {
            let Some(mesh) = node.mesh() else { continue };
            let skin = node.skin().map(|skin| skin.index());
            let mut local_vertices = Vec::new();
            let mut weld = HashMap::<Vec<u32>, usize>::new();
            for primitive in mesh.primitives() {
                let mode = primitive.mode();
                if !matches!(
                    mode,
                    Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
                ) {
                    continue;
                }
                let reader = primitive.reader(buffer);
                let positions: Vec<Vec3> = reader
                    .read_positions()
                    .ok_or("A mesh has no positions.")?
                    .map(Vec3::from_array)
                    .collect();
                if positions.iter().any(|p| !p.is_finite()) {
                    return Err("The mesh contains invalid positions.".into());
                }

                let mut weights = vec![Vec::new(); positions.len()];
                if let Some(skin_id) = skin {
                    let mut set = 0;
                    while let Some(indices) = reader.read_joints(set) {
                        let values = reader
                            .read_weights(set)
                            .ok_or("A joint attribute has no matching weights.")?;
                        if indices.clone().into_u16().count() != positions.len()
                            || values.clone().into_f32().count() != positions.len()
                        {
                            return Err(
                                "A skin attribute does not match the mesh vertex count.".into()
                            );
                        }
                        for (assigned, (joints, values)) in weights
                            .iter_mut()
                            .zip(indices.into_u16().zip(values.into_f32()))
                        {
                            for (j, weight) in joints.into_iter().zip(values) {
                                if !weight.is_finite() || weight < 0.0 {
                                    return Err("The mesh has invalid joint weights.".into());
                                }
                                if weight > 0.0 {
                                    let j = j as usize;
                                    if j >= skins[skin_id].joints.len() {
                                        return Err(
                                            "A joint weight references a joint outside its skin."
                                                .into(),
                                        );
                                    }
                                    if let Some((_, total)) =
                                        assigned.iter_mut().find(|(id, _)| *id == j)
                                    {
                                        *total += weight;
                                    } else {
                                        assigned.push((j, weight));
                                    }
                                }
                            }
                        }
                        set += 1;
                    }
                    if set == 0 {
                        return Err("A skinned mesh is missing JOINTS_0 / WEIGHTS_0.".into());
                    }
                    used_skins[skin_id] = true;
                }

                let morphs: Vec<Option<Vec<Vec3>>> = reader
                    .read_morph_targets()
                    .map(|(positions, _, _)| {
                        positions.map(|positions| positions.map(Vec3::from_array).collect())
                    })
                    .collect();
                if morphs.len() != nodes[node.index()].weights.len()
                    || morphs
                        .iter()
                        .flatten()
                        .any(|m| m.len() != positions.len() || m.iter().any(|p| !p.is_finite()))
                {
                    return Err("A mesh has invalid morph target data.".into());
                }

                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|it| it.into_u32().collect())
                    .unwrap_or_else(|| (0..positions.len() as u32).collect());
                let mut remap = Vec::with_capacity(positions.len());
                for (i, (rest, mut weights)) in positions.into_iter().zip(weights).enumerate() {
                    let sum: f32 = weights.iter().map(|&(_, w)| w).sum();
                    if sum > 0.0 {
                        for (_, weight) in &mut weights {
                            *weight /= sum;
                        }
                    }
                    weights.sort_unstable_by_key(|&(j, _)| j);
                    let morphs: Vec<_> = morphs
                        .iter()
                        .map(|m| m.as_ref().map_or(Vec3::ZERO, |m| m[i]))
                        .collect();
                    // UV and normal seams can duplicate vertices. Only weld if pose and morphs also match.
                    let mut key = Vec::with_capacity(4 + weights.len() * 2 + morphs.len() * 3);
                    key.extend(rest.to_array().map(canonical_bits));
                    key.push(weights.len() as u32);
                    for &(j, w) in &weights {
                        key.extend([j as u32, canonical_bits(w)]);
                    }
                    for morph in &morphs {
                        key.extend(morph.to_array().map(canonical_bits));
                    }
                    let index = *weld.entry(key).or_insert_with(|| {
                        let index = local_vertices.len();
                        local_vertices.push(Vertex {
                            rest,
                            weights: weights.into_boxed_slice(),
                            adjusted_weights: None,
                            directional: None,
                            morphs: morphs.into_boxed_slice(),
                        });
                        index
                    });
                    remap.push(vertex_count + index);
                }
                let uv: Option<Vec<_>> =
                    reader.read_tex_coords(0).map(|uv| uv.into_f32().collect());
                if uv.as_ref().is_some_and(|uv| {
                    uv.len() != remap.len() || uv.iter().flatten().any(|v| !v.is_finite())
                }) {
                    return Err("The mesh has invalid TEXCOORD_0 data.".into());
                }
                if matches!(name.as_str(), "level0.glb" | "level1.glb")
                    && folder.is_some_and(|p| p.ends_with("quad-levels"))
                {
                    let tags: Vec<_> = reader
                        .read_tex_coords(1)
                        .ok_or("Missing polygon topology")?
                        .into_f32()
                        .collect();
                    let mut loops = std::collections::BTreeMap::<
                        usize,
                        std::collections::BTreeMap<usize, usize>,
                    >::new();
                    for (&index, tag) in remap.iter().zip(&tags) {
                        let corner = (1.0 - tag[1]).round();
                        if !(0.0..=16.0).contains(&corner) || tag[0] < 1.0 {
                            return Err("Invalid polygon UV metadata".into());
                        }
                        let slot = loops.entry(tag[0] as usize).or_default();
                        if slot
                            .insert(corner as usize, index)
                            .is_some_and(|old| old != index)
                        {
                            return Err("Conflicting polygon corner".into());
                        }
                    }
                    for poly in loops.into_values() {
                        if poly.len() < 3 || poly.keys().copied().ne(0..poly.len()) {
                            return Err("Incomplete polygon".into());
                        }
                        appearance.author_faces.push(poly.into_values().collect());
                    }
                }
                append_faces(mode, &indices, &remap, &mut faces, |triangle| {
                    appearance
                        .face_uv
                        .push(triangle.map(|i| uv.as_ref().map_or([0.0; 2], |uv| uv[i as usize])));
                    appearance.face_material.push(primitive.material().index());
                })?;
            }
            vertex_count += local_vertices.len();
            if !local_vertices.is_empty() {
                meshes.push(Mesh {
                    node: node.index(),
                    skin,
                    vertices: local_vertices,
                });
            }
        }
        if faces.is_empty() {
            return Err("The scene has no supported triangle surfaces.".into());
        }
        appearance.reference_normal = matches_reference_uv(&appearance);
        let skin_count = used_skins.iter().filter(|&&used| used).count();
        let mut is_joint = vec![false; nodes.len()];
        for (skin, active) in skins.iter().zip(used_skins) {
            if active {
                for &joint in &skin.joints {
                    is_joint[joint] = true;
                }
            }
        }
        let joint_ids: Vec<_> = order.iter().copied().filter(|&id| is_joint[id]).collect();
        let joint_parents = joint_ids
            .iter()
            .map(|&id| {
                let mut parent = nodes[id].parent;
                while let Some(p) = parent {
                    if is_joint[p] {
                        break;
                    }
                    parent = nodes[p].parent;
                }
                parent
            })
            .collect();

        let mut clips = Vec::new();
        for animation in document.animations() {
            let mut tracks = Vec::new();
            let mut duration = 0.0_f32;
            for channel in animation.channels() {
                let target = channel.target();
                let reader = channel.reader(buffer);
                let times: Vec<_> = reader
                    .read_inputs()
                    .ok_or("Animation has no key times.")?
                    .collect();
                if times.is_empty()
                    || times[0] < 0.0
                    || times.iter().any(|t| !t.is_finite())
                    || times.windows(2).any(|p| p[0] >= p[1])
                {
                    return Err(
                        "Animation key times must be finite and strictly increasing.".into(),
                    );
                }
                let node = target.node().index();
                let (width, values): (usize, Vec<f32>) =
                    match reader.read_outputs().ok_or("Animation has no samples.")? {
                        ReadOutputs::Translations(v) | ReadOutputs::Scales(v) => {
                            (3, v.flatten().collect())
                        }
                        ReadOutputs::Rotations(v) => (4, v.into_f32().flatten().collect()),
                        ReadOutputs::MorphTargetWeights(v) => {
                            (nodes[node].weights.len(), v.into_f32().collect())
                        }
                    };
                let interpolation = channel.sampler().interpolation();
                let stride = if interpolation == Interpolation::CubicSpline {
                    3
                } else {
                    1
                };
                if width == 0
                    || values.len() != times.len() * width * stride
                    || values.iter().any(|p| !p.is_finite())
                {
                    return Err("Animation samples do not match their keys.".into());
                }
                if target.property() == Property::Rotation
                    && values.chunks_exact(4 * stride).any(|frame| {
                        let i = if stride == 3 { 4 } else { 0 };
                        frame[i..i + 4].iter().map(|x| x * x).sum::<f32>() < 1.0e-10
                    })
                {
                    return Err("Animation has a zero rotation quaternion.".into());
                }
                duration = duration.max(*times.last().unwrap());
                tracks.push(Track {
                    node,
                    property: target.property(),
                    interpolation,
                    width,
                    times,
                    values,
                });
            }
            if !tracks.is_empty() {
                let name = animation
                    .name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("Animation {}", animation.index() + 1));
                clips.push(Clip {
                    name,
                    duration,
                    tracks,
                });
            }
        }

        let local: Vec<_> = nodes.iter().map(|n| n.rest).collect();
        let worlds = vec![Mat4::IDENTITY; nodes.len()];
        let weights = nodes.iter().map(|n| n.weights.clone()).collect();
        let palettes = skins
            .iter()
            .map(|skin| vec![JointTransform::new(Mat4::IDENTITY); skin.joints.len()])
            .collect();
        let authored_arcs = std::env::var("KAF_AUTHORED_DQS_ARC").is_ok_and(|value| value == "1")
            .then(|| AuthoredArcs::new(&nodes, &order, &skins));
        let mut rig = Self {
            name,
            joint_ids,
            clips,
            skin_count,
            appearance,
            world_units_per_ktf_unit: 1.0,
            nodes,
            order,
            skins,
            meshes,
            center: Vec3::ZERO,
            local,
            worlds,
            weights,
            pose_scratch: Vec::new(),
            palettes,
            authored_arcs,
            functional_girdle: None,
            bone_profiles: Default::default(),
            manual_translation_mm: Vec::new(),
            shoulder_assist_enabled: true,
            evaluated_translation: Vec::new(),
            evaluated_weight_adjustments: Vec::new(),
            bone_profile_path: None,
            shoulder_weights_ms: None,
            calibrated_shoulder_patch: false,
            left_chest_patch: Vec::new(),
            left_chest_mix: 0.0,
            rib_slide: None,
            shoulder_motion: Vec::new(),
            directional_pairs: Vec::new(),
            preserve_volume: false,
            continuous_half_turn: std::env::var("KTF_SKINNING_CONTINUOUS_DQS")
                .is_ok_and(|value| value == "1"),
            sculpt_offsets: Vec::new(),
            drivers: Vec::new(),
            driver_radius: 28.0,
            driver_normals: Vec::new(),
            pose_rotations: vec![],
            joint_parents,
        };
        let mut rest = rig.evaluate(None, 0.0, &[]);
        rig.preserve_volume = true;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &point in &rest {
            if !point.is_finite() {
                return Err("Invalid bind pose coordinates.".into());
            }
            lo = lo.min(point);
            hi = hi.max(point);
        }
        let extent = (hi - lo).max_element();
        if !extent.is_finite() || extent < 1.0e-12 {
            return Err("The model's bind pose has no visible extent.".into());
        }
        rig.center = lo + (hi - lo) * 0.5;
        rig.world_units_per_ktf_unit = extent / 4.3;
        for p in &mut rest {
            *p = rig.normalize_point(*p);
        }
        let surface = Surface {
            rest,
            quads: Vec::new(),
            body_faces: faces,
        };
        rig.calibrated_shoulder_patch = rig.sculpt_signature() == shoulder_weights::CAPTURED_RIG_SIGNATURE;
        let directional = std::env::var("KTF_SKINNING_DIRECTIONAL").is_ok_and(|mode| mode == "1");
        if directional || std::env::var("KTF_SKINNING_WEIGHTS").is_ok_and(|mode| mode == "1") {
            let start = std::time::Instant::now();
            rig.adjust_shoulder_weights(&surface, directional);
            rig.shoulder_weights_ms = Some(start.elapsed().as_secs_f64() * 1000.);
        } else if rig.calibrated_shoulder_patch {
            let neighbors = shoulder_weights::graph(&surface);
            rig.smooth_captured_shoulder_patch(&neighbors);
            rig.prepare_captured_left_chest_transition(&neighbors);
        }
        Ok((rig, surface))
    }

    fn adjust_shoulder_weights(&mut self, surface: &Surface, directional: bool) {
        use JointRole::*;
        let map = self.retarget();
        let links = shoulder_weights::graph(surface);
        for (arm, forearm) in [(LeftUpperArm, LeftForearm), (RightUpperArm, RightForearm)] {
            let (Some(arm), Some(elbow)) = (map.joints[arm as usize], map.joints[forearm as usize])
            else {
                continue;
            };
            let Some(clavicle) = self.nodes[arm].parent else {
                continue;
            };
            if !["shoulder", "collar", "clav"].iter().any(|name| {
                self.nodes[clavicle]
                    .name
                    .to_ascii_lowercase()
                    .contains(name)
            }) {
                continue;
            }
            let slots: Vec<_> = self
                .meshes
                .iter()
                .map(|mesh| {
                    let joints = &self.skins[mesh.skin?].joints;
                    Some([
                        joints.iter().position(|&j| j == arm)?,
                        joints.iter().position(|&j| j == clavicle)?,
                    ])
                })
                .collect();
            let mut group = Vec::with_capacity(surface.rest.len());
            for (mesh, slots) in self.meshes.iter().zip(&slots) {
                group.extend(mesh.vertices.iter().map(|vertex| {
                    slots.map_or([0.; 2], |slots| {
                        slots.map(|slot| {
                            vertex
                                .weights
                                .iter()
                                .find(|&&(j, _)| j == slot)
                                .map_or(0., |&(_, w)| w)
                        })
                    })
                }));
            }
            let points = [arm, elbow, clavicle].map(|id| self.normalize_point(map.rest_points[id]));
            let driver = self.shoulder_motion.len();
            let direction = map.rest_points[elbow] - map.rest_points[arm];
            if directional && direction.length_squared() > 1e-12 {
                self.shoulder_motion.push(ShoulderMotion {
                    joint: arm,
                    axis: map.rest_rotations[arm].conjugate() * direction.normalize(),
                    inverse_length: direction.length_recip(),
                    mix: [0.; 4],
                });
            }
            let ratio = shoulder_weights::adjust(
                &links,
                &surface.rest,
                &group,
                shoulder_weights::Shoulder {
                    joint: points[0],
                    elbow: points[1],
                    clavicle: points[2],
                },
            );
            let mut offset = 0;
            for (mesh, slots) in self.meshes.iter_mut().zip(slots) {
                let end = offset + mesh.vertices.len();
                if let Some([arm, clavicle]) = slots {
                    for (index, ((vertex, &[a, b]), &ratio)) in mesh
                        .vertices
                        .iter_mut()
                        .zip(&group[offset..end])
                        .zip(&ratio[offset..end])
                        .enumerate()
                    {
                        let total = a + b;
                        let corrected = total * ratio;
                        if (a - corrected).abs() <= 1e-6 {
                            continue;
                        }
                        let mut weights = vertex.skin_weights().to_vec();
                        weights.retain(|&(slot, _)| slot != arm && slot != clavicle);
                        weights.extend(
                            [(arm, corrected), (clavicle, total - corrected)]
                                .into_iter()
                                .filter(|&(_, w)| w > 0.),
                        );
                        weights.sort_unstable_by_key(|&(slot, _)| slot);
                        vertex.adjusted_weights = Some(weights.into_boxed_slice());
                        if driver < self.shoulder_motion.len()
                            && corrected > 0.
                            && corrected < total
                        {
                            let segment = points[1] - points[0];
                            let u = (surface.rest[offset + index] - points[0]).dot(segment)
                                / segment.length_squared();
                            let t = ((u + 0.1) / 0.55).clamp(0., 1.);
                            let decay = 1. - t * t * (3. - 2. * t);
                            let blend = decay * (4. * ratio * (1. - ratio));
                            self.directional_pairs.push(DirectionalPair {
                                driver,
                                slots: [arm, clavicle],
                                total,
                                base: ratio,
                                response: [
                                    ratio * (1. - 0.40 * blend),
                                    ratio,
                                    ratio * (1. - 0.15 * blend),
                                    ratio * (1. - 0.25 * blend),
                                ],
                            });
                            vertex.directional = NonZeroUsize::new(self.directional_pairs.len());
                        }
                    }
                }
                offset = end;
            }
        }
    }

    pub fn driver_pose(&self) -> Vec<[f32; 4]> {
        self.joint_ids
            .iter()
            .map(|&id| self.pose_rotations[id].to_array())
            .collect()
    }

    pub fn set_drivers(&mut self, drivers: &[crate::sculpt::Driver], radius: f32) {
        self.drivers.clear();
        self.drivers.extend_from_slice(drivers);
        self.driver_radius = radius;
        self.refresh_driver_normals();
    }

    fn transform(&self, mesh: &Mesh, vertex: &Vertex) -> Mat4 {
        if let Some(skin) = mesh.skin.filter(|_| !vertex.weights.is_empty()) {
            let pair = self.directional_pair(vertex).map(|pair| {
                (
                    pair.slots,
                    pair.weights(self.shoulder_motion[pair.driver].mix),
                )
            });
            blend_skin(
                &self.palettes[skin],
                vertex.skin_weights(),
                self.preserve_volume,
                pair,
                self.continuous_half_turn,
            )
        } else {
            self.worlds[mesh.node]
        }
    }

    fn directional_pair(&self, vertex: &Vertex) -> Option<DirectionalPair> {
        vertex
            .directional
            .map(|id| self.directional_pairs[id.get() - 1])
    }

    pub fn posed_offsets(&self, local: &[Vec3]) -> Vec<Vec3> {
        let scale = self.world_units_per_ktf_unit.recip();
        self.meshes
            .iter()
            .flat_map(|mesh| mesh.vertices.iter().map(move |v| (mesh, v)))
            .zip(local)
            .map(|((mesh, vertex), &offset)| {
                if offset == Vec3::ZERO {
                    Vec3::ZERO
                } else {
                    self.transform(mesh, vertex).transform_vector3(offset) * scale
                }
            })
            .collect()
    }

    fn refresh_driver_normals(&mut self) {
        if self.drivers.is_empty() {
            self.driver_normals.clear();
            return;
        }
        let count = self.meshes.iter().map(|m| m.vertices.len()).sum();
        let mut local = vec![Vec3::ZERO; count];
        crate::sculpt::blend_drivers(
            &self.drivers,
            self.driver_radius,
            &self.driver_pose(),
            &mut local,
        );
        self.driver_normals = self.posed_offsets(&local);
    }

    pub fn sculpt_signature(&self) -> u64 {
        let mut hash = 14695981039346656037_u64;
        let mut feed = |value: u32| {
            hash = (hash ^ u64::from(value)).wrapping_mul(1099511628211);
        };
        feed(self.world_units_per_ktf_unit.to_bits());
        for mesh in &self.meshes {
            for vertex in &mesh.vertices {
                vertex
                    .rest
                    .to_array()
                    .into_iter()
                    .for_each(|value| feed(canonical_bits(value)));
                for &(joint, weight) in vertex.weights.iter() {
                    feed(joint as u32);
                    feed(weight.to_bits());
                }
            }
        }
        for node in &self.nodes {
            feed(node.parent.map_or(u32::MAX, |id| id as u32));
            node.rest
                .matrix()
                .to_cols_array()
                .into_iter()
                .for_each(|value| feed(canonical_bits(value)));
        }
        for skin in &self.skins {
            for (&joint, matrix) in skin.joints.iter().zip(&skin.inverse_bind) {
                feed(joint as u32);
                matrix
                    .to_cols_array()
                    .into_iter()
                    .for_each(|value| feed(canonical_bits(value)));
            }
        }
        hash
    }

    pub fn set_sculpt_offsets(&mut self, offsets: &[Vec3]) {
        self.sculpt_offsets.clear();
        self.sculpt_offsets.extend_from_slice(offsets);
    }

    pub fn unpose_sculpt(&self, deltas: &[(usize, Vec3)]) -> Option<Vec<(usize, Vec3)>> {
        let mut changes = deltas.iter().peekable();
        let mut converted = Vec::with_capacity(deltas.len());
        for (index, (mesh, vertex)) in self
            .meshes
            .iter()
            .flat_map(|mesh| mesh.vertices.iter().map(move |vertex| (mesh, vertex)))
            .enumerate()
        {
            let Some(&&(wanted, delta)) = changes.peek() else {
                break;
            };
            if wanted != index {
                continue;
            }
            let matrix = Mat3::from_mat4(self.transform(mesh, vertex))
                * self.world_units_per_ktf_unit.recip();
            converted.push((index, crate::sculpt::inverse_delta(matrix, delta)?));
            changes.next();
        }
        (converted.len() == deltas.len()).then_some(converted)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn joint_label(&self, id: usize) -> String {
        self.nodes[id].parent.map_or_else(
            || self.nodes[id].name.clone(),
            |parent| format!("{} / {}", self.nodes[parent].name, self.nodes[id].name),
        )
    }

    pub(crate) fn dominant_joint_labels(&self) -> Vec<Option<String>> {
        self.meshes.iter().flat_map(|mesh| {
            mesh.vertices.iter().map(|vertex| {
                let skin = &self.skins[mesh.skin?];
                let (joint, _) = vertex.weights.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
                Some(self.joint_label(skin.joints[*joint]))
            })
        }).collect()
    }

    pub(crate) fn joint_weights(&self, joint: usize) -> Vec<f32> {
        let mut index = 0;
        self.meshes
            .iter()
            .flat_map(|mesh| {
                let slot = mesh
                    .skin
                    .and_then(|skin| self.skins[skin].joints.iter().position(|&id| id == joint));
                std::iter::repeat_n(slot, mesh.vertices.len()).zip(&mesh.vertices)
            })
            .map(|(slot, vertex)| {
                let adjustment = self.evaluated_weight_adjustments.get(index).copied().flatten();
                index += 1;
                let Some(slot) = slot else { return 0.; };
                let weights = vertex.skin_weights();
                let Some(&(_, base)) = weights.iter().find(|&&(id, _)| id == slot) else { return 0.; };
                if let Some((child, parent, fraction)) = adjustment {
                    if slot == child || slot == parent {
                        let total: f32 = weights.iter().filter(|(id, _)| *id == child || *id == parent)
                            .map(|&(_, weight)| weight).sum();
                        return total * if slot == child { fraction } else { 1. - fraction };
                    }
                    return base;
                }
                let pair = self.directional_pair(vertex)
                    .map(|p| (p.slots, p.weights(self.shoulder_motion[p.driver].mix)));
                weight_of_joint(pair, slot, base)
            })
            .collect()
    }

    pub(crate) fn anatomy_local(&self, id: usize) -> ([f32; 3], [f32; 4]) {
        (self.evaluated_translation[id].to_array(), self.pose_rotations[id].to_array())
    }

    pub(crate) fn anatomy_point(&self, id: usize, local_mm: [f32; 3]) -> Vec3 {
        self.normalize_point(self.worlds[id].transform_point3(Vec3::from_array(local_mm) * 0.001))
    }

    pub(crate) fn anatomy_parent_axes(&self, id: usize) -> [Vec3; 4] {
        let parent = self.nodes[id].parent.map_or(Mat4::IDENTITY, |p| self.worlds[p]);
        [self.anatomy_point(id, [0.; 3]), parent.x_axis.truncate().normalize_or_zero(),
            parent.y_axis.truncate().normalize_or_zero(), parent.z_axis.truncate().normalize_or_zero()]
    }

    pub(crate) fn anatomy_bind(&self) -> impl Iterator<Item = (usize, [Vec3; 2], [[f32; 3]; 2])> + '_ {
        let mut bind = vec![Mat4::IDENTITY; self.nodes.len()];
        for &id in &self.order {
            let node = &self.nodes[id];
            bind[id] = node.parent.map_or(Mat4::IDENTITY, |p| bind[p]) * node.rest.matrix();
        }
        self.joint_ids.iter().copied().map(move |id| {
            let head = bind[id].w_axis.truncate();
            let tail = self.display_joint_parents().find(|&(_, parent)| parent == Some(id))
                .map_or(head, |(child, _)| bind[child].w_axis.truncate());
            let local = if tail == head || bind[id].determinant() == 0.0 {
                Vec3::ZERO
            } else {
                bind[id].inverse().transform_point3(tail)
            };
            (id, [self.normalize_point(head), self.normalize_point(tail)],
                [[0.; 3], (local * 1000.).to_array()])
        })
    }

    pub(crate) fn joint_axes(&self, joint: usize) -> [Vec3; 4] {
        let world = self.worlds[joint];
        [
            self.normalize_point(world.w_axis.truncate()),
            world.x_axis.truncate().normalize_or_zero(),
            world.y_axis.truncate().normalize_or_zero(),
            world.z_axis.truncate().normalize_or_zero(),
        ]
    }

    pub(crate) fn rigid_joint_frame(&self, joint: usize) -> (Vec3, Quat) {
        let [origin, x, y, _] = self.joint_axes(joint);
        let x = x.normalize_or(Vec3::X);
        let y = (y - x * y.dot(x)).normalize_or(x.any_orthonormal_vector());
        (origin, Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y))).normalize())
    }

    pub(crate) fn scapular_supports(
        &self,
        profile: &crate::geometric_bones::Profile,
    ) -> Vec<crate::geometric_bones::MeshBone> {
        use JointRole::*;
        let map = self.retarget();
        let Some((left, right)) = map.joints[LeftUpperArm as usize].zip(map.joints[RightUpperArm as usize]) else {
            return Vec::new();
        };
        let left_point = self.normalize_point(map.rest_points[left]);
        let right_point = self.normalize_point(map.rest_points[right]);
        let width = left_point.distance(right_point);
        if width < 1e-5 {
            return Vec::new();
        }
        let middle = (left_point + right_point) * 0.5;
        [("scapula.L", left), ("scapula.R", right)].into_iter().filter_map(|(name, arm)| {
            let profile = self.bone_profiles.get(name).unwrap_or(profile);
            let clavicle = self.nodes[arm].parent?;
            let torso = self.nodes[clavicle].parent?;
            let native = self.joint_ids.iter().copied().find(|&j| {
                let label = self.nodes[j].name.to_ascii_lowercase();
                let side = if arm == left { [".l", "_l", "left"] } else { [".r", "_r", "right"] };
                (label.contains("scapula") || label.contains("shoulderblade"))
                    && side.iter().any(|s| label.ends_with(s) || label.starts_with(s))
            });
            let anchor = native.unwrap_or(torso);
            let pivot = self.normalize_point(map.rest_points[anchor]);
            let inverse = map.rest_rotations[anchor].conjugate();
            let side = if (self.normalize_point(map.rest_points[arm]) - middle).dot(map.basis * Vec3::X) >= 0. { 1. } else { -1. };
            let transform = |v: Vec3| inverse * (map.basis * (v * Vec3::new(side, 1., 1.)));
            // KTF-DESIGN KTF-041: the default support follows the thorax
            // unless the imported rig already supplies a scapular joint.
            Some(crate::geometric_bones::MeshBone::new(
                name, anchor, native.is_none(), profile,
                |v| inverse * (middle - pivot) + transform(v * width), transform, side < 0.,
            ))
        }).collect()
    }

    pub(crate) fn clavicular_supports(
        &self,
        profile: &crate::geometric_bones::Profile,
    ) -> Vec<crate::geometric_bones::MeshBone> {
        use JointRole::*;
        let map = self.retarget();
        [("clavicle.L", LeftUpperArm), ("clavicle.R", RightUpperArm)]
            .into_iter()
            .filter_map(|(name, role)| {
                let profile = self.bone_profiles.get(name).unwrap_or(profile);
                let arm = map.joints[role as usize]?;
                let clavicle = self.nodes[arm].parent?;
                let label = self.nodes[clavicle].name.to_ascii_lowercase();
                if !["shoulder", "clav", "collar"].iter().any(|key| label.contains(key)) {
                    return None;
                }
                let local = map.rest_rotations[clavicle].conjugate();
                let axis = local * (map.rest_points[arm] - map.rest_points[clavicle]);
                let length = axis.length() / self.world_units_per_ktf_unit;
                let x = axis.try_normalize()?;
                let up = local * (map.basis * Vec3::Y);
                let y = (up - x * up.dot(x)).normalize_or(x.any_orthonormal_vector());
                let forward = local * (map.basis * Vec3::Z);
                let z = x.cross(y);
                let mirror = z.dot(forward) < 0.;
                let basis = Mat3::from_cols(x, y, if mirror { -z } else { z });
                Some(crate::geometric_bones::MeshBone::new(
                    name, clavicle, false, profile, |v| basis * v * length, |v| basis * v, mirror,
                ))
            })
            .collect()
    }

    pub(crate) fn display_joint_parents(&self) -> impl Iterator<Item = (usize, Option<usize>)> + '_ {
        self.joint_ids.iter().copied().zip(self.joint_parents.iter().copied())
    }

    pub(crate) fn bone_bind_frames(&self) -> impl Fn(usize) -> Mat4 + '_ {
        let map = self.retarget();
        move |anchor| Mat4::from_rotation_translation(map.rest_rotations[anchor],
            self.normalize_point(map.rest_points[anchor]))
    }

    pub(crate) fn posed_joint_diagnostics(&self) -> serde_json::Value {
        use serde_json::json;
        let joints: Vec<_> = self.joint_ids.iter().map(|&id| {
            let node = &self.nodes[id];
            let parent = node.parent.map_or(Mat4::IDENTITY, |p| self.worlds[p]);
            let posed_local = Transform { rotation: self.pose_rotations[id], ..self.local[id] };
            let expected = parent * posed_local.matrix();
            let hierarchy_residual = (self.worlds[id] - expected)
                .to_cols_array().into_iter().map(f32::abs).fold(0., f32::max);
            let axes = self.joint_axes(id).map(|p| p.to_array());
            let axial = (|| {
                let child = self.joint_ids.iter().copied().find(|&other| {
                    self.nodes[other].parent == Some(id) && self.nodes[other].rest.translation.length_squared() > 1e-10
                })?;
                let axis = self.nodes[child].rest.translation.normalize();
                let relative = node.rest.rotation.conjugate() * self.pose_rotations[id];
                Some(2. * relative.xyz().dot(axis).abs().atan2(relative.w.abs()))
            })();
            json!({"id": id, "parent": node.parent, "label": node.name, "axes": axes,
                "rotation": self.pose_rotations[id].to_array(), "hierarchy_residual": hierarchy_residual,
                "axial_rotation_proxy_rad": axial})
        }).collect();

        let mut suspect = 0;
        let mut invalid_rigid = 0;
        let mut degenerate_blend = 0;
        let mut authored_cancellation_band = 0;
        let mut nearest: f32 = 1.;
        let mut witness = None;
        if self.preserve_volume {
            let mut index = 0;
            for mesh in &self.meshes {
                for vertex in &mesh.vertices {
                    let vertex_index = index;
                    index += 1;
                    let Some(skin_id) = mesh.skin else { continue; };
                    let weights = vertex.skin_weights();
                    if weights.len() < 2 { continue; }
                    let palette = &self.palettes[skin_id];
                    let pair = self.directional_pair(vertex)
                        .map(|p| (p.slots, p.weights(self.shoulder_motion[p.driver].mix)));
                    let anchor_slot = weights.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
                    let Some((anchor, _, _)) = palette[anchor_slot].dual else {
                        invalid_rigid += 1;
                        continue;
                    };
                    let mut local_min: f32 = 1.;
                    let mut aligned = Quat::from_array([0.; 4]);
                    let mut rigid = true;
                    for &(slot, weight) in weights {
                        let Some((q, _, _)) = palette[slot].dual else { rigid = false; break; };
                        let dot = q.dot(anchor);
                        let weight = weight_of_joint(pair, slot, weight);
                        let flip = !palette[anchor_slot].follows_authored_arc && dot < 0.;
                        aligned = aligned + q * (if flip { -weight } else { weight });
                        local_min = local_min.min(dot.abs());
                        if dot.abs() < nearest {
                            nearest = dot.abs();
                            let ids = &self.skins[skin_id].joints;
                            witness = Some((vertex_index, ids[anchor_slot], ids[slot]));
                        }
                    }
                    invalid_rigid += usize::from(!rigid);
                    suspect += usize::from(rigid && local_min < 0.015);
                    let norm = aligned.length();
                    degenerate_blend += usize::from(rigid && norm <= 1e-6);
                    authored_cancellation_band += usize::from(
                        rigid && palette[anchor_slot].follows_authored_arc && norm < 0.22);
                }
            }
        }
        json!({"joints": joints, "dqs": {"active": self.preserve_volume,
            "nonrigid_fallback_vertices": invalid_rigid, "degenerate_blend_vertices": degenerate_blend,
            "vertices_near_relative_half_turn": suspect, "abs_anchor_dot_min": nearest,
            "witness_vertex_and_joints": witness, "warning_threshold": 0.015,
            "experimental_half_turn_blend": self.continuous_half_turn,
            "authored_arc_enabled": self.authored_arcs.is_some(),
            "authored_cancellation_band_vertices": authored_cancellation_band,
            "source": [file!(), "ImportedRig::posed_joint_diagnostics", &line!().to_string()]}})
    }

    pub(crate) fn skinning_audit(&self) -> serde_json::Value {
        use serde_json::json;
        let mut joint_bind = vec![Mat4::IDENTITY; self.nodes.len()];
        for &id in &self.order {
            let node = &self.nodes[id];
            joint_bind[id] =
                node.parent.map_or(Mat4::IDENTITY, |p| joint_bind[p]) * node.rest.matrix();
        }
        let joints: Vec<_> = self
            .joint_ids
            .iter()
            .map(|&id| {
                json!({
                    "node": id, "name": self.nodes[id].name, "parent": self.nodes[id].parent,
                    "local_translation": self.nodes[id].rest.translation.to_array(),
                    "local_rotation": self.nodes[id].rest.rotation.to_array(),
                    "local_scale": self.nodes[id].rest.scale.to_array(),
                    "bind_world": joint_bind[id].to_cols_array(),
                })
            })
            .collect();
        let skins: Vec<_> = self.skins.iter().map(|skin| json!({
            "joints": skin.joints, "inverse_bind": skin.inverse_bind.iter().map(Mat4::to_cols_array).collect::<Vec<_>>(),
        })).collect();
        let meshes: Vec<_> = self.meshes.iter().map(|mesh| json!({
            "node": mesh.node, "skin": mesh.skin, "bind_world": joint_bind[mesh.node].to_cols_array(),
            "weights": mesh.vertices.iter().map(|v| &v.weights).collect::<Vec<_>>(),
            "adjusted": mesh.vertices.iter().map(|v| v.adjusted_weights.as_deref()).collect::<Vec<_>>(),
            "channels": mesh.vertices.iter().map(|v| self.directional_pair(v).map(|p| (p.slots, p.total, p.base, p.response))).collect::<Vec<_>>(),
        })).collect();
        json!({"joints": joints, "skins": skins, "meshes": meshes, "preserve_volume": self.preserve_volume,
            "shoulder_weights_ms": self.shoulder_weights_ms, "continuous_half_turn": self.continuous_half_turn})
    }

    fn normalize_point(&self, point: Vec3) -> Vec3 {
        (point - self.center) / self.world_units_per_ktf_unit
    }

    pub(crate) fn rest_symmetry_plane(&self) -> (Vec3, Vec3) {
        use JointRole::{LeftThigh, LeftUpperArm, RightThigh, RightUpperArm};
        let map = self.retarget();
        let joint = |role: JointRole| map.joints[role as usize].map(|id| map.rest_points[id]);
        let midpoint = |left, right| joint(left).zip(joint(right)).map(|(a, b)| (a + b) * 0.5);
        let hips = midpoint(LeftThigh, RightThigh);
        let shoulders = midpoint(LeftUpperArm, RightUpperArm);
        match (hips, shoulders) {
            (Some(a), Some(b)) => (self.normalize_point((a + b) * 0.5), map.basis * Vec3::X),
            (Some(p), None) | (None, Some(p)) => (self.normalize_point(p), map.basis * Vec3::X),
            (None, None) => (Vec3::ZERO, Vec3::X),
        }
    }

    pub fn bones(&self) -> impl Iterator<Item = [Vec3; 2]> + '_ {
        self.joint_ids
            .iter()
            .zip(&self.joint_parents)
            .filter_map(|(&node, &parent)| {
                let point = self.normalize_point(self.worlds[node].transform_point3(Vec3::ZERO));
                let parent = parent.map_or(point, |id| {
                    self.normalize_point(self.worlds[id].transform_point3(Vec3::ZERO))
                });
                Some([parent, point])
            })
    }

    /// Share manual arm elevation with the clavicle while preserving the requested arm direction.
    pub fn shoulder_girdle_offsets(
        &self,
        arms: [Option<usize>; 4],
        requested: &[Vec3],
    ) -> Option<Vec<Vec3>> {
        if !self.shoulder_assist_enabled {
            return None;
        }
        if self.functional_girdle.as_ref().is_some_and(functional_girdle::FunctionalGirdle::enabled) {
            return None;
        }
        let mut result = None;
        for chain in arms.chunks_exact(2) {
            let (Some(upper), Some(elbow)) = (chain[0], chain[1]) else {
                continue;
            };
            if requested[upper] == Vec3::ZERO {
                continue;
            }
            let Some(clav) = self.nodes[upper].parent else {
                continue;
            };
            let label = self.nodes[clav].name.to_lowercase();
            if !["shoulder", "clav", "collar"]
                .iter()
                .any(|key| label.contains(key))
                || requested[clav] != Vec3::ZERO
            {
                continue;
            }
            let map = self.retarget();
            let rest_arm = (map.rest_points[elbow] - map.rest_points[upper]).normalize_or_zero();
            let up = map.basis * Vec3::Y;
            let upper_bind = map.rest_rotations[upper];
            let angles = requested[upper] * (std::f32::consts::PI / 180.0);
            let rotation = Quat::from_euler(EulerRot::XYZ, angles.x, angles.y, angles.z);
            let arm = upper_bind * rotation * upper_bind.conjugate() * rest_arm;
            let elevation =
                arm.dot(up).clamp(-1., 1.).asin() - rest_arm.dot(up).clamp(-1., 1.).asin();
            if elevation <= 0.0 {
                continue;
            }
            let clav_axis = map.rest_points[upper] - map.rest_points[clav];
            let Some(axis) = clav_axis.cross(up).try_normalize() else {
                continue;
            };
            let swing = Quat::from_axis_angle(axis, (0.34 * elevation).min(0.50));
            let clav_bind = map.rest_rotations[clav];
            let out = result.get_or_insert_with(|| requested.to_vec());
            for (id, q) in [
                (clav, clav_bind.conjugate() * swing * clav_bind),
                (
                    upper,
                    upper_bind.conjugate() * swing.conjugate() * upper_bind * rotation,
                ),
            ] {
                let (x, y, z) = q.normalize().to_euler(EulerRot::XYZ);
                out[id] = Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
            }
        }
        result
    }

    /// Resolve arm penetration into a rigid proxy in the posed torso frame.
    /// The requested angles remain the input for every evaluation.
    pub fn rib_contact_offsets(
        &mut self,
        offsets: &[Vec3],
        chest_center: Vec3,
        surface: &[Vec3],
        mask: &[(usize, f32)],
    ) -> Option<Vec<Vec3>> {
        use JointRole::*;
        let map = self.retarget();
        let joint = |role: JointRole| map.joints[role as usize];
        let point = |id: usize| self.normalize_point(self.worlds[id].w_axis.truncate());
        let left = joint(LeftUpperArm)?;
        let right = joint(RightUpperArm)?;
        let hips = joint(Hips)?;
        let top = (point(left) + point(right)) * 0.5;
        let up = (top - point(hips)).try_normalize()?;
        let across = point(left) - point(right);
        let side = (across - up * across.dot(up)).try_normalize()?;
        let rest_top = (map.rest_points[left] + map.rest_points[right]) * 0.5;
        let rest_front = (map.rest_points[left] - map.rest_points[right])
            .cross(rest_top - map.rest_points[hips]);
        let sign = (chest_center - self.normalize_point(rest_top))
            .dot(rest_front)
            .signum();
        let front = side.cross(up) * sign;
        let width = across.length();
        let height = top.distance(point(hips));
        let center = top - up * (height * 0.29);
        let radii = Vec3::new(width * 0.43, height * 0.34, width * 0.28);
        // Fit a pressure-bearing interior to each posed soft region. Keep an outer
        // layer available for the existing two-sided surface contact solver.
        let mut supports = vec![(center, radii)];
        for region in 0..2 {
            let mut total = 0.0;
            let mut mean = Vec3::ZERO;
            let mut square = Vec3::ZERO;
            for (&p, &(part, w)) in surface.iter().zip(mask) {
                if part != region || w <= 0.0 {
                    continue;
                }
                let d = p - top;
                let q = Vec3::new(d.dot(side), d.dot(up), d.dot(front));
                mean += w * q;
                square += w * q * q;
                total += w;
            }
            if total <= 1e-6 {
                continue;
            }
            mean /= total;
            let variance = (square / total - mean * mean).max(Vec3::ZERO);
            let extents = Vec3::new(variance.x.sqrt(), variance.y.sqrt(), variance.z.sqrt()) * 1.45;
            if extents.min_element() <= 1e-5 {
                continue;
            }
            let origin = top + side * mean.x + up * mean.y + front * (mean.z - extents.z * 0.45);
            supports.push((origin, extents));
        }
        let slide_step_ratio = rib_slide_step_ratio();
        let mut next_slide = None;
        let mut corrected = None;
        for (upper, forearm) in [(left, LeftForearm), (right, RightForearm)] {
            let Some(lower) = joint(forearm) else {
                continue;
            };
            if offsets[upper].length_squared() + offsets[lower].length_squared() < 1e-8 {
                continue;
            }
            let shoulder = point(upper);
            let elbow = point(lower);
            let wrist_joint = self.nodes.iter().enumerate().find(|(_, node)| {
                node.parent == Some(lower)
                    && ["hand", "wrist"]
                        .iter()
                        .any(|name| node.name.to_lowercase().contains(name))
            });
            let wrist = wrist_joint.map_or(elbow + (elbow - shoulder) * 0.85, |(id, _)| point(id));
            // Fit the moving collider to the skinned upper arm and forearm.
            // Vertex weights isolate this limb even when it lies across the torso.
            let mut radii_by_section: [Vec<f32>; 21] = Default::default();
            let mut vertex_index = 0;
            for mesh in &self.meshes {
                for v in &mesh.vertices {
                    let p = surface[vertex_index];
                    vertex_index += 1;
                    let Some(sk) = mesh.skin else { continue };
                    let influence: f32 = v
                        .weights
                        .iter()
                        .filter(|(slot, _)| {
                            let id = self.skins[sk].joints[*slot];
                            id == upper || id == lower
                        })
                        .map(|(_, w)| *w)
                        .sum();
                    if influence < 0.75 {
                        continue;
                    }
                    let mut nearest = f32::INFINITY;
                    let mut section = 0;
                    for (a, b, fore) in [(shoulder, elbow, false), (elbow, wrist, true)] {
                        let axis = b - a;
                        let t = (p - a).dot(axis) / axis.length_squared().max(1e-8);
                        if !(0.0..=1.0).contains(&t) {
                            continue;
                        }
                        let distance = p.distance(a + t * axis);
                        if distance < nearest {
                            nearest = distance;
                            section = if fore {
                                10.0 + 10.0 * t
                            } else {
                                10.0 * ((t - 0.30) / 0.70).max(0.0)
                            }
                            .round() as usize;
                        }
                    }
                    if nearest.is_finite() {
                        radii_by_section[section].push(nearest);
                    }
                }
            }
            let measured = radii_by_section.map(|mut samples| {
                samples.sort_unstable_by(f32::total_cmp);
                samples.get(samples.len() * 4 / 5).copied().unwrap_or(0.0)
            });
            // Leave the shoulder attachment inside the torso. Only the inner
            // part of the arm is rigid; surface contact handles the outer layer.
            let samples: [(Vec3, f32); 21] = std::array::from_fn(|i| {
                let fraction = i as f32 / 20.0;
                let (sample, radius) = if fraction < 0.5 {
                    (shoulder.lerp(elbow, 0.30 + fraction * 1.4), width * 0.095)
                } else {
                    (elbow.lerp(wrist, fraction * 2.0 - 1.0), width * 0.074)
                };
                (sample - shoulder, radius.max(0.78 * measured[i].min(width * 0.19)))
            });
            let contact = |turn: Quat| {
                let mut worst = 0.0;
                let mut rotation = Vec3::ZERO;
                let mut full_deficit = 0.0_f32;
                for &(lever, radius) in &samples {
                    let lever = turn * lever;
                    for &(center, radii) in &supports {
                        let delta = shoulder + lever - center;
                        let inflated = radii + radius;
                        let local = Vec3::new(delta.dot(side), delta.dot(up), delta.dot(front));
                        let scaled = local / inflated;
                        let deficit = 1.0 - scaled.length();
                        full_deficit = full_deficit.max(deficit);
                        if deficit <= worst {
                            continue;
                        }
                        let gradient = scaled / inflated;
                        let normal = (side * gradient.x + up * gradient.y + front * gradient.z)
                            .normalize_or(front);
                        let axis = lever.cross(normal);
                        let compliance = axis.length_squared();
                        if compliance > 1e-6 {
                            worst = deficit;
                            rotation = axis * (deficit * inflated.min_element() / compliance);
                        }
                    }
                }
                (worst, rotation, full_deficit)
            };
            const PROXY_TOLERANCE: f32 = 0.0005;
            let solve = |mut turn: Quat| {
                for _ in 0..18 {
                    let (worst, rotation, _) = contact(turn);
                    if worst < PROXY_TOLERANCE {
                        break;
                    }
                    turn = Quat::from_scaled_axis(rotation.clamp_length_max(0.16)) * turn;
                }
                turn
            };
            let mut turn = solve(Quat::IDENTITY);
            if self.calibrated_shoulder_patch && upper == left && slide_step_ratio > 0.0 {
                let requested_axis = (elbow - shoulder).normalize_or_zero();
                let forearm_axis = (wrist - elbow).normalize_or_zero();
                if let Some(previous) = self.rib_slide.filter(|_| {
                    requested_axis != Vec3::ZERO && forearm_axis != Vec3::ZERO
                }) {
                    let step = requested_axis.angle_between(previous.requested_axis)
                        .max(forearm_axis.angle_between(previous.forearm_axis));
                    let baseline_axis = turn * requested_axis;
                    let slide_angle = previous.resolved_axis.angle_between(baseline_axis);
                    // Continue toward the requested direction after contact opens
                    // so releasing pressure does not snap to a distant pose.
                    let release = ((0.52 - turn.to_scaled_axis().length()) / 0.42).clamp(0.0, 1.0);
                    let ratio = slide_step_ratio + (2.5 - slide_step_ratio) * release;
                    let max_slide = step * ratio;
                    // KTF-BUG-RIB-SHOULDER: keep the full proxy. In a continuous
                    // drag, bound the tangential turn driven by a change in the
                    // deepest sampled contact, then solve the normal constraints
                    // again. Use the cold solution for a discrete pose change.
                    if step < 0.22 && slide_angle > max_slide && slide_angle < 1.2 {
                        let arc = Quat::from_rotation_arc(previous.resolved_axis, baseline_axis);
                        let advanced_axis = Quat::IDENTITY.slerp(arc, max_slide / slide_angle)
                            * previous.resolved_axis;
                        let seed = if requested_axis == previous.requested_axis
                            && forearm_axis == previous.forearm_axis
                        {
                            previous.resolved_turn
                        } else {
                            Quat::from_rotation_arc(requested_axis, advanced_axis)
                        };
                        let candidate = solve(seed);
                        if contact(candidate).2 <= contact(turn).2.max(PROXY_TOLERANCE) {
                            turn = candidate;
                        }
                    }
                }
                if turn != Quat::IDENTITY && requested_axis != Vec3::ZERO && forearm_axis != Vec3::ZERO {
                    next_slide = Some(RibSlide {
                        requested_axis,
                        forearm_axis,
                        resolved_axis: turn * requested_axis,
                        resolved_turn: turn,
                    });
                }
            }
            if turn != Quat::IDENTITY {
                let (_, world_rotation, _) = self.worlds[upper].to_scale_rotation_translation();
                let requested = offsets[upper] * (std::f32::consts::PI / 180.0);
                let effective =
                    Quat::from_euler(EulerRot::XYZ, requested.x, requested.y, requested.z)
                        * world_rotation.conjugate()
                        * turn
                        * world_rotation;
                let (x, y, z) = effective.normalize().to_euler(EulerRot::XYZ);
                corrected.get_or_insert_with(|| offsets.to_vec())[upper] =
                    Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
            }
        }
        self.rib_slide = next_slide;
        corrected
    }

    pub fn evaluate(&mut self, clip: Option<usize>, time: f32, offsets: &[Vec3]) -> Vec<Vec3> {
        self.evaluate_motion(clip, time, offsets, None)
    }

    pub fn retarget(&self) -> Retarget {
        let mut worlds = vec![Mat4::IDENTITY; self.nodes.len()];
        for &id in &self.order {
            let node = &self.nodes[id];
            worlds[id] =
                node.parent.map_or(Mat4::IDENTITY, |parent| worlds[parent]) * node.rest.matrix();
        }
        let rest_points: Vec<_> = worlds
            .iter()
            .map(|m| m.transform_point3(Vec3::ZERO))
            .collect();
        let rest_rotations = worlds
            .iter()
            .map(|m| {
                let x = m.x_axis.truncate().normalize_or(Vec3::X);
                let y = (m.y_axis.truncate() - x * m.y_axis.truncate().dot(x))
                    .normalize_or(x.any_orthonormal_vector());
                Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y))).normalize()
            })
            .collect();
        let bounds = self.meshes.iter().flat_map(|mesh| {
            mesh.vertices
                .iter()
                .map(|v| worlds[mesh.node].transform_point3(v.rest))
        });
        let (lo, hi) = bounds.fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        );
        let mut map = Retarget {
            joints: motion::find_roles(
                self.joint_ids
                    .iter()
                    .map(|&id| (id, self.nodes[id].name.as_str())),
            ),
            flip_forward: false,
            basis: Quat::IDENTITY,
            rest_rotations,
            rest_points,
            height: (hi - lo).max_element().max(self.world_units_per_ktf_unit),
            arm_alignment: [Quat::IDENTITY; 2],
        };
        use JointRole::*;
        if map.joints[Hips as usize].is_none() {
            let leg_parent =
                |role: JointRole| map.joints[role as usize].and_then(|id| self.nodes[id].parent);
            if let Some(pelvis) =
                leg_parent(LeftThigh).filter(|id| Some(*id) == leg_parent(RightThigh))
            {
                map.joints[Hips as usize] = Some(pelvis);
                if map.joints[Spine as usize] == Some(pelvis) {
                    map.joints[Spine as usize] = self.joint_ids.iter().copied().find(|&id| {
                        self.nodes[id].parent == Some(pelvis)
                            && motion::joint_name(&self.nodes[id].name).starts_with("spine")
                    });
                }
            }
        }
        map.update_basis();
        map
    }

    pub fn align_library_floor(
        &mut self,
        map: &Retarget,
        points: &mut [Vec3],
        rest: &[Vec3],
        clearance: f32,
    ) {
        use JointRole::*;
        if map.joints[LeftFoot as usize].is_none() || map.joints[RightFoot as usize].is_none() {
            return;
        }
        let floor = rest.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        let height = map.height / self.world_units_per_ktf_unit;
        let sole = points
            .iter()
            .zip(rest)
            .filter_map(|(point, bind)| (bind.y < floor + height * 0.14).then_some(point.y))
            .fold(f32::INFINITY, f32::min);
        if !sole.is_finite() {
            return;
        }
        let lift = floor + clearance * height - sole;
        for point in points {
            point.y += lift;
        }
        for matrix in &mut self.worlds {
            matrix.w_axis.y += lift * self.world_units_per_ktf_unit;
        }
    }

    fn elbow_flexion(&self, map: &Retarget, upper: usize, forearm: usize) -> Option<(f32, Vec3)> {
        let wrist = self.joint_ids.iter().copied().find(|&joint| {
            let name = motion::joint_name(&self.nodes[joint].name);
            self.nodes[joint].parent == Some(forearm)
                && (name.contains("hand") || name.contains("wrist"))
        })?;
        let posed = |joint: usize| self.worlds[joint].w_axis.truncate();
        let upper_axis = (posed(forearm) - posed(upper)).try_normalize()?;
        let forearm_axis = (posed(wrist) - posed(forearm)).try_normalize()?;
        let rest_upper = (map.rest_points[forearm] - map.rest_points[upper]).try_normalize()?;
        let rest_forearm = (map.rest_points[wrist] - map.rest_points[forearm]).try_normalize()?;
        let bend = (upper_axis.angle_between(forearm_axis)
            - rest_upper.angle_between(rest_forearm))
        .max(0.0);
        Some((
            bend,
            forearm_axis - upper_axis * upper_axis.dot(forearm_axis),
        ))
    }

    // Estimate protrusion relative to the sternum in the model's bind pose.
    // All coordinates are fractions of shoulder width or torso height.
    pub(crate) fn chest_side_weights(&self, rest: &[Vec3]) -> Vec<(usize, f32)> {
        let map = self.retarget();
        let weights = self.chest_softness(&map, rest);
        let middle = [JointRole::LeftUpperArm, JointRole::RightUpperArm].map(|role| {
            map.joints[role as usize]
                .map(|j| self.normalize_point(map.rest_points[j]))
                .unwrap_or(Vec3::ZERO)
        });
        let mid = (middle[0] + middle[1]) * 0.5;
        let left = middle[0] - middle[1];
        rest.iter()
            .zip(weights)
            .map(|(&p, w)| (usize::from((p - mid).dot(left) > 0.0), w))
            .collect()
    }
    pub(crate) fn chest_softness(&self, map: &Retarget, rest: &[Vec3]) -> Vec<f32> {
        use JointRole::*;
        let at = |role: JointRole| {
            map.joints[role as usize].map(|id| self.normalize_point(map.rest_points[id]))
        };
        let (Some(left), Some(right), Some(hip)) = (at(LeftUpperArm), at(RightUpperArm), at(Hips))
        else {
            return vec![0.0; rest.len()];
        };
        let width = left.distance(right);
        let height = hip.distance((left + right) * 0.5);
        if width < 0.001 || height < 0.001 {
            return vec![0.0; rest.len()];
        }
        let coordinates = |p: Vec3| {
            let q = map.basis.conjugate() * (p - hip);
            Vec3::new(q.x / width, q.y / height, q.z / width)
        };
        let mut sternum: Vec<_> = rest
            .iter()
            .map(|&p| coordinates(p))
            .filter(|q| q.x.abs() < 0.09 && (0.42..0.95).contains(&q.y) && q.z > 0.0)
            .map(|q| q.z)
            .collect();
        if sternum.is_empty() {
            return vec![0.0; rest.len()];
        }
        sternum.sort_unstable_by(f32::total_cmp);
        let wall = sternum[sternum.len() * 2 / 3];
        let smooth = |v: f32| {
            let t = v.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        rest.iter()
            .map(|&p| {
                let q = coordinates(p);
                let x = q.x.abs();
                let footprint = smooth((x - 0.035) / 0.15)
                    * smooth((0.61 - x) / 0.17)
                    * smooth((q.y - 0.34) / 0.20)
                    * smooth((1.02 - q.y) / 0.22);
                let base = smooth((x - 0.028) / 0.12)
                    * smooth((0.69 - x) / 0.18)
                    * smooth((q.y - 0.29) / 0.22)
                    * smooth((1.10 - q.y) / 0.22)
                    * smooth((q.z - wall + 0.24) / 0.23);
                (footprint * smooth((q.z - wall + 0.13) / 0.30)).max(0.32 * base)
            })
            .collect()
    }
    /// Approximate soft regions from the imported bind pose. Missing landmarks
    /// contribute nothing; never assume the demonstration body's coordinates.
    pub fn subcutaneous_map(&self, rest: &[Vec3]) -> Vec<f32> {
        use JointRole::*;
        let map = self.retarget();
        let mut regions = Vec::new();
        for (start, end, along, width, gain) in [
            (LeftThigh, LeftShin, 0.40, 0.45, 0.8),
            (RightThigh, RightShin, 0.40, 0.45, 0.8),
            (LeftUpperArm, LeftForearm, 0.43, 0.34, 0.45),
            (RightUpperArm, RightForearm, 0.43, 0.34, 0.45),
            (Hips, Spine, 0.45, 1.65, 0.9),
        ] {
            let (Some(a), Some(b)) = (map.joints[start as usize], map.joints[end as usize]) else {
                continue;
            };
            let a = self.normalize_point(map.rest_points[a]);
            let b = self.normalize_point(map.rest_points[b]);
            let length = a.distance(b);
            if length > 0.001 {
                regions.push((a.lerp(b, along), (b - a) / length, length, width, gain));
            }
        }
        let chest = self.chest_softness(&map, rest);
        rest.iter()
            .zip(chest)
            .map(|(&p, chest_weight)| {
                regions
                    .iter()
                    .map(|&(center, axis, length, width, gain)| {
                        let delta = (p - center) / length;
                        let axial = delta.dot(axis);
                        let radial = delta - axis * axial;
                        let t = (1.0
                            - (axial / width).powi(2)
                            - radial.length_squared() / width.powi(2))
                        .clamp(0.0, 1.0);
                        gain * t * t * (3.0 - 2.0 * t)
                    })
                    .fold(chest_weight, f32::max)
            })
            .collect()
    }

    pub(crate) fn hand_joint(&self, forearm: usize) -> Option<usize> {
        self.nodes.iter().enumerate().find_map(|(id, node)| {
            (node.parent == Some(forearm)
                && ["hand", "wrist"].iter().any(|name| node.name.to_ascii_lowercase().contains(name)))
                .then_some(id)
        })
    }

    pub(crate) fn contact_chain_weights<const N: usize>(
        &self,
        chains: &[[Option<usize>; 3]; N],
    ) -> Vec<[[f32; 3]; N]> {
        // Original skin weights keep anatomical membership independent of pose or contact.
        let membership: Vec<_> = (0..self.nodes.len()).map(|joint| {
            let mut cursor = Some(joint);
            while let Some(id) = cursor {
                for (chain, joints) in chains.iter().enumerate() {
                    if let Some(segment) = joints.iter().position(|&candidate| candidate == Some(id)) {
                        return Some((chain, segment));
                    }
                }
                cursor = self.nodes[id].parent;
            }
            None
        }).collect();

        self.meshes.iter().flat_map(|mesh| mesh.vertices.iter().map(|vertex| {
            let mut weights = [[0.; 3]; N];
            if let Some(skin) = mesh.skin {
                for &(slot, weight) in &vertex.weights {
                    if let Some((chain, segment)) = membership[self.skins[skin].joints[slot]] {
                        weights[chain][segment] += weight;
                    }
                }
            }
            weights
        })).collect()
    }

    pub fn body_contact_groups(&self, rest: &[Vec3]) -> (Vec<bool>, Vec<f32>) {
        use JointRole::*;
        let map = self.retarget();
        let landmark = |role: JointRole| {
            map.joints[role as usize].map(|j| self.normalize_point(map.rest_points[j]))
        };
        let legs: Vec<_> = [(LeftThigh, LeftShin), (RightThigh, RightShin)]
            .into_iter()
            .filter_map(|(a, b)| Some((landmark(a)?, landmark(b)?)))
            .collect();
        let lower: Vec<_> = [
            LeftShin,
            RightShin,
            LeftFoot,
            RightFoot,
            LeftUpperArm,
            RightUpperArm,
            LeftForearm,
            RightForearm,
        ]
        .iter()
        .filter_map(|r| map.joints[*r as usize])
        .collect();
        let belongs: Vec<_> = (0..self.nodes.len())
            .map(|joint| {
                let mut cursor = Some(joint);
                while let Some(id) = cursor {
                    if lower.contains(&id) {
                        return true;
                    }
                    cursor = self.nodes[id].parent;
                }
                false
            })
            .collect();
        let moving: Vec<_> = self
            .meshes
            .iter()
            .flat_map(|m| {
                m.vertices.iter().map(|v| {
                    m.skin.is_some_and(|sk| {
                        v.weights
                            .iter()
                            .filter(|(j, _)| belongs[self.skins[sk].joints[*j]])
                            .map(|(_, w)| w)
                            .sum::<f32>()
                            > 0.55
                    })
                })
            })
            .collect();
        let mut regions = self.subcutaneous_map(rest);
        let shoulders = landmark(LeftUpperArm).zip(landmark(RightUpperArm));
        let torso = shoulders.zip(landmark(Hips)).map(|((left, right), hip)| {
            let top = (left + right) * 0.5;
            let up = (top - hip).normalize_or_zero();
            let side = (left - right).normalize_or_zero();
            (
                hip,
                up,
                side,
                up.cross(side).normalize_or_zero(),
                top.distance(hip),
                left.distance(right),
            )
        });
        for (i, &p) in rest.iter().enumerate() {
            if moving[i] {
                regions[i] = 0.0;
                continue;
            }
            for &(hip, knee) in &legs {
                let r = hip.distance(knee) * 0.85;
                let t = (1.0 - p.distance_squared(hip) / r.max(0.001).powi(2)).clamp(0.0, 1.0);
                regions[i] = regions[i].max(t * t * (3.0 - 2.0 * t));
            }
            if let Some((hip, up, side, front, height, width)) = torso {
                let delta = p - hip;
                {
                    let (level, side_center, extent) = (0.38, 0.0, 0.51);
                    let x = (delta.dot(side).abs() / width.max(0.001) - side_center) / extent;
                    let y = (delta.dot(up) / height.max(0.001) - level) / 0.38;
                    let z = delta.dot(front) / (width * 0.85).max(0.001);
                    let t = (1.0 - x * x - y * y - z * z).clamp(0.0, 1.0);
                    regions[i] = regions[i].max(t * t * (3.0 - 2.0 * t));
                }
            }
        }
        let soft = regions;
        (moving, soft)
    }

    pub fn animation_fold_zones(&self, map: &Retarget, points: &[Vec3], output: &mut Vec<f32>) {
        use JointRole::*;
        let mut zones = Vec::new();
        for (hinge, neighbor, span, max_radius) in [
            (LeftShin, LeftThigh, 0.44, 0.24),
            (RightShin, RightThigh, 0.44, 0.24),
            (LeftForearm, LeftUpperArm, 0.47, 0.20),
            (RightForearm, RightUpperArm, 0.47, 0.20),
            (LeftThigh, LeftShin, 0.48, 0.26),
            (RightThigh, RightShin, 0.48, 0.26),
            (LeftUpperArm, LeftForearm, 0.48, 0.22),
            (RightUpperArm, RightForearm, 0.48, 0.22),
            (LeftFoot, LeftShin, 0.30, 0.17),
            (RightFoot, RightShin, 0.30, 0.17),
            (Spine, Hips, 0.60, 0.22),
        ] {
            let (Some(joint), Some(other)) =
                (map.joints[hinge as usize], map.joints[neighbor as usize])
            else {
                continue;
            };
            let bend = if matches!(hinge, LeftForearm | RightForearm) {
                self.elbow_flexion(map, other, joint).map(|(bend, _)| bend)
            } else {
                None
            }
            .unwrap_or_else(|| {
                self.nodes[joint]
                    .rest
                    .rotation
                    .angle_between(self.pose_rotations[joint])
            });
            if !bend.is_finite() || bend < 0.09 {
                continue;
            }
            let pivot = self.normalize_point(self.worlds[joint].w_axis.truncate());
            let limb = map.rest_points[joint].distance(map.rest_points[other])
                / self.world_units_per_ktf_unit;
            // Enough radius to cover a joint cross-section, small enough to exclude rigid shafts.
            let radius = (limb * span).clamp(0.08, max_radius) * 1.40;
            let activation = ((bend - 0.09) / 0.48).clamp(0.0, 1.0);
            zones.push((pivot, (radius * radius).recip(), activation));
        }
        output.clear();
        output.extend(points.iter().map(|&point| {
            zones
                .iter()
                .map(|&(pivot, inverse_radius, activation)| {
                    let amount = ((1.0 - point.distance_squared(pivot) * inverse_radius) * 1.65)
                        .clamp(0.0, 1.0);
                    amount * amount * (3.0 - 2.0 * amount) * activation
                })
                .fold(0.0_f32, f32::max)
        }));
    }

    /// Two opposing, tapered tissue volumes along the weighted surface of each limb.
    pub fn deform_test_muscles(
        &self,
        map: &Retarget,
        points: &mut [Vec3],
        state: &mut [MusclePair; 4],
        firmness: &mut [f32],
    ) {
        use JointRole::*;
        let spans: Vec<_> = [
            (LeftThigh, LeftShin, -1.0),
            (RightThigh, RightShin, -1.0),
            (LeftUpperArm, LeftForearm, 1.0),
            (RightUpperArm, RightForearm, 1.0),
        ]
        .into_iter()
        .zip(state)
        .filter_map(|((upper, lower, side), response)| {
            let (a, b) = (map.joints[upper as usize]?, map.joints[lower as usize]?);
            let start = self.normalize_point(self.worlds[a].w_axis.truncate());
            let end = self.normalize_point(self.worlds[b].w_axis.truncate());
            let length = start.distance(end);
            let rest_length =
                map.rest_points[a].distance(map.rest_points[b]) / self.world_units_per_ktf_unit;
            let elbow = if matches!(lower, LeftForearm | RightForearm) {
                self.elbow_flexion(map, a, b)
            } else {
                None
            };
            let rotation = elbow.map_or_else(
                || {
                    self.nodes[b]
                        .rest
                        .rotation
                        .angle_between(self.local[b].rotation)
                },
                |(bend, _)| bend,
            );
            if length < 0.015 || rest_length < 0.015 || !rotation.is_finite() {
                return None;
            }
            response.update((rotation * 0.5).sin().clamp(0.0, 1.0));
            let along = (end - start) / length;
            let anatomical = map.rest_rotations[a].conjugate() * (map.basis * Vec3::Z * side);
            let fallback = self.worlds[a].transform_vector3(anatomical);
            let inward = elbow.map_or(fallback, |(bend, direction)| {
                let weight = ((bend - 0.05) / 0.30).clamp(0.0, 1.0);
                fallback
                    .normalize_or_zero()
                    .lerp(direction.normalize_or_zero(), weight)
            });
            let inward =
                (inward - along * inward.dot(along)).normalize_or(along.any_orthonormal_vector());
            Some((a, b, start, along, inward, length, rest_length, *response))
        })
        .collect();
        if spans.is_empty() {
            return;
        }

        let mut outputs = points.iter_mut().zip(firmness);
        for mesh in &self.meshes {
            let skin = mesh.skin.map(|id| &self.skins[id]);
            for (vertex, (point, local_firmness)) in mesh.vertices.iter().zip(&mut outputs) {
                let Some(skin) = skin else { continue };
                let position = *point;
                let mut displacement = Vec3::ZERO;
                for &(upper, lower, start, axis, inward, length, rest_length, response) in &spans {
                    let influence: f32 = vertex
                        .weights
                        .iter()
                        .filter_map(|&(palette, w)| {
                            let joint = skin.joints[palette];
                            if joint == upper {
                                Some(w)
                            } else if joint == lower {
                                Some(w * 0.20)
                            } else {
                                None
                            }
                        })
                        .sum();
                    if influence <= 0.0 {
                        continue;
                    }
                    let longitudinal = (position - start).dot(axis);
                    let u = longitudinal / length;
                    let envelope = (1.0 - ((u - 0.53) / 0.42).powi(2)).max(0.0).powi(2);
                    let radial = position - start - axis * longitudinal;
                    let facing = radial.normalize_or_zero().dot(inward);
                    let blend = ((facing + 0.32) / 0.64).clamp(0.0, 1.0);
                    let blend = blend * blend * (3.0 - 2.0 * blend);
                    let amplitude = influence * envelope;
                    let change = crate::rig::fiber_change(
                        radial,
                        axis,
                        (u - 0.53) * rest_length,
                        1.0 - response.flexor,
                        amplitude * blend,
                    ) + crate::rig::fiber_change(
                        radial,
                        axis,
                        (u - 0.53) * rest_length,
                        1.0 + response.extensor,
                        amplitude * (1.0 - blend),
                    );
                    displacement += change;
                    *local_firmness = (*local_firmness).max(response.firmness * amplitude);
                }
                *point += displacement.clamp_length_max(0.055);
            }
        }
    }

    pub fn evaluate_motion(
        &mut self,
        clip: Option<usize>,
        time: f32,
        offsets: &[Vec3],
        motion: Option<(&Retarget, &MotionPose)>,
    ) -> Vec<Vec3> {
        self.evaluate_with_drivers(clip, time, offsets, motion, &[])
    }

    pub fn breast_joints(&self) -> [Option<usize>; 2] {
        ["ktftissuer", "ktftissuel"].map(|name| {
            self.joint_ids.iter().copied().find(|&id| {
                motion::joint_name(&self.nodes[id].name) == name
                    && self.meshes.iter().any(|m| {
                        m.skin.is_some_and(|sk| {
                            self.skins[sk]
                                .joints
                                .iter()
                                .position(|&j| j == id)
                                .is_some_and(|slot| {
                                    m.vertices.iter().any(|v| {
                                        v.weights.iter().any(|&(k, w)| k == slot && w > 0.001)
                                    })
                                })
                        })
                    })
            })
        })
    }

    pub fn evaluate_with_drivers(
        &mut self,
        clip: Option<usize>,
        time: f32,
        offsets: &[Vec3],
        motion: Option<(&Retarget, &MotionPose)>,
        drivers: &[(usize, f32)],
    ) -> Vec<Vec3> {
        self.evaluate_weighted(clip, time, offsets, motion, drivers, &[])
    }

    // The slot indices are local to each mesh skin palette.
    pub fn tissue_bindings(&self, bones: [Option<usize>; 2]) -> Vec<Option<(usize, usize, f32)>> {
        let mut out = Vec::new();
        for mesh in &self.meshes {
            let pairs: Vec<_> = mesh
                .skin
                .into_iter()
                .flat_map(|s| {
                    let joints = &self.skins[s].joints;
                    bones.into_iter().flatten().filter_map(move |id| {
                        Some((
                            joints.iter().position(|&j| j == id)?,
                            joints
                                .iter()
                                .position(|&j| Some(j) == self.nodes[id].parent)?,
                        ))
                    })
                })
                .collect();
            for v in &mesh.vertices {
                let weight = |slot| {
                    v.weights
                        .iter()
                        .find(|(j, _)| *j == slot)
                        .map_or(0.0, |(_, w)| *w)
                };
                out.push(pairs.iter().find_map(|&(child, parent)| {
                    let c = weight(child);
                    let p = weight(parent);
                    (c > 0.0 && p > 0.0).then(|| (child, parent, c / (c + p)))
                }));
            }
        }
        out
    }

    pub fn evaluate_weighted(
        &mut self,
        clip: Option<usize>,
        time: f32,
        offsets: &[Vec3],
        motion: Option<(&Retarget, &MotionPose)>,
        drivers: &[(usize, f32)],
        adjustments: &[Option<(usize, usize, f32)>],
    ) -> Vec<Vec3> {
        let mut positions = Vec::new();
        self.evaluate_weighted_into(clip, time, offsets, motion, drivers, adjustments, &mut positions);
        positions
    }

    pub(crate) fn evaluate_pose_into(&mut self, offsets: &[Vec3], positions: &mut Vec<Vec3>) {
        self.evaluate_weighted_into(None, 0.0, offsets, None, &[], &[], positions);
    }

    fn evaluate_weighted_into(
        &mut self, clip: Option<usize>, time: f32, offsets: &[Vec3],
        motion: Option<(&Retarget, &MotionPose)>, drivers: &[(usize, f32)],
        adjustments: &[Option<(usize, usize, f32)>], positions: &mut Vec<Vec3>,
    ) {
        let chest_pose = if clip.is_none() && motion.is_none() {
            offsets.get(shoulder_weights::CAPTURED_LEFT_UPPER_ARM).copied()
        } else {
            None
        };
        self.update_captured_left_chest_transition(chest_pose);
        self.evaluated_weight_adjustments.clear();
        self.evaluated_weight_adjustments.extend_from_slice(adjustments);
        self.evaluated_translation.resize(self.nodes.len(), Vec3::ZERO);
        for (i, node) in self.nodes.iter().enumerate() {
            self.local[i] = node.rest;
            self.weights[i].copy_from_slice(&node.weights);
        }
        if let Some(clip) = clip.and_then(|index| self.clips.get(index)) {
            for track in &clip.tracks {
                self.pose_scratch.resize(track.width, 0.0);
                track.sample(time, &mut self.pose_scratch);
                let local = &mut self.local[track.node];
                match track.property {
                    Property::Translation => {
                        local.translation = Vec3::from_slice(&self.pose_scratch)
                    }
                    Property::Scale => local.scale = Vec3::from_slice(&self.pose_scratch),
                    Property::Rotation => {
                        let q = Quat::from_slice(&self.pose_scratch);
                        if q.length_squared() > 1.0e-10 {
                            local.rotation = q.normalize();
                        }
                    }
                    Property::MorphTargetWeights => {
                        self.weights[track.node].copy_from_slice(&self.pose_scratch)
                    }
                }
            }
        }
        if let Some((target, pose)) = motion {
            use JointRole::*;
            for (role, joint) in target.joints.iter().enumerate() {
                if let Some(id) = *joint {
                    let world = target.rest_rotations[id];
                    let basis_in_joint = world.conjugate() * target.basis;
                    let mut delta = pose.rotations[role];
                    if target.flip_forward {
                        delta = Quat::from_xyzw(delta.x, -delta.y, -delta.z, delta.w);
                    }
                    if role == LeftUpperArm as usize {
                        delta *= target.arm_alignment[0];
                    }
                    if role == RightUpperArm as usize {
                        delta *= target.arm_alignment[1];
                    }
                    // Forearm hinge axes follow the arm's calibration to a canonical T pose.
                    if role == LeftForearm as usize || role == RightForearm as usize {
                        let index = usize::from(role == RightForearm as usize);
                        let correction = target.arm_alignment[index];
                        delta = correction.conjugate() * delta * correction;
                    }
                    self.local[id].rotation *= basis_in_joint * delta * basis_in_joint.conjugate();
                    if role == Hips as usize {
                        let root = if target.flip_forward {
                            pose.root * Vec3::new(-1.0, 1.0, 1.0)
                        } else {
                            pose.root
                        };
                        let world_offset = target.basis * root * target.height;
                        let parent = self.nodes[id].parent;
                        // The preceding stage hasn't evaluated the new pose yet.
                        let mut parent_bind = Mat4::IDENTITY;
                        let mut node = parent;
                        while let Some(p) = node {
                            parent_bind = self.nodes[p].rest.matrix() * parent_bind;
                            node = self.nodes[p].parent;
                        }
                        self.local[id].translation +=
                            parent_bind.inverse().transform_vector3(world_offset);
                    }
                }
            }
        }
        for (transform, offset) in self.local.iter_mut().zip(&self.manual_translation_mm) {
            transform.translation += *offset * 0.001;
        }
        self.pose_rotations.resize(self.nodes.len(), Quat::IDENTITY);
        if clip.is_some() || motion.is_some() || !self.preserve_volume {
            self.clear_manual_arc_history();
        }
        if let Some(girdle) = &mut self.functional_girdle {
            girdle.reset();
        }
        let mut functional = self.functional_girdle.as_mut().filter(|girdle| {
            clip.is_none() && motion.is_none() && girdle.enabled()
        });
        let mut authored_arcs = self.authored_arcs.as_mut()
            .filter(|_| clip.is_none() && motion.is_none() && self.preserve_volume);
        for &id in &self.order {
            let mut local = self.local[id];
            if let Some(euler) = offsets.get(id) {
                let rad = *euler * (std::f32::consts::PI / 180.0);
                local.rotation *= Quat::from_euler(EulerRot::XYZ, rad.x, rad.y, rad.z);
            }
            if let Some(girdle) = &mut functional {
                girdle.joint(id, &self.worlds, &self.local, offsets, &mut local, self.world_units_per_ktf_unit);
            }
            let parent = self.nodes[id]
                .parent
                .map_or(Mat4::IDENTITY, |id| self.worlds[id]);
            self.pose_rotations[id] = local.rotation.normalize();
            self.evaluated_translation[id] = local.translation;
            if let Some(arcs) = &mut authored_arcs {
                let parent = self.nodes[id].parent.map_or(Quat::IDENTITY, |id| arcs.frames[id]);
                let continuous = arcs.observe(id, self.pose_rotations[id]);
                arcs.frames[id] = (parent * continuous).normalize();
            }
            self.worlds[id] = parent * local.matrix();
            if let Some((_, dy)) = drivers.iter().find(|(j, _)| *j == id) {
                self.worlds[id].w_axis.y += dy * self.world_units_per_ktf_unit;
            }
        }
        for (skin_id, (skin, palette)) in self.skins.iter().zip(&mut self.palettes).enumerate() {
            for (slot, ((&joint, &inverse), target)) in
                skin.joints.iter().zip(&skin.inverse_bind).zip(palette).enumerate()
            {
                *target = JointTransform::new(self.worlds[joint] * inverse);
                if let Some(arcs) = authored_arcs.as_deref() {
                    if let Some(bind) = arcs.bind_rotations[skin_id][slot] {
                        target.follow_authored_arc(arcs.frames[joint] * bind);
                    }
                }
            }
        }
        for channel in &mut self.shoulder_motion {
            let id = channel.joint;
            let rest = self.nodes[id].rest;
            channel.mix = directional_motion(
                rest.rotation.conjugate() * self.pose_rotations[id],
                rest.rotation.conjugate() * (self.local[id].translation - rest.translation),
                channel.axis,
                channel.inverse_length,
            );
        }
        self.refresh_driver_normals();
        positions.clear();
        positions.reserve(self.meshes.iter().map(|m| m.vertices.len()).sum());
        for mesh in &self.meshes {
            for vertex in &mesh.vertices {
                let source = vertex.rest
                    + self
                        .sculpt_offsets
                        .get(positions.len())
                        .copied()
                        .unwrap_or_default()
                    + vertex
                        .morphs
                        .iter()
                        .zip(&self.weights[mesh.node])
                        .map(|(p, w)| *p * *w)
                        .sum::<Vec3>();
                if let Some(&(child, parent, fraction)) =
                    adjustments.get(positions.len()).and_then(Option::as_ref)
                {
                    let skin = mesh.skin.expect("tissue skin");
                    let mut weights = vertex.skin_weights().to_vec();
                    let total: f32 = weights
                        .iter()
                        .filter(|(j, _)| *j == child || *j == parent)
                        .map(|(_, w)| *w)
                        .sum();
                    for (j, w) in &mut weights {
                        if *j == child {
                            *w = total * fraction;
                        }
                        if *j == parent {
                            *w = total * (1.0 - fraction);
                        }
                    }
                    let transform = blend_skin(
                        &self.palettes[skin],
                        &weights,
                        self.preserve_volume,
                        None,
                        self.continuous_half_turn,
                    );
                    positions.push(self.normalize_point(transform.transform_point3(source)));
                    continue;
                }
                let world = if !self.preserve_volume && vertex.directional.is_none() {
                    if let Some(skin) = mesh.skin.filter(|_| !vertex.weights.is_empty()) {
                        vertex
                            .skin_weights()
                            .iter()
                            .map(|&(joint, weight)| {
                                self.palettes[skin][joint].matrix.transform_point3(source) * weight
                            })
                            .sum()
                    } else {
                        self.worlds[mesh.node].transform_point3(source)
                    }
                } else {
                    self.transform(mesh, vertex).transform_point3(source)
                };
                positions.push(self.normalize_point(world));
            }
        }
        if let Some(girdle) = &self.functional_girdle {
            girdle.apply_attachments(&self.worlds, positions);
        }
    }
}

fn canonical_bits(value: f32) -> u32 {
    if value == 0.0 {
        0
    } else {
        value.to_bits()
    }
}

#[cfg(test)]
#[test]
fn directional_weights_preserve_the_pair_and_use_quaternion_sign_invariant_channels() {
    let pair = DirectionalPair {
        driver: 0,
        slots: [0, 1],
        total: 0.77,
        base: 0.5,
        response: [0.25, 0.55, 0.35, 0.45],
    };
    let q = Quat::from_rotation_y(std::f32::consts::PI);
    let measure = |q, t| directional_motion(q, t, Vec3::Y, 2.);
    assert_eq!(measure(q, Vec3::ZERO), measure(-q, Vec3::ZERO));
    assert_eq!(measure(Quat::IDENTITY, Vec3::ZERO), [0.; 4]);
    let weights = pair.weights(measure(q, Vec3::ZERO));
    assert!(weights[0] < pair.base * pair.total);
    assert!((weights.iter().sum::<f32>() - pair.total).abs() < 1e-6);
    assert!(measure(Quat::from_rotation_x(1.), Vec3::ZERO)[1] > 0.9 - 0.1);
    assert!(measure(Quat::IDENTITY, Vec3::Y)[2] > 0.95);
    assert!(measure(Quat::IDENTITY, Vec3::X)[3] > 0.95);
}

#[cfg(test)]
#[test]
fn manual_arc_lift_crosses_the_wrap_and_resets_for_a_direct_pose() {
    let mut state = None;
    let before = AuthoredArcs::lift(&mut state, Quat::from_rotation_y(179_f32.to_radians()));
    let principal = Quat::from_rotation_y((-179_f32).to_radians());
    let after = AuthoredArcs::lift(&mut state, principal);
    assert!(before.dot(after) > 0.999);
    assert!(after.dot(principal) < -0.999);
    state = None;
    assert_eq!(AuthoredArcs::lift(&mut state, principal), principal);
}

#[cfg(test)]
#[test]
fn authored_arc_is_continuous_through_half_turn_and_guards_cancellation() {
    let posed = |angle: f32| {
        let q = Quat::from_rotation_y(angle.to_radians());
        let mut palette = [JointTransform::new(Mat4::IDENTITY), JointTransform::new(Mat4::from_quat(q))];
        palette[0].follow_authored_arc(Quat::IDENTITY);
        palette[1].follow_authored_arc(q);
        blend_skin(&palette, &[(0, 0.5), (1, 0.5)], true, None, false)
            .transform_point3(Vec3::X)
    };
    assert!(posed(179.).distance(posed(181.)) < 0.020);
    assert!(posed(179.).length() > 0.999);
    assert!(posed(359.).distance(posed(361.)) < 0.020);
    assert!(posed(360.).distance(Vec3::X) < 1e-6);
    assert!(posed(179.).distance(posed(-181.)) > 1.9);
}

#[cfg(test)]
#[test]
fn optional_half_turn_blend_removes_the_dqs_branch_discontinuity() {
    let posed = |angle: f32, guarded| {
        let palette = [
            JointTransform::new(Mat4::IDENTITY),
            JointTransform::new(Mat4::from_rotation_y(angle.to_radians())),
        ];
        blend_skin(&palette, &[(0, 0.55), (1, 0.45)], true, None, guarded).transform_point3(Vec3::X)
    };
    assert!(posed(179.9, false).distance(posed(180.1, false)) > 1.);
    assert!(posed(179.9, true).distance(posed(180.1, true)) < 0.002);
}

#[cfg(test)]
#[test]
fn directional_skinning_preserves_a_common_rigid_motion() {
    let global =
        Mat4::from_rotation_translation(Quat::from_rotation_x(0.61), Vec3::new(-0.3, 0.8, 0.4));
    let transforms = [
        Mat4::IDENTITY,
        Mat4::from_rotation_translation(Quat::from_rotation_y(3.0), Vec3::X * 0.2),
    ];
    let weights = [(0, 0.27), (1, 0.73)];
    let pair = Some(([0, 1], [0.38, 0.62]));
    let point = Vec3::new(0.3, 0.1, -0.4);
    for turn_blend in [false, true] {
        let evaluate = |palette: &[JointTransform]| {
            blend_skin(palette, &weights, true, pair, turn_blend).transform_point3(point)
        };
        let local = evaluate(&transforms.map(JointTransform::new));
        let moved = evaluate(&transforms.map(|transform| JointTransform::new(global * transform)));
        assert!(global.transform_point3(local).distance(moved) < 1e-5);
    }
}

fn append_faces(
    mode: Mode,
    indices: &[u32],
    remap: &[usize],
    out: &mut Vec<Box<[usize]>>,
    mut attributes: impl FnMut([u32; 3]),
) -> Result<(), String> {
    let mut face = |indices: [u32; 3]| -> Result<(), String> {
        let [a, b, c] = indices.map(|id| remap.get(id as usize).copied());
        let (Some(a), Some(b), Some(c)) = (a, b, c) else {
            return Err("A triangle uses a vertex outside the mesh.".into());
        };
        if a != b && b != c && a != c {
            out.push(Box::new([a, b, c]));
            attributes(indices);
        }
        Ok(())
    };
    match mode {
        Mode::Triangles => {
            if indices.len() % 3 != 0 {
                return Err("Invalid triangle index count.".into());
            }
            for ids in indices.chunks_exact(3) {
                face([ids[0], ids[1], ids[2]])?;
            }
        }
        Mode::TriangleStrip => {
            for (i, ids) in indices.windows(3).enumerate() {
                if i % 2 == 0 {
                    face([ids[0], ids[1], ids[2]])?;
                } else {
                    face([ids[1], ids[0], ids[2]])?;
                }
            }
        }
        Mode::TriangleFan => {
            if let Some((&first, tail)) = indices.split_first() {
                for pair in tail.windows(2) {
                    face([first, pair[0], pair[1]])?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn with_converted_fbx<T>(
    source: &Path,
    read: impl FnOnce(&Path) -> Result<T, String>,
) -> Result<T, String> {
    let blender = std::env::var_os("KTF_BLENDER")
        .unwrap_or_else(|| OsString::from(r"D:\блендар\blender.exe"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("work")
        .join("fbx-import");
    std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let folder = root.join(format!("{}-{nonce}", std::process::id()));
    std::fs::create_dir(&folder).map_err(|e| e.to_string())?;
    let target = folder.join("converted.glb");
    let mut command = Command::new(blender);
    command
        .env("TEMP", &folder)
        .env("TMP", &folder)
        .env("BLENDER_USER_RESOURCES", &folder)
        .args([
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            "--python-expr",
            include_str!("../tools/convert_rig_fbx.py"),
            "--",
        ])
        .arg(source)
        .arg(&target);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let result = match command.output() {
        Ok(output) if output.status.success() && target.is_file() => read(&target),
        Ok(output) => {
            let errors = format!(
                "{}\n{}",
                String::from_utf8_lossy(&output.stderr),
                String::from_utf8_lossy(&output.stdout)
            );
            let last_lines: Vec<_> = errors
                .lines()
                .filter(|line| !line.trim().is_empty())
                .rev()
                .take(6)
                .collect();
            Err(format!(
                "Blender could not convert the FBX.\n{}",
                last_lines.into_iter().rev().collect::<Vec<_>>().join("\n")
            ))
        }
        Err(error) => Err(format!(
            "Could not start Blender for FBX import: {error}. Set KTF_BLENDER to blender.exe."
        )),
    };
    let _ = std::fs::remove_file(&target);
    let _ = std::fs::remove_dir(&folder);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn fixture() -> Vec<u8> {
        let mut bin = Vec::new();
        let append = |bin: &mut Vec<u8>, floats: &[f32]| {
            for value in floats {
                bin.extend(value.to_le_bytes());
            }
        };
        append(&mut bin, &[0., 0., 0., 2., 0., 0., 2., 1., 0., 0., 1., 0.]);
        bin.extend([0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        append(
            &mut bin,
            &[
                1., 0., 0., 0., 1., 0., 0., 0., 0.5, 0.5, 0., 0., 1., 0., 0., 0.,
            ],
        );
        append(&mut bin, &Mat4::IDENTITY.to_cols_array());
        append(&mut bin, &Mat4::from_translation(-Vec3::X).to_cols_array());
        append(&mut bin, &[0., 1.]);
        append(&mut bin, &[1., 0., 0., 1., 1., 0.]);
        append(
            &mut bin,
            &[0., 0., 0.4, 0., 0., 0.4, 0., 0., 0.4, 0., 0., 0.4],
        );
        append(&mut bin, &[0., 1.]);
        bin.extend([0, 1, 2, 0, 2, 3, 0, 0]);
        let json = r#"{
            "asset":{"version":"2.0"},
            "scene":0,"scenes":[{"nodes":[0,2]}],
            "nodes":[{"name":"Root","children":[1]},
                     {"name":"Tip","translation":[1,0,0]},
                     {"name":"Skin","translation":[10,0,0],"mesh":0,"skin":0}],
            "skins":[{"joints":[0,1],"inverseBindMatrices":3}],
            "meshes":[{"weights":[0],"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},
                       "indices":8,"targets":[{"POSITION":6}]}]}],
            "animations":[{"name":"Bend","channels":[{"sampler":0,"target":{"node":1,"path":"translation"}},
                {"sampler":1,"target":{"node":2,"path":"weights"}}],
                "samplers":[{"input":4,"output":5},{"input":4,"output":7}]}],
            "buffers":[{"byteLength":352}],
            "bufferViews":[
                {"buffer":0,"byteOffset":0,"byteLength":48},
                {"buffer":0,"byteOffset":48,"byteLength":16},
                {"buffer":0,"byteOffset":64,"byteLength":64},
                {"buffer":0,"byteOffset":128,"byteLength":128},
                {"buffer":0,"byteOffset":256,"byteLength":8},
                {"buffer":0,"byteOffset":264,"byteLength":24},
                {"buffer":0,"byteOffset":288,"byteLength":48},
                {"buffer":0,"byteOffset":336,"byteLength":8},
                {"buffer":0,"byteOffset":344,"byteLength":6}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0],"max":[2,1,0]},
                {"bufferView":1,"componentType":5121,"count":4,"type":"VEC4"},
                {"bufferView":2,"componentType":5126,"count":4,"type":"VEC4"},
                {"bufferView":3,"componentType":5126,"count":2,"type":"MAT4"},
                {"bufferView":4,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
                {"bufferView":5,"componentType":5126,"count":2,"type":"VEC3"},
                {"bufferView":6,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0.4],"max":[0,0,0.4]},
                {"bufferView":7,"componentType":5126,"count":2,"type":"SCALAR"},
                {"bufferView":8,"componentType":5121,"count":6,"type":"SCALAR"}
            ]
        }"#;
        assert_eq!(bin.len(), 352);
        let mut json = json.as_bytes().to_vec();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut glb = b"glTF".to_vec();
        glb.extend(2_u32.to_le_bytes());
        glb.extend((28 + json.len() as u32 + bin.len() as u32).to_le_bytes());
        glb.extend((json.len() as u32).to_le_bytes());
        glb.extend(b"JSON");
        glb.extend(json);
        glb.extend((bin.len() as u32).to_le_bytes());
        glb.extend(b"BIN\0");
        glb.extend(bin);
        glb
    }

    #[test]
    #[ignore = "requires KTF_CONTACT_MODEL"]
    fn imported_chest_surface_has_bilateral_soft_regions() {
        let path = std::env::var_os("KTF_CONTACT_MODEL").unwrap();
        let (rig, surface) = ImportedRig::load(std::path::Path::new(&path)).unwrap();
        let map = rig.retarget();
        let hip =
            rig.normalize_point(map.rest_points[map.joints[JointRole::Hips as usize].unwrap()]);
        let weights = rig.chest_softness(&map, &surface.rest);
        let mut counts = [0; 2];
        for (&p, w) in surface.rest.iter().zip(weights) {
            let q = map.basis.conjugate() * (p - hip);
            if w > 0.35 {
                assert!(q.z > 0.0);
                counts[usize::from(q.x > 0.0)] += 1;
            }
        }
        println!("chest vertices above 0.35: {counts:?}");
        assert!(counts.iter().all(|&n| n > 10));
    }
    #[test]
    fn library_floor_preserves_authored_flight_and_moves_the_skeleton_with_the_mesh() {
        let (mut rig, surface) = ImportedRig::motion_sample().unwrap();
        let map = rig.retarget();
        let sprint = motion::library_clips()
            .iter()
            .find(|clip| clip.name == "Sprint")
            .unwrap();
        let floor = surface
            .rest
            .iter()
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min);
        let height = map.height / rig.world_units_per_ktf_unit;
        let mut grounded = 0;
        let mut airborne = 0;
        let hips = map.joints[JointRole::Hips as usize].unwrap();
        for frame in 0..=sprint.last_frame() {
            let mut points =
                rig.evaluate_motion(None, 0.0, &[], Some((&map, sprint.sample(frame))));
            let old_root = rig.worlds[hips].w_axis;
            let old_point = points[0];
            let clearance = sprint.ground_clearance(frame).unwrap();
            rig.align_library_floor(&map, &mut points, &surface.rest, clearance);
            let sole = points
                .iter()
                .zip(&surface.rest)
                .filter_map(|(p, rest)| (rest.y < floor + height * 0.14).then_some(p.y))
                .fold(f32::INFINITY, f32::min);
            assert!((sole - floor - clearance * height).abs() < 1e-5);
            let root_move =
                (rig.worlds[hips].w_axis - old_root).truncate() / rig.world_units_per_ktf_unit;
            assert!(root_move.distance(points[0] - old_point) < 1e-5);
            grounded += usize::from(clearance < 0.002);
            airborne += usize::from(clearance > 0.016);
        }
        assert!(grounded > 3 && airborne > 3);
        assert!(sprint.loops_by_default());
        assert!(!motion::library_clips()
            .iter()
            .find(|clip| clip.name == "Jump landing")
            .unwrap()
            .loops_by_default());
    }

    #[test]
    fn imports_embedded_material_channels_and_color_factors() {
        use image::ImageEncoder;
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(&[47, 110, 201, 255], 1, 1, image::ExtendedColorType::Rgba8)
            .unwrap();
        let json = format!(
            r#"{{
            "asset":{{"version":"2.0"}},
            "buffers":[{{"byteLength":{size}}}],
            "bufferViews":[{{"buffer":0,"byteLength":{size}}}],
            "images":[{{"bufferView":0,"mimeType":"image/png"}}],
            "textures":[{{"source":0}}],
            "materials":[{{"alphaMode":"MASK","alphaCutoff":0.3,
                "normalTexture":{{"index":0,"scale":0.8}},
                "emissiveTexture":{{"index":0}},
                "pbrMetallicRoughness":{{"baseColorFactor":[0.2,0.4,0.8,1.0],
                "baseColorTexture":{{"index":0}},"metallicRoughnessTexture":{{"index":0}},
                "metallicFactor":0.2,"roughnessFactor":0.6}}}}]
        }}"#,
            size = png.len()
        );
        let gltf = gltf::Gltf::from_slice(json.as_bytes()).unwrap();
        let appearance = read_materials(&gltf.document, None, &[gltf::buffer::Data(png)]);
        assert!(appearance.warnings.is_empty());
        assert_eq!(
            appearance.images[0].as_ref().unwrap().as_raw(),
            &[47, 110, 201, 255]
        );
        let material = &appearance.materials[0];
        assert_eq!(
            material.textures,
            [Some(0), Some(0), Some(0), None, Some(0)]
        );
        assert_eq!(material.base, [0.2, 0.4, 0.8, 1.0]);
        assert_eq!(material.pbr, [0.6, 0.2, 0.8, 0.3]);
    }

    #[test]
    fn retarget_preserves_motion_on_a_rotated_skeleton_with_a_manual_role() {
        use crate::motion::Motion;
        let (mut rig, _) = ImportedRig::motion_sample().unwrap();
        let original = rig.retarget();
        let hips = original.joints[JointRole::Hips as usize].unwrap();
        let thigh = original.joints[JointRole::LeftThigh as usize].unwrap();
        let shin = original.joints[JointRole::LeftShin as usize].unwrap();
        let pose = Motion::Walk.sample(20);
        rig.evaluate_motion(None, 0.0, &[], Some((&original, &pose)));
        let original_segment =
            rig.worlds[shin].w_axis.truncate() - rig.worlds[thigh].w_axis.truncate();

        let orientation = Quat::from_rotation_x(1.03) * Quat::from_rotation_z(0.36);
        rig.nodes[hips].rest.rotation = orientation;
        rig.nodes[thigh].name = "upper_segment_47".into();
        let mut target = rig.retarget();
        assert_eq!(target.joints[JointRole::LeftThigh as usize], None);
        target.set_joint(JointRole::LeftThigh, Some(thigh));
        rig.evaluate_motion(None, 0.0, &[], Some((&target, &pose)));
        let rotated_segment =
            rig.worlds[shin].w_axis.truncate() - rig.worlds[thigh].w_axis.truncate();
        assert!(rotated_segment.distance(orientation * original_segment) < 1e-5);
        assert!(rotated_segment.length().abs() > 0.35);
    }

    #[test]
    fn reads_hierarchy_weights_animation_and_morphs() {
        let (mut rig, surface) = ImportedRig::load_document(
            gltf::Gltf::from_slice(&fixture()).unwrap(),
            None,
            "Fixture".into(),
        )
        .unwrap();
        assert_eq!(surface.rest.len(), 4);
        assert_eq!(surface.body_faces.len(), 2);
        assert_eq!(rig.joint_ids.len(), 2);
        assert_eq!(rig.skin_count, 1);
        assert_eq!(rig.joint_label(1), "Root / Tip");
        let pose = rig.evaluate(Some(0), 0.5, &[]);
        let scale = rig.world_units_per_ktf_unit;
        assert!(((pose[0] - surface.rest[0]) * scale).distance(Vec3::new(0., 0., 0.2)) < 1e-5);
        assert!(((pose[1] - surface.rest[1]) * scale).distance(Vec3::new(0., 0.5, 0.2)) < 1e-5);
        assert!(((pose[2] - surface.rest[2]) * scale).distance(Vec3::new(0., 0.25, 0.2)) < 1e-5);
        let rotated = rig.evaluate(None, 0.0, &[Vec3::ZERO, Vec3::Z * 90.0]);
        assert!(((rotated[1] - surface.rest[1]) * scale).distance(Vec3::new(-1., 1., 0.)) < 1e-5);
        assert_eq!(rotated[0], surface.rest[0]);
    }

    #[test]
    fn manual_knee_rotation_activates_only_nearby_skin_fold_zones() {
        let (mut rig, _) = ImportedRig::motion_sample().unwrap();
        let map = rig.retarget();
        let joint = map.joints[JointRole::LeftShin as usize].unwrap();
        let mut offsets = vec![Vec3::ZERO; rig.node_count()];
        let resting = rig.evaluate(None, 0.0, &offsets);
        let mut zones = Vec::new();
        rig.animation_fold_zones(&map, &resting, &mut zones);
        assert!(zones.iter().all(|&z| z == 0.0));

        offsets[joint] = Vec3::X * 80.0;
        let bent = rig.evaluate(None, 0.0, &offsets);
        rig.animation_fold_zones(&map, &bent, &mut zones);
        let active = zones.iter().filter(|&&z| z > 0.005).count();
        assert!(
            active > 5 && active < zones.len() / 2,
            "active vertices: {active}"
        );
    }

    #[test]
    fn preserve_volume_unit_rotations_do_not_shrink_the_bend() {
        let pivot = Vec3::new(0.5, 2.0, 0.2);
        let turn = Mat4::from_translation(pivot)
            * Mat4::from_rotation_z(120.0_f32.to_radians())
            * Mat4::from_translation(-pivot);
        let palette = [
            JointTransform::new(Mat4::IDENTITY),
            JointTransform::new(turn),
        ];
        let weights = [(0, 0.5), (1, 0.5)];
        let linear = skin_transform(&palette, &weights, false);
        let volume = skin_transform(&palette, &weights, true);
        assert!((linear.transform_vector3(Vec3::X).length() - 0.5).abs() < 1.0e-5);
        assert!((volume.transform_vector3(Vec3::X).length() - 1.0).abs() < 1.0e-5);
        assert!(volume.transform_point3(pivot).distance(pivot) < 1.0e-5);
    }

    #[test]
    fn sculpted_fold_returns_with_the_same_imported_pose() {
        let (mut rig, surface) = ImportedRig::load_document(
            gltf::Gltf::from_slice(&fixture()).unwrap(),
            None,
            "Fixture".into(),
        )
        .unwrap();
        let mut sculpt = crate::sculpt::Sculpt::default();
        sculpt.bind(&surface, rig.sculpt_signature(), rig.joint_ids.len());
        let key = [Vec3::ZERO, Vec3::Z * 90.0];
        let posed = rig.evaluate(None, 0.0, &key);
        let wanted = Vec3::X * 0.17;
        let local = rig.unpose_sculpt(&[(1, wanted)]).unwrap();
        sculpt.record_driver(rig.driver_pose(), &local);
        rig.set_drivers(&sculpt.drivers, sculpt.driver_radius);
        assert_eq!(rig.evaluate(None, 0.0, &[]), surface.rest);
        let corrected = rig.evaluate(None, 0.0, &key);
        assert_eq!(corrected, posed);
        assert!(rig.driver_normals[1].distance(wanted) < 1.0e-5);
        assert_eq!(rig.driver_normals[0], Vec3::ZERO);
    }

    #[test]
    fn samples_step_and_cubic_curve_and_clamps_at_boundaries() {
        let mut track = Track {
            node: 0,
            property: Property::MorphTargetWeights,
            interpolation: Interpolation::CubicSpline,
            width: 1,
            times: vec![1.0, 3.0],
            values: vec![0.0, 0.0, 2.0, 0.0, 1.0, 0.0],
        };
        let mut output = [0.0];
        track.sample(2.0, &mut output);
        assert_eq!(output[0], 1.0);
        track.sample(0.0, &mut output);
        assert_eq!(output[0], 0.0);
        track.interpolation = Interpolation::Step;
        track.values = vec![4.0, 9.0];
        track.sample(2.0, &mut output);
        assert_eq!(output[0], 4.0);
        track.sample(3.0, &mut output);
        assert_eq!(output[0], 9.0);
    }
}
