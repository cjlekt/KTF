use glam::{Quat, Vec3};

pub const FPS: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    Walk,
    Run,
    Squat,
    Curl,
    Reach,
    Twist,
    Stop,
    Repeat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum JointRole {
    Hips,
    Spine,
    LeftThigh,
    RightThigh,
    LeftShin,
    RightShin,
    LeftFoot,
    RightFoot,
    LeftUpperArm,
    RightUpperArm,
    LeftForearm,
    RightForearm,
}

pub const ROLES: [(JointRole, &str, &[&str]); 12] = [
    (JointRole::Hips, "Hips", &["hips", "pelvis", "hip"]),
    (
        JointRole::Spine,
        "Spine",
        &["spine", "spine01", "spine1", "abdomen"],
    ),
    (
        JointRole::LeftThigh,
        "Left thigh",
        &["leftupleg", "leftupperleg", "thighl", "lthigh", "leftthigh"],
    ),
    (
        JointRole::RightThigh,
        "Right thigh",
        &[
            "rightupleg",
            "rightupperleg",
            "thighr",
            "rthigh",
            "rightthigh",
        ],
    ),
    (
        JointRole::LeftShin,
        "Left shin",
        &[
            "leftleg",
            "leftlowerleg",
            "calfl",
            "lcalf",
            "shinl",
            "lshin",
            "leftshin",
        ],
    ),
    (
        JointRole::RightShin,
        "Right shin",
        &[
            "rightleg",
            "rightlowerleg",
            "calfr",
            "rcalf",
            "shinr",
            "rshin",
            "rightshin",
        ],
    ),
    (
        JointRole::LeftFoot,
        "Left foot",
        &["leftfoot", "footl", "lfoot", "leftankle"],
    ),
    (
        JointRole::RightFoot,
        "Right foot",
        &["rightfoot", "footr", "rfoot", "rightankle"],
    ),
    (
        JointRole::LeftUpperArm,
        "Left upper arm",
        &[
            "leftarm",
            "leftupperarm",
            "upperarml",
            "lupperarm",
            "upperarml01",
        ],
    ),
    (
        JointRole::RightUpperArm,
        "Right upper arm",
        &[
            "rightarm",
            "rightupperarm",
            "upperarmr",
            "rupperarm",
            "upperarmr01",
        ],
    ),
    (
        JointRole::LeftForearm,
        "Left forearm",
        &[
            "leftforearm",
            "leftlowerarm",
            "forearml",
            "lowerarml",
            "lforearm",
        ],
    ),
    (
        JointRole::RightForearm,
        "Right forearm",
        &[
            "rightforearm",
            "rightlowerarm",
            "forearmr",
            "lowerarmr",
            "rforearm",
        ],
    ),
];

pub const ROLE_COUNT: usize = ROLES.len();

pub struct MotionPose {
    pub rotations: [Quat; ROLE_COUNT],
    // Fractions of the character's rest height in the rig's anatomical frame.
    pub root: Vec3,
}

impl Motion {
    pub const ALL: [Self; 8] = [
        Self::Walk,
        Self::Run,
        Self::Squat,
        Self::Curl,
        Self::Reach,
        Self::Twist,
        Self::Stop,
        Self::Repeat,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Walk => "Walk",
            Self::Run => "Run",
            Self::Squat => "Squat",
            Self::Curl => "Arm curl",
            Self::Reach => "Overhead reach",
            Self::Twist => "Torso twist",
            Self::Stop => "Sudden stop",
            Self::Repeat => "Joint repetitions",
        }
    }

    pub fn frames(self) -> u32 {
        match self {
            Self::Walk => 72,
            Self::Run => 42,
            Self::Squat => 180,
            Self::Curl => 144,
            Self::Reach => 168,
            Self::Twist => 144,
            Self::Stop => 144,
            Self::Repeat => 180,
        }
    }

    pub fn sample(self, frame: u32) -> MotionPose {
        use JointRole::*;
        let progress = (frame % self.frames()) as f32 / self.frames() as f32;
        let phase = std::f32::consts::TAU * progress;
        let mut pose = MotionPose {
            rotations: [Quat::IDENTITY; ROLE_COUNT],
            root: Vec3::ZERO,
        };
        let mut turn = |role: JointRole, x: f32, y: f32, z: f32| {
            pose.rotations[role as usize] = Quat::from_euler(
                glam::EulerRot::XYZ,
                x.to_radians(),
                y.to_radians(),
                z.to_radians(),
            );
        };
        match self {
            Self::Walk | Self::Run => {
                let running = self == Self::Run;
                let stride = if running { 45.0 } else { 28.0 };
                let (sin, cos) = phase.sin_cos();
                for (sign, thigh, shin, foot, arm, forearm) in [
                    (
                        1.0,
                        LeftThigh,
                        LeftShin,
                        LeftFoot,
                        LeftUpperArm,
                        LeftForearm,
                    ),
                    (
                        -1.0,
                        RightThigh,
                        RightShin,
                        RightFoot,
                        RightUpperArm,
                        RightForearm,
                    ),
                ] {
                    let swing = cos * sign;
                    let recovery = (sin * sign + 0.15).max(0.0).powi(2);
                    let knee = (if running {
                        15.0 + 75.0 * recovery
                    } else {
                        6.0 + 45.0 * recovery
                    })
                    .min(121.0);
                    turn(thigh, -stride * swing, 0.0, 1.6 * sign);
                    turn(shin, knee, 0.0, 0.0);
                    turn(foot, -0.31 * knee + swing * 11.0, 0.0, 0.0);
                    turn(arm, stride * 0.72 * swing, 0.0, -63.0 * sign);
                    turn(
                        forearm,
                        0.0,
                        -sign * ((if running { 75.0 } else { 20.0 }) - swing * 11.0),
                        0.0,
                    );
                }
                turn(Hips, if running { 8.0 } else { 2.0 }, cos * 6.0, sin * 3.0);
                turn(
                    Spine,
                    if running { 7.0 } else { 2.0 },
                    -cos * 9.0,
                    -sin * 2.0,
                );
                pose.root = Vec3::new(
                    sin * 0.016,
                    -(if running { 0.045 } else { 0.025 }) * sin.powi(2),
                    0.0,
                );
            }
            Self::Squat => {
                let depth = 0.5 - 0.5 * phase.cos();
                for (sign, thigh, shin, foot, arm) in [
                    (1.0, LeftThigh, LeftShin, LeftFoot, LeftUpperArm),
                    (-1.0, RightThigh, RightShin, RightFoot, RightUpperArm),
                ] {
                    turn(thigh, -69.0 * depth, 6.0 * sign * depth, 4.0 * sign * depth);
                    turn(shin, 101.0 * depth, 0.0, 0.0);
                    turn(foot, -32.0 * depth, 0.0, 0.0);
                    turn(arm, -48.0 * depth, 0.0, -63.0 * sign);
                }
                turn(Spine, 24.0 * depth, 0.0, 0.0);
                pose.root = Vec3::new(0.0, -0.22 * depth, -0.035 * depth);
            }
            Self::Twist => {
                let twist = phase.sin() * 35.0;
                turn(Hips, 0.0, twist * 0.13, 0.0);
                turn(Spine, 0.0, twist, 0.0);
                turn(LeftUpperArm, 0.0, 0.0, -68.0);
                turn(RightUpperArm, 0.0, 0.0, 68.0);
            }
            Self::Stop => {
                let mut running = Self::Run.sample(frame);
                let rise = (progress / 0.18).clamp(0.0, 1.0);
                let brake = ((progress - 0.54) / 0.095).clamp(0.0, 1.0);
                let amount = rise * (1.0 - brake * brake * (3.0 - 2.0 * brake));
                for rotation in &mut running.rotations {
                    *rotation = Quat::IDENTITY.slerp(*rotation, amount);
                }
                running.root *= amount;
                return running;
            }
            Self::Curl | Self::Reach | Self::Repeat => {
                let cadence = if self == Self::Repeat { 3.0 } else { 1.0 };
                let amount = 0.5 - 0.5 * (phase * cadence).cos();
                for (sign, arm, forearm) in [
                    (1.0, LeftUpperArm, LeftForearm),
                    (-1.0, RightUpperArm, RightForearm),
                ] {
                    if self != Self::Reach {
                        turn(arm, -7.0 * amount, 0.0, -68.0 * sign);
                        turn(forearm, 0.0, -120.0 * amount * sign, 0.0);
                    } else {
                        turn(arm, -8.0 * amount, 0.0, sign * (-60.0 + 128.0 * amount));
                        turn(forearm, 0.0, -15.0 * (1.0 - amount) * sign, 0.0);
                    }
                }
            }
        }
        pose
    }
}

pub fn joint_name(name: &str) -> String {
    name.rsplit([':', '|', '/'])
        .next()
        .unwrap_or(name)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

pub fn find_roles<'a>(
    joints: impl IntoIterator<Item = (usize, &'a str)>,
) -> [Option<usize>; ROLE_COUNT] {
    let joints: Vec<_> = joints
        .into_iter()
        .map(|(id, name)| (id, joint_name(name)))
        .collect();
    ROLES.map(|(_, _, aliases)| {
        joints
            .iter()
            .min_by_key(|(_, name)| {
                if aliases.contains(&name.as_str()) {
                    0
                } else if ["mixamorig", "bip001", "bip01", "def", "bip", "ccbase"]
                    .iter()
                    .any(|prefix| {
                        name.strip_prefix(prefix)
                            .is_some_and(|tail| aliases.contains(&tail))
                    })
                {
                    1
                } else {
                    2
                }
            })
            .filter(|(_, name)| {
                aliases.contains(&name.as_str())
                    || ["mixamorig", "bip001", "bip01", "def", "bip", "ccbase"]
                        .iter()
                        .any(|prefix| {
                            name.strip_prefix(prefix)
                                .is_some_and(|tail| aliases.contains(&tail))
                        })
            })
            .map(|(id, _)| *id)
    })
}

pub struct LibraryClip {
    pub name: String,
    frames: Vec<MotionPose>,
    clearances: Vec<f32>,
}

impl LibraryClip {
    pub fn last_frame(&self) -> u32 {
        (self.frames.len() - 1) as u32
    }

    pub fn loops_by_default(&self) -> bool {
        !matches!(
            self.name.as_str(),
            "Jump takeoff" | "Jump landing" | "Sit down" | "Stand up"
        )
    }

    pub fn ground_clearance(&self, frame: u32) -> Option<f32> {
        // The airborne-only loop has no planted foot and is intended to follow external jump motion.
        (self.name != "Jump airborne")
            .then(|| self.clearances[frame.min(self.last_frame()) as usize])
    }

    pub fn sample(&self, frame: u32) -> &MotionPose {
        &self.frames[frame.min(self.last_frame()) as usize]
    }
}

pub fn library_clips() -> &'static [LibraryClip] {
    static CLIPS: std::sync::OnceLock<Vec<LibraryClip>> = std::sync::OnceLock::new();
    CLIPS.get_or_init(|| {
        let bytes = include_bytes!("../assets/kinemiq-motion.ktfanim");
        assert_eq!(&bytes[..8], b"KTFMOV02");
        let mut cursor = 8;
        let mut read = |n: usize| {
            let next = &bytes[cursor..cursor + n];
            cursor += n;
            next
        };
        let total = u32::from_le_bytes(read(4).try_into().unwrap());
        (0..total)
            .map(|_| {
                let label_bytes = read(1)[0] as usize;
                let frame_count = u32::from_le_bytes(read(4).try_into().unwrap());
                let name = std::str::from_utf8(read(label_bytes)).unwrap().to_owned();
                let mut clearances = Vec::with_capacity(frame_count as usize);
                let frames = (0..frame_count)
                    .map(|_| {
                        let mut number = || f32::from_le_bytes(read(4).try_into().unwrap());
                        let rotations = std::array::from_fn(|_| {
                            Quat::from_xyzw(number(), number(), number(), number()).normalize()
                        });
                        let root = Vec3::new(number(), number(), number());
                        clearances.push(number());
                        MotionPose { rotations, root }
                    })
                    .collect();
                LibraryClip {
                    name,
                    frames,
                    clearances,
                }
            })
            .collect()
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Preset(Motion),
    File(usize),
    Library(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layers {
    pub muscle: bool,
    pub soft: bool,
    pub skin: bool,
    pub dsn: bool,
}

impl Default for Layers {
    fn default() -> Self {
        Self {
            muscle: true,
            soft: true,
            skin: true,
            dsn: true,
        }
    }
}

#[derive(Default)]
pub struct TissueHistory {
    last_support: Vec<Vec3>,
    offset: Vec<Vec3>,
}

impl TissueHistory {
    pub fn reset(&mut self) {
        self.last_support.clear();
        self.offset.clear();
    }

    pub fn follow(&mut self, support: &mut [Vec3], zones: &[f32]) {
        if self.last_support.len() != support.len() {
            self.last_support = support.to_vec();
            self.offset.resize(support.len(), Vec3::ZERO);
            return;
        }
        for (((point, previous), offset), &zone) in support
            .iter_mut()
            .zip(&mut self.last_support)
            .zip(&mut self.offset)
            .zip(zones)
        {
            let lag = ((*previous - *point) * (0.32 + 0.36 * zone))
                .clamp_length_max(0.010 + 0.015 * zone);
            *previous = *point;
            *offset = offset.lerp(lag, 0.38);
            *point += *offset;
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct MusclePair {
    last_bend: Option<f32>,
    pub flexor: f32,
    pub extensor: f32,
    pub firmness: f32,
}

impl MusclePair {
    pub fn update(&mut self, bend: f32) {
        let previous = self.last_bend.replace(bend);
        let speed = previous
            .map_or(0.0, |old| (bend - old) * FPS as f32)
            .clamp(-6.0, 6.0);
        // Passive length and estimated effort are separate. Native files don't specify external load.
        let shortening = bend * (0.14 + 0.016 * speed.max(0.0));
        let lengthening = bend * (0.11 - 0.008 * (-speed).max(0.0));
        let coactivation = (0.12 + 0.05 * bend + 0.025 * speed.abs()).min(0.35);
        let target_firmness = coactivation + 0.24 * bend + 0.025 * speed.abs();
        if previous.is_none() {
            self.flexor = shortening;
            self.extensor = lengthening;
            self.firmness = target_firmness;
        } else {
            self.flexor += (shortening - self.flexor) * 0.26;
            self.extensor += (lengthening - self.extensor) * 0.23;
            self.firmness += (target_firmness - self.firmness) * 0.25;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bundled_clips_include_moving_finite_library_samples() {
        let clips = library_clips();
        for name in [
            "Walk",
            "Jog",
            "Sprint",
            "Jump takeoff",
            "Jump airborne",
            "Jump landing",
        ] {
            let clip = clips.iter().find(|clip| clip.name == name).unwrap();
            assert!(clip.last_frame() > 10);
            assert_ne!(
                clip.sample(0).rotations,
                clip.sample(clip.last_frame() / 3).rotations
            );
            assert!(clip
                .frames
                .iter()
                .all(|frame| frame.root.is_finite()
                    && frame.rotations.iter().all(|q| q.is_normalized())));
        }
    }

    #[test]
    fn presets_close_exactly_and_move_between_frames() {
        for motion in Motion::ALL {
            let start = motion.sample(0);
            assert_eq!(start.rotations, motion.sample(motion.frames()).rotations);
            assert_ne!(
                start.rotations,
                motion.sample(motion.frames() / 5).rotations
            );
        }
    }
    #[test]
    fn finds_multiple_naming_styles_and_ignores_twist_bones() {
        let found = find_roles([
            (2, "mixamorig:LeftUpLeg"),
            (3, "DEF-forearm.R"),
            (4, "LeftForeArmTwist"),
            (5, "Bip01 Pelvis"),
        ]);
        assert_eq!(found[JointRole::LeftThigh as usize], Some(2));
        assert_eq!(found[JointRole::RightForearm as usize], Some(3));
        assert_eq!(found[JointRole::LeftForearm as usize], None);
        assert_eq!(found[JointRole::Hips as usize], Some(5));
    }
}
