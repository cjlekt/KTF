use glam::Vec3;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const LEVEL_COUNT: usize = 4;
pub(super) const ADAPTIVE: u8 = 3;
pub(super) const AFR: u8 = 4;
pub(super) const AFR_V2: u8 = 5;
pub(super) const AFR_V3: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Humerus,
    Scapula,
    Clavicle,
    RibCage,
    Rib,
}

impl Kind {
    pub const ALL: [Self; 4] = [Self::Humerus, Self::Scapula, Self::Clavicle, Self::RibCage];
    pub fn name(self) -> &'static str {
        match self {
            Self::Humerus => "Плечевая кость",
            Self::Scapula => "Лопатка",
            Self::Clavicle => "Ключица",
            Self::RibCage => "Грудная клетка",
            Self::Rib => "Правое VII ребро",
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            Self::Humerus => "humerus",
            Self::Scapula => "scapula",
            Self::Clavicle => "clavicle",
            Self::RibCage => "rib_cage",
            Self::Rib => "rib",
        }
    }
    pub fn bilateral(self) -> bool {
        matches!(self, Self::Humerus | Self::Scapula | Self::Clavicle)
    }
}

#[derive(Clone, Deserialize)]
pub(super) struct Landmark {
    pub name: String,
    pub center: [f32; 3],
    pub surface: String,
    pub connects: String,
    #[serde(skip)]
    pub faces: Vec<usize>,
}

#[derive(Clone, Deserialize)]
pub(super) struct Stats {
    pub vertices: usize,
    pub quads: usize,
    pub triangle_faces: usize,
    pub triangles: usize,
    pub mean_mm: f32,
    pub p95_mm: f32,
    pub max_sample_mm: f32,
    pub area_m2: f32,
    pub sum_closed_volume_m3: f32,
    pub closed_components: usize,
    pub source_components: usize,
}

#[derive(Deserialize)]
struct Group {
    offset: [f32; 3],
    landmarks: Vec<Landmark>,
    levels: Vec<Stats>,
}

#[derive(Deserialize)]
struct Manifest {
    groups: BTreeMap<String, Group>,
}

#[derive(Deserialize)]
struct Comparison {
    groups: BTreeMap<String, ComparisonGroup>,
}

#[derive(Deserialize)]
struct ComparisonGroup {
    levels: [Stats; LEVEL_COUNT],
}

#[derive(Deserialize)]
pub(super) struct Guides {
    pub axis: [[f32; 3]; 2],
    pub curve: Vec<[f32; 3]>,
    pub sections: Vec<Vec<[f32; 3]>>,
}

#[derive(Deserialize)]
pub(super) struct ClosedGuides {
    pub axis: [[f32; 3]; 2],
    pub main: Vec<[f32; 3]>,
    pub longitudinal: Vec<Vec<[f32; 3]>>,
    pub transverse: Vec<Vec<[f32; 3]>>,
    pub poles: [[f32; 3]; 2],
    pub resistance: Vec<f32>,
    pub resistance_limit: f32,
}

#[derive(Deserialize)]
struct ExperimentV2 {
    offset: [f32; 3],
    levels: Vec<Stats>,
    guides: ClosedGuides,
}

#[derive(Deserialize)]
pub(super) struct QuadDiagnostics {
    pub zones: Vec<usize>,
    pub conflicts: Vec<bool>,
    pub remaining: Vec<bool>,
    pub diffusion: Vec<bool>,
    pub smoothness: Vec<f32>,
    pub along: Vec<[usize; 2]>,
    pub around: Vec<[usize; 2]>,
}

#[derive(Deserialize)]
struct ExperimentV3 {
    offset: [f32; 3],
    levels: Vec<Stats>,
    guides: ClosedGuides,
    diagnostics: QuadDiagnostics,
}

#[derive(Deserialize)]
struct Experiment {
    offset: [f32; 3],
    levels: Vec<Stats>,
    guides: Guides,
}

pub(super) struct Template {
    pub id: &'static str,
    pub kind: Kind,
    pub lod: u8,
    pub offset: Vec3,
    pub points: Vec<Vec3>,
    pub quads: Vec<[usize; 4]>,
    pub triangles: Vec<[usize; 3]>,
    pub edge_count: usize,
    pub deviation: Vec<f32>,
    pub size: Vec3,
    pub landmarks: Vec<Landmark>,
    pub stats: Stats,
    pub guides: Option<Guides>,
    pub closed_guides: Option<ClosedGuides>,
    pub quad_diagnostics: Option<QuadDiagnostics>,
}

macro_rules! file {
    ($name:literal,$level:literal) => {
        include_bytes!(concat!(
            "../../assets/bone_lab_v2/",
            $name,
            "-",
            $level,
            ".kafmesh"
        ))
        .as_slice()
    };
}

macro_rules! adaptive {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../assets/bone_lab_adaptive/",
            $name,
            "-adaptive.kafmesh"
        ))
        .as_slice()
    };
}

macro_rules! afr {
    ($name:literal) => {
        include_bytes!(concat!("../../assets/bone_lab_afr/", $name, ".kafmesh")).as_slice()
    };
}

fn data(kind: Kind) -> [&'static [u8]; LEVEL_COUNT] {
    match kind {
        Kind::Humerus => [
            file!("humerus", "0"),
            file!("humerus", "1"),
            file!("humerus", "2"),
            adaptive!("humerus"),
        ],
        Kind::Scapula => [
            file!("scapula", "0"),
            file!("scapula", "1"),
            file!("scapula", "2"),
            adaptive!("scapula"),
        ],
        Kind::Clavicle => [
            file!("clavicle", "0"),
            file!("clavicle", "1"),
            file!("clavicle", "2"),
            adaptive!("clavicle"),
        ],
        Kind::RibCage => [
            file!("rib_cage", "0"),
            file!("rib_cage", "1"),
            file!("rib_cage", "2"),
            adaptive!("rib_cage"),
        ],
        Kind::Rib => unreachable!("single rib is loaded from the experiment"),
    }
}

fn decode(bytes: &[u8], kind: Kind, lod: u8, record: &Group) -> Template {
    assert_eq!(&bytes[..8], b"KAFLOD2\0");
    let mut words = bytes[8..]
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()));
    let n = words.next().unwrap() as usize;
    let q = words.next().unwrap() as usize;
    let t = words.next().unwrap() as usize;
    let stats = record.levels[lod as usize].clone();
    assert_eq!(
        (n, q, t),
        (stats.vertices, stats.quads, stats.triangle_faces)
    );
    assert_eq!(bytes.len(), 20 + 16 * n + 16 * q + 12 * t);
    let points: Vec<_> = (0..n)
        .map(|_| {
            Vec3::from_array(std::array::from_fn(|_| {
                f32::from_bits(words.next().unwrap())
            }))
        })
        .collect();
    let deviation = (0..n)
        .map(|_| f32::from_bits(words.next().unwrap()))
        .collect();
    let quads: Vec<[usize; 4]> = (0..q)
        .map(|_| std::array::from_fn(|_| words.next().unwrap() as usize))
        .collect();
    let mut triangles: Vec<_> = quads
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
        .collect();
    triangles.extend((0..t).map(|_| std::array::from_fn(|_| words.next().unwrap() as usize)));
    assert_eq!(triangles.len(), stats.triangles);
    let mut edges = BTreeSet::new();
    for face in quads
        .iter()
        .map(|q| q.as_slice())
        .chain(triangles[2 * q..].iter().map(|t| t.as_slice()))
    {
        for j in 0..face.len() {
            let a = face[j];
            let b = face[(j + 1) % face.len()];
            edges.insert([a.min(b), a.max(b)]);
        }
    }
    let size = points.iter().copied().reduce(Vec3::max).unwrap()
        - points.iter().copied().reduce(Vec3::min).unwrap();
    let mut landmarks = record.landmarks.clone();
    for j in &mut landmarks {
        let center = Vec3::from(j.center);
        let mut nearest = Vec::new();
        for (i, ids) in triangles.iter().enumerate() {
            let at = ids.iter().map(|&id| points[id]).sum::<Vec3>() / 3.0;
            nearest.push((at.distance_squared(center), i));
        }
        let count = nearest.len().min(7);
        if count < nearest.len() {
            nearest.select_nth_unstable_by(count, |a, b| a.0.total_cmp(&b.0));
        }
        j.faces = nearest[..count].iter().map(|&(_, i)| i).collect();
    }
    Template {
        id: kind.id(),
        kind,
        lod,
        offset: record.offset.into(),
        points,
        quads,
        triangles,
        edge_count: edges.len(),
        deviation,
        size,
        landmarks,
        stats,
        guides: None,
        closed_guides: None,
        quad_diagnostics: None,
    }
}

pub(super) fn templates() -> Vec<Template> {
    let mut manifest: Manifest =
        serde_json::from_str(include_str!("../../assets/bone_lab_v2/manifest.json"))
            .expect("bundled atlas manifest");
    let comparison: Comparison = serde_json::from_str(include_str!(
        "../../assets/bone_lab_adaptive/comparison.json"
    ))
    .expect("bundled adaptive comparison");
    for (name, group) in &mut manifest.groups {
        group
            .levels
            .push(comparison.groups[name].levels[ADAPTIVE as usize].clone());
    }
    let mut templates: Vec<_> = Kind::ALL
        .into_iter()
        .flat_map(|kind| {
            let record = &manifest.groups[kind.id()];
            data(kind)
                .into_iter()
                .enumerate()
                .map(move |(lod, bytes)| decode(bytes, kind, lod as u8, record))
        })
        .collect();
    let mut experiment: BTreeMap<String, Experiment> =
        serde_json::from_str(include_str!("../../assets/bone_lab_afr/experiment.json"))
            .expect("bundled AFR experiment");
    let humerus = experiment.remove("humerus").unwrap();
    let humerus_ref = &manifest.groups[Kind::Humerus.id()];
    let atlas = Group {
        offset: humerus.offset,
        landmarks: humerus_ref.landmarks.clone(),
        levels: humerus.levels,
    };
    let mut axial = decode(afr!("humerus-4"), Kind::Humerus, AFR, &atlas);
    axial.guides = Some(humerus.guides);
    templates.push(axial);

    let rib = experiment.remove("rib").unwrap();
    let atlas = Group {
        offset: rib.offset,
        landmarks: Vec::new(),
        levels: rib.levels,
    };
    for (lod, bytes) in [
        afr!("rib-0"),
        afr!("rib-1"),
        afr!("rib-2"),
        afr!("rib-3"),
        afr!("rib-4"),
    ]
    .into_iter()
    .enumerate()
    {
        templates.push(decode(bytes, Kind::Rib, lod as u8, &atlas));
    }
    templates.last_mut().unwrap().guides = Some(rib.guides);
    let mut closed: BTreeMap<String, ExperimentV2> =
        serde_json::from_str(include_str!("../../assets/bone_lab_afr_v2/experiment.json"))
            .expect("bundled AFR V2 experiment");
    for (kind, bytes) in [
        (
            Kind::Humerus,
            include_bytes!("../../assets/bone_lab_afr_v2/humerus-5.kafmesh").as_slice(),
        ),
        (
            Kind::Rib,
            include_bytes!("../../assets/bone_lab_afr_v2/rib-5.kafmesh").as_slice(),
        ),
    ] {
        let experiment = closed.remove(kind.id()).unwrap();
        let atlas = Group {
            offset: experiment.offset,
            landmarks: if kind == Kind::Humerus {
                humerus_ref.landmarks.clone()
            } else {
                Vec::new()
            },
            levels: experiment.levels,
        };
        let mut mesh = decode(bytes, kind, AFR_V2, &atlas);
        assert_eq!(experiment.guides.resistance.len(), mesh.points.len());
        mesh.closed_guides = Some(experiment.guides);
        templates.push(mesh);
    }
    let mut zonal: BTreeMap<String, ExperimentV3> =
        serde_json::from_str(include_str!("../../assets/bone_lab_afr_v3/experiment.json"))
            .expect("bundled AFR V3 experiment");
    for (kind, bytes) in [
        (
            Kind::Humerus,
            include_bytes!("../../assets/bone_lab_afr_v3/humerus-6.kafmesh").as_slice(),
        ),
        (
            Kind::Rib,
            include_bytes!("../../assets/bone_lab_afr_v3/rib-6.kafmesh").as_slice(),
        ),
    ] {
        let experiment = zonal.remove(kind.id()).unwrap();
        let reference = Group {
            offset: experiment.offset,
            landmarks: if kind == Kind::Humerus {
                humerus_ref.landmarks.clone()
            } else {
                Vec::new()
            },
            levels: experiment.levels,
        };
        let mut mesh = decode(bytes, kind, AFR_V3, &reference);
        assert_eq!(experiment.guides.resistance.len(), mesh.points.len());
        mesh.closed_guides = Some(experiment.guides);
        mesh.quad_diagnostics = Some(experiment.diagnostics);
        templates.push(mesh);
    }
    templates
}

// Dense anatomical meshes can have existing intersections at segmentation
// junctions. Only triangles affected by manual edits are candidates for rejection.
pub(super) fn valid(t: &Template, p: &[Vec3]) -> bool {
    if p.len() != t.points.len()
        || p.iter()
            .any(|v| !v.is_finite() || v.abs().max_element() >= 5.0)
    {
        return false;
    }
    let scale = t.size.max_element();
    let edits: Vec<_> = p
        .iter()
        .zip(&t.points)
        .map(|(p, a)| p.distance_squared(*a) > 1e-14)
        .collect();
    let affected: Vec<_> = t
        .triangles
        .iter()
        .filter(|ids| ids.iter().any(|&i| edits[i]))
        .collect();
    // Bound a malformed saved shape before running pairwise validation.
    if affected.len().saturating_mul(t.triangles.len()) > 16_000_000 {
        return false;
    }
    let candidate: Vec<_> = p.iter().map(|p| *p / scale).collect();
    let original: Vec<_> = t.points.iter().map(|p| *p / scale).collect();
    for &ids in affected {
        let [a, b, c] = ids.map(|i| candidate[i]);
        let normal = (b - a).cross(c - a);
        let [x, y, z] = ids.map(|i| original[i]);
        let old = (y - x).cross(z - x);
        if normal.length_squared() < 1e-16 || normal.dot(old) < 0.0 {
            return false;
        }
        let lo = a.min(b).min(c) - Vec3::splat(1e-6);
        let hi = a.max(b).max(c) + Vec3::splat(1e-6);
        for &face in &t.triangles {
            if face == ids || ids.iter().filter(|id| face.contains(id)).count() >= 2 {
                continue;
            }
            let [u, v, w] = face.map(|i| candidate[i]);
            if (lo.cmpgt(u.max(v).max(w)) | hi.cmplt(u.min(v).min(w))).any() {
                continue;
            }
            if !crate::surface_snap::valid_geometry(&candidate, &[ids, face])
                && crate::surface_snap::valid_geometry(&original, &[ids, face])
            {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn afr_embeds_only_the_two_pilot_elements() {
        let templates = templates();
        let pilots: Vec<_> = templates.iter().filter(|t| t.lod == AFR).collect();
        assert_eq!(
            pilots.iter().map(|t| t.kind).collect::<Vec<_>>(),
            [Kind::Humerus, Kind::Rib]
        );
        for pilot in pilots {
            let levels: Vec<_> = templates
                .iter()
                .filter(|t| t.kind == pilot.kind)
                .map(|t| t.lod)
                .collect();
            assert_eq!(levels, [0, 1, 2, ADAPTIVE, AFR, AFR_V2, AFR_V3]);
            let guides = pilot.guides.as_ref().unwrap();
            assert!(guides.curve.len() > 2);
            assert!(guides.sections.len() > 2);
            assert!(guides
                .sections
                .iter()
                .all(|ring| ring.first() == ring.last()));
            let mut winding = BTreeMap::<[usize; 2], (i32, u32)>::new();
            for &[a, b, c] in &pilot.triangles {
                let [p, q, r] = [a, b, c].map(|i| pilot.points[i]);
                assert!((q - p).cross(r - p).length_squared() > 1e-27);
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let edge = winding.entry([u.min(v), u.max(v)]).or_default();
                    edge.0 += if u < v { 1 } else { -1 };
                    edge.1 += 1;
                }
            }
            assert!(winding
                .values()
                .all(|&(balance, count)| count == 2 && balance == 0));
        }
    }

    #[test]
    fn closed_flow_templates_have_measured_overlay_data() {
        let ts = templates();
        let mut count = 0;
        for mesh in ts.iter().filter(|t| t.lod == AFR_V2) {
            count += 1;
            let guide = mesh.closed_guides.as_ref().unwrap();
            assert!(guide.main.len() > 25 && guide.main.first() == guide.main.last());
            assert!(guide.main.contains(&guide.poles[0]) && guide.main.contains(&guide.poles[1]));
            for pole in guide.poles {
                assert!(mesh
                    .points
                    .iter()
                    .any(|p| p.distance(Vec3::from(pole)) < 1e-6));
            }
            assert!(guide.longitudinal.iter().all(|p| {
                p.first() == Some(&guide.poles[0]) && p.last() == Some(&guide.poles[1])
            }));
            assert!(guide.transverse.iter().all(|p| p.first() == p.last()));
            assert!(guide.resistance_limit.is_finite() && guide.resistance_limit > 0.);
            assert!(guide.resistance.iter().all(|e| e.is_finite() && *e >= 0.));
            let mut winding = BTreeMap::<[usize; 2], (i32, u32)>::new();
            for &[a, b, c] in &mesh.triangles {
                let [p, q, r] = [a, b, c].map(|i| mesh.points[i]);
                assert!((q - p).cross(r - p).length_squared() > 4e-28);
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let edge = winding.entry([u.min(v), u.max(v)]).or_default();
                    edge.0 += if u < v { 1 } else { -1 };
                    edge.1 += 1;
                }
            }
            assert!(winding
                .values()
                .all(|&(balance, count)| count == 2 && balance == 0));
        }
        assert_eq!(count, 2);
    }

    #[test]
    fn quad_flow_diagnostics_match_the_published_topology() {
        let ts = templates();
        let pilots: Vec<_> = ts.iter().filter(|t| t.lod == AFR_V3).collect();
        assert_eq!(
            pilots.iter().map(|t| t.kind).collect::<Vec<_>>(),
            [Kind::Humerus, Kind::Rib]
        );
        for mesh in pilots {
            let d = mesh.quad_diagnostics.as_ref().unwrap();
            let count = mesh.quads.len() + mesh.stats.triangle_faces;
            assert_eq!(d.zones.len(), count);
            assert_eq!(d.conflicts.len(), count);
            assert_eq!(d.remaining.len(), count);
            assert_eq!(d.diffusion.len(), count);
            assert_eq!(d.smoothness.len(), mesh.points.len());
            assert!(d
                .zones
                .iter()
                .all(|&zone| zone < super::super::drawing::ZONE_COLORS.len()));
            let mut winding = BTreeMap::<[usize; 2], (i32, u32)>::new();
            for &[a, b, c] in &mesh.triangles {
                let [p, q, r] = [a, b, c].map(|i| mesh.points[i]);
                assert!((q - p).cross(r - p).length_squared() > 4e-28);
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let edge = winding.entry([u.min(v), u.max(v)]).or_default();
                    edge.0 += if u < v { 1 } else { -1 };
                    edge.1 += 1;
                }
            }
            assert!(winding
                .values()
                .all(|&(balance, count)| count == 2 && balance == 0));
            let edges: BTreeSet<_> = mesh
                .quads
                .iter()
                .map(|q| q.as_slice())
                .chain(
                    mesh.triangles[2 * mesh.quads.len()..]
                        .iter()
                        .map(|t| t.as_slice()),
                )
                .flat_map(|f| {
                    f.iter()
                        .copied()
                        .zip(f.iter().copied().cycle().skip(1))
                        .take(f.len())
                })
                .map(|(a, b)| [a.min(b), a.max(b)])
                .collect();
            for &[a, b] in d.along.iter().chain(&d.around) {
                assert!(edges.contains(&[a.min(b), a.max(b)]));
            }
        }
    }

    #[test]
    fn embedded_levels_preserve_winding_and_reduce_triangle_count() {
        let ts = templates();
        for group in ts[..Kind::ALL.len() * LEVEL_COUNT].chunks_exact(LEVEL_COUNT) {
            assert_eq!(group[0].lod, 0);
            for t in group {
                assert_eq!(t.stats.triangles, t.triangles.len());
                assert!(t.points.iter().all(|p| p.is_finite()));
                assert!(t.deviation.iter().all(|e| e.is_finite() && *e >= 0.0));
                assert!(t.triangles.iter().all(|ids| {
                    let [a, b, c] = ids.map(|i| t.points[i]);
                    (b - a).cross(c - a).length_squared() > 1e-24
                }));
                assert_eq!(t.stats.closed_components, group[0].stats.closed_components);
                let mut winding = BTreeMap::<[usize; 2], (i32, u32)>::new();
                for [a, b, c] in &t.triangles {
                    for (a, b) in [(*a, *b), (*b, *c), (*c, *a)] {
                        let item = winding.entry([a.min(b), a.max(b)]).or_default();
                        item.0 += if a < b { 1 } else { -1 };
                        item.1 += 1;
                    }
                }
                // The source may have non-manifold scan seams. Check oriented manifold edges.
                assert!(winding
                    .values()
                    .all(|&(balance, count)| count != 2 || balance == 0));
                println!(
                    "{} LOD{}: {} tris, {} quads, P95 {:.3} mm",
                    t.id,
                    t.lod,
                    t.triangles.len(),
                    t.quads.len(),
                    t.stats.p95_mm
                );
            }
            let adaptive = &group[ADAPTIVE as usize];
            assert!(adaptive.quads.len() > adaptive.stats.triangle_faces);
            assert!(
                adaptive.quads.len() + adaptive.stats.triangle_faces < group[0].triangles.len()
            );
            assert!(
                group[2].triangles.len() < group[1].triangles.len()
                    && group[1].triangles.len() < group[0].triangles.len()
            );
        }
    }
}
