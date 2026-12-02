use glam::Vec3;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const LEVEL_COUNT: usize = 4;
pub(super) const ADAPTIVE: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Humerus,
    Scapula,
    Clavicle,
    RibCage,
}

impl Kind {
    pub const ALL: [Self; 4] = [Self::Humerus, Self::Scapula, Self::Clavicle, Self::RibCage];
    pub fn name(self) -> &'static str {
        match self {
            Self::Humerus => "Плечевая кость",
            Self::Scapula => "Лопатка",
            Self::Clavicle => "Ключица",
            Self::RibCage => "Грудная клетка",
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            Self::Humerus => "humerus",
            Self::Scapula => "scapula",
            Self::Clavicle => "clavicle",
            Self::RibCage => "rib_cage",
        }
    }
    pub fn bilateral(self) -> bool {
        self != Self::RibCage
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
    Kind::ALL
        .into_iter()
        .flat_map(|kind| {
            let record = &manifest.groups[kind.id()];
            data(kind)
                .into_iter()
                .enumerate()
                .map(move |(lod, bytes)| decode(bytes, kind, lod as u8, record))
        })
        .collect()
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
    fn embedded_levels_preserve_winding_and_reduce_triangle_count() {
        let ts = templates();
        for group in ts.chunks_exact(LEVEL_COUNT) {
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
