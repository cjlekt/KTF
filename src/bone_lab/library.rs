use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Kind {
    Humerus,
    Scapula,
    Clavicle,
    RibCage,
    ThoraxShell,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Humerus => "Плечевая кость",
            Self::Scapula => "Лопатка",
            Self::Clavicle => "Ключица",
            Self::RibCage => "Грудная клетка",
            Self::ThoraxShell => "Грудная оболочка",
        }
    }

    pub fn bilateral(self) -> bool {
        matches!(self, Self::Humerus | Self::Scapula | Self::Clavicle)
    }
}

pub(super) struct Landmark {
    pub name: &'static str,
    pub center: Vec3,
    pub surface: &'static str,
    pub connects: &'static str,
    pub faces: Vec<usize>,
}

pub(super) struct Template {
    pub id: &'static str,
    pub kind: Kind,
    pub points: Vec<Vec3>,
    pub quads: Vec<[usize; 4]>,
    pub triangles: Vec<[usize; 3]>,
    pub edges: Vec<[usize; 2]>,
    pub size: Vec3,
    components: Vec<Range<usize>>,
    pub landmarks: Vec<Landmark>,
}

#[derive(Default)]
struct Mesh {
    p: Vec<Vec3>,
    q: Vec<[usize; 4]>,
    components: Vec<Range<usize>>,
}

fn volume(p: &[Vec3], q: &[[usize; 4]]) -> f64 {
    triangles(q)
        .map(|[a, b, c]| p[a].as_dvec3().dot(p[b].as_dvec3().cross(p[c].as_dvec3())) / 6.0)
        .sum()
}

fn triangles(q: &[[usize; 4]]) -> impl Iterator<Item = [usize; 3]> + '_ {
    q.iter().flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
}

impl Mesh {
    fn append(&mut self, p: Vec<Vec3>, mut q: Vec<[usize; 4]>) {
        if volume(&p, &q) < 0.0 {
            for face in &mut q {
                face.reverse();
            }
        }
        let base = self.p.len();
        self.components.push(self.q.len()..self.q.len() + q.len());
        self.q
            .extend(q.into_iter().map(|face| face.map(|i| i + base)));
        self.p.extend(p);
    }

    fn ring_tube(&mut self, rings: Vec<Vec<Vec3>>) {
        let n = rings[0].len();
        let last = (rings.len() - 1) * n;
        let mut quads = Vec::new();
        for row in (0..last).step_by(n) {
            for i in 0..n {
                let j = (i + 1) % n;
                quads.push([row + i, row + j, row + n + j, row + n + i]);
            }
        }
        for i in (1..n - 2).step_by(2) {
            quads.push([0, i + 2, i + 1, i]);
            quads.push([last, last + i, last + i + 1, last + i + 2]);
        }
        self.append(rings.into_iter().flatten().collect(), quads);
    }

    fn finish(self, kind: Kind, id: &'static str, mut landmarks: Vec<Landmark>) -> Template {
        let lo = self.p.iter().copied().reduce(Vec3::min).unwrap();
        let hi = self.p.iter().copied().reduce(Vec3::max).unwrap();
        let mut edges = BTreeMap::new();
        for face in &self.q {
            for i in 0..4 {
                let [a, b] = [face[i], face[(i + 1) % 4]];
                *edges.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
            }
        }
        for landmark in &mut landmarks {
            let mut distances = self
                .q
                .iter()
                .enumerate()
                .map(|(i, face)| {
                    let c = face.iter().map(|&v| self.p[v]).sum::<Vec3>() / 4.0;
                    (i, c.distance_squared(landmark.center))
                })
                .collect::<Vec<_>>();
            distances.sort_by(|a, b| a.1.total_cmp(&b.1));
            landmark.faces = distances.into_iter().take(3).map(|(id, _)| id).collect();
        }
        Template {
            id,
            kind,
            size: hi - lo,
            triangles: triangles(&self.q).collect(),
            quads: self.q,
            points: self.p,
            edges: edges.into_keys().collect(),
            landmarks,
            components: self.components,
        }
    }
}

fn landmark(
    name: &'static str,
    center: Vec3,
    surface: &'static str,
    connects: &'static str,
) -> Landmark {
    Landmark {
        name,
        center,
        surface,
        connects,
        faces: Vec::new(),
    }
}

fn around_y(stations: &[[f32; 5]], count: usize) -> Vec<Vec<Vec3>> {
    stations
        .iter()
        .map(|&[y, x, z, width, depth]| {
            (0..count)
                .map(|i| {
                    let angle = std::f32::consts::TAU * i as f32 / count as f32;
                    Vec3::new(x + width * angle.cos(), y, z + depth * angle.sin())
                })
                .collect()
        })
        .collect()
}

fn humerus() -> Template {
    let mut m = Mesh::default();
    m.ring_tube(around_y(
        &[
            [0.026, -0.008, 0.001, 0.011, 0.013],
            [0.011, -0.006, 0.000, 0.025, 0.023],
            [-0.014, -0.000, -0.002, 0.027, 0.022],
            [-0.043, 0.004, -0.002, 0.016, 0.015],
            [-0.120, 0.009, -0.003, 0.011, 0.010],
            [-0.217, 0.011, 0.001, 0.012, 0.011],
            [-0.283, 0.014, 0.004, 0.026, 0.015],
            [-0.305, 0.014, 0.004, 0.021, 0.013],
        ],
        8,
    ));
    m.finish(
        Kind::Humerus,
        "kaf.humerus.v1",
        vec![
            landmark(
                "Плечевой сустав",
                Vec3::new(-0.011, 0.005, 0.001),
                "Головка",
                "Суставная впадина лопатки",
            ),
            landmark(
                "Локтевой сустав",
                Vec3::new(0.014, -0.295, 0.005),
                "Дистальный мыщелок",
                "Предплечье",
            ),
        ],
    )
}

fn scapula() -> Template {
    let rows = [
        [
            [-0.089, 0.022, -0.005],
            [-0.062, 0.026, -0.007],
            [-0.038, 0.027, -0.008],
            [-0.016, 0.035, 0.010],
        ],
        [
            [-0.107, -0.002, -0.021],
            [-0.072, 0.000, -0.024],
            [-0.039, 0.004, -0.030],
            [-0.002, 0.015, 0.010],
        ],
        [
            [-0.104, -0.039, -0.025],
            [-0.075, -0.034, -0.023],
            [-0.040, -0.028, -0.021],
            [0.001, -0.014, 0.001],
        ],
        [
            [-0.098, -0.072, -0.019],
            [-0.077, -0.071, -0.019],
            [-0.061, -0.060, -0.018],
            [-0.037, -0.048, -0.009],
        ],
        [
            [-0.091, -0.112, -0.007],
            [-0.085, -0.115, -0.010],
            [-0.077, -0.111, -0.013],
            [-0.065, -0.100, -0.010],
        ],
    ];
    let mut p = Vec::new();
    for front in [true, false] {
        for (row, entries) in rows.iter().enumerate() {
            for (col, &[x, y, z]) in entries.iter().enumerate() {
                let thickness = if col == 3 && row <= 2 { 0.008 } else { 0.003 };
                let spine = if row == 1 {
                    [0.003, 0.012, 0.020, 0.010][col]
                } else {
                    0.0
                };
                p.push(Vec3::new(
                    x,
                    y,
                    z + if front { thickness } else { -thickness - spine },
                ));
            }
        }
    }
    let mut q = Vec::new();
    for row in 0..4 {
        for col in 0..3 {
            let a = row * 4 + col;
            q.push([a, a + 4, a + 5, a + 1]);
            q.push([a + 20, a + 21, a + 25, a + 24]);
        }
    }
    let border = [0, 1, 2, 3, 7, 11, 15, 19, 18, 17, 16, 12, 8, 4];
    for (i, &a) in border.iter().enumerate() {
        let b = border[(i + 1) % border.len()];
        q.push([a, b, b + 20, a + 20]);
    }
    let mut m = Mesh::default();
    m.append(p, q);
    m.finish(
        Kind::Scapula,
        "kaf.scapula.v1",
        vec![
            landmark(
                "Суставная впадина",
                Vec3::new(0.0, -0.003, 0.004),
                "Латеральная суставная площадка",
                "Головка плечевой кости",
            ),
            landmark(
                "Акромион",
                Vec3::new(-0.017, 0.031, 0.013),
                "Верхняя суставная площадка",
                "Ключица",
            ),
        ],
    )
}

fn clavicle() -> Template {
    let columns = [
        [0.0, 0.001, 0.002, 0.011, 0.012],
        [0.022, 0.005, 0.010, 0.010, 0.011],
        [0.046, 0.004, 0.007, 0.008, 0.009],
        [0.071, 0.001, 0.000, 0.007, 0.008],
        [0.095, -0.001, -0.010, 0.006, 0.008],
        [0.117, 0.001, -0.012, 0.006, 0.010],
        [0.139, 0.005, -0.008, 0.008, 0.011],
        [0.151, 0.006, -0.004, 0.007, 0.010],
    ];
    let mut m = Mesh::default();
    m.ring_tube(
        columns
            .into_iter()
            .map(|[x, y, z, w, d]| {
                (0..4)
                    .map(|i| {
                        let a = std::f32::consts::FRAC_PI_2 * (i as f32 + 0.5);
                        Vec3::new(x, y + w * a.cos(), z + d * a.sin())
                    })
                    .collect()
            })
            .collect(),
    );
    m.finish(
        Kind::Clavicle,
        "kaf.clavicle.v1",
        vec![
            landmark(
                "Грудинный конец",
                Vec3::new(0.0, 0.001, 0.002),
                "Медиальный торец",
                "Рукоятка грудины",
            ),
            landmark(
                "Акромиальный конец",
                Vec3::new(0.151, 0.006, -0.004),
                "Латеральный торец",
                "Акромион",
            ),
        ],
    )
}

fn thorax(shell: bool) -> Template {
    let mut m = Mesh::default();
    if shell {
        m.ring_tube(around_y(
            &[
                [-0.156, 0.0, -0.004, 0.122, 0.079],
                [-0.108, 0.0, -0.006, 0.145, 0.092],
                [0.004, 0.0, -0.006, 0.131, 0.088],
                [0.096, 0.0, -0.006, 0.077, 0.064],
            ],
            8,
        ));
    } else {
        for (r, [height, width, depth, front_drop]) in [
            [0.075, 0.086, 0.065, 0.016],
            [0.030, 0.122, 0.082, 0.026],
            [-0.024, 0.141, 0.090, 0.036],
            [-0.080, 0.148, 0.086, 0.051],
        ]
        .into_iter()
        .enumerate()
        {
            // The broad lower arches need one more station than the upper ribs.
            let stations = if r < 2 { 4 } else { 5 };
            for side in [-1.0, 1.0] {
                m.ring_tube(
                    (0..stations)
                        .map(|step| {
                            let t = step as f32 / (stations - 1) as f32;
                            let a = 0.24 + 2.64 * t;
                            let y =
                                height - t * front_drop - 0.009 * (std::f32::consts::PI * t).sin();
                            let center = Vec3::new(side * width * a.sin(), y, -depth * a.cos());
                            let radial = Vec3::new(side * a.sin(), 0.0, -a.cos());
                            let taper = 0.72 + 0.28 * (std::f32::consts::PI * t).sin();
                            let h = (0.008 + 0.001 * r as f32) * taper;
                            let d = 0.007 * taper;
                            [
                                center - radial * d - Vec3::Y * h,
                                center + radial * d - Vec3::Y * h,
                                center + radial * d + Vec3::Y * h,
                                center - radial * d + Vec3::Y * h,
                            ]
                            .into()
                        })
                        .collect(),
                );
            }
        }
        m.ring_tube(around_y(
            &[
                [-0.091, 0.0, 0.088, 0.009, 0.006],
                [0.079, 0.0, 0.073, 0.021, 0.009],
                [0.107, 0.0, 0.070, 0.023, 0.010],
            ],
            4,
        ));
        m.ring_tube(around_y(
            &[
                [-0.141, 0.0, -0.101, 0.021, 0.009],
                [0.113, 0.0, -0.094, 0.020, 0.008],
            ],
            4,
        ));
    }
    let (kind, id) = if shell {
        (Kind::ThoraxShell, "kaf.thorax_shell.v1")
    } else {
        (Kind::RibCage, "kaf.rib_cage.v1")
    };
    m.finish(
        kind,
        id,
        vec![
            landmark(
                "Правая грудинная опора",
                Vec3::new(-0.018, 0.102, 0.079),
                "Рукоятка грудины",
                "Грудинный конец ключицы",
            ),
            landmark(
                "Левая грудинная опора",
                Vec3::new(0.018, 0.102, 0.079),
                "Рукоятка грудины",
                "Грудинный конец ключицы",
            ),
        ],
    )
}

pub(super) fn templates() -> Vec<Template> {
    vec![
        humerus(),
        scapula(),
        clavicle(),
        thorax(false),
        thorax(true),
    ]
}

pub(super) fn valid(template: &Template, p: &[Vec3]) -> bool {
    if p.len() != template.points.len()
        || p.iter()
            .any(|v| !v.is_finite() || v.abs().max_element() >= 5.0)
        || template
            .components
            .iter()
            .any(|range| volume(p, &template.quads[range.clone()]) <= 1e-10)
    {
        return false;
    }
    // The editor predicates expect normalized model units. Reject a pair early when
    // its only possible intersection is the shared source feature. A strict plane
    // test in f64 avoids rounding a valid shared vertex into an overlapping edge.
    let center = p[0];
    let normalized: Vec<_> = p
        .iter()
        .map(|&v| (v - center) / template.size.max_element())
        .collect();
    for (i, &tri) in template.triangles.iter().enumerate() {
        if !crate::surface_snap::valid_geometry(&normalized, &[tri]) {
            return false;
        }
        for &other in &template.triangles[..i] {
            let shared = tri.iter().any(|id| other.contains(id));
            if shared
                && (only_shared_contact(&normalized, tri, other)
                    || only_shared_contact(&normalized, other, tri))
            {
                continue;
            }
            if !crate::surface_snap::valid_geometry(&normalized, &[tri, other]) {
                #[cfg(test)]
                eprintln!("{} intersect {tri:?} {other:?}", template.id);
                return false;
            }
        }
    }
    true
}

fn only_shared_contact(p: &[Vec3], a: [usize; 3], b: [usize; 3]) -> bool {
    let [o, v, w] = b.map(|i| p[i].as_dvec3());
    let normal = (v - o).cross(w - o).normalize_or_zero();
    let mut positive = true;
    let mut negative = true;
    let mut count = 0;
    for id in a.into_iter().filter(|id| !b.contains(id)) {
        let d = normal.dot(p[id].as_dvec3() - o);
        positive &= d > 1e-10;
        negative &= d < -1e-10;
        count += 1;
    }
    count > 0 && (positive || negative)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quad_templates_are_closed_oriented_and_free_of_self_intersection() {
        for t in templates() {
            let mut directed = BTreeMap::new();
            for q in &t.quads {
                for i in 0..4 {
                    let (a, b) = (q[i], q[(i + 1) % 4]);
                    *directed.entry((a, b)).or_insert(0) += 1;
                }
            }
            assert!(
                directed
                    .iter()
                    .all(|(&(a, b), &count)| count == 1 && directed.get(&(b, a)) == Some(&1)),
                "{}",
                t.id
            );
            assert!(valid(&t, &t.points), "{}", t.id);
            assert!(t
                .landmarks
                .iter()
                .all(|j| j.center.is_finite() && !j.faces.is_empty()));
            println!(
                "{}: {} vertices, {} edges, {} quads, {} triangles",
                t.id,
                t.points.len(),
                t.edges.len(),
                t.quads.len(),
                t.triangles.len()
            );
        }
    }
}
