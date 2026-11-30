use glam::Vec3;

pub const COLS: usize = 19;
pub const ROWS: usize = 15;

pub type Quad = [usize; 4];

pub(crate) fn closest_on_face(p: Vec3, a: Vec3, b: Vec3, c: Vec3, n: Vec3) -> Vec3 {
    let projected = p - n * (p - a).dot(n);
    let mut closest = a;
    let mut inside = true;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let edge = v - u;
        inside &= edge.cross(projected - u).dot(n) >= 0.0;
        let q = u + edge * ((p - u).dot(edge) / edge.length_squared().max(1e-12)).clamp(0.0, 1.0);
        if q.distance_squared(p) < closest.distance_squared(p) {
            closest = q;
        }
    }
    if inside { projected } else { closest }
}

#[derive(Clone)]
pub struct Surface {
    pub rest: Vec<Vec3>,
    pub quads: Vec<Quad>,
    pub body_faces: Vec<Box<[usize]>>,
}

impl Surface {
    pub fn patch() -> Self {
        let mut rest = Vec::with_capacity(COLS * ROWS);
        let mut quads = Vec::with_capacity((COLS - 1) * (ROWS - 1));

        for row in 0..ROWS {
            let v = 2.0 * row as f32 / (ROWS - 1) as f32 - 1.0;
            for col in 0..COLS {
                let u = 2.0 * col as f32 / (COLS - 1) as f32 - 1.0;
                let x = 2.05 * u * (1.0 - 0.13 * v.powi(4)) + 0.20 * v;
                let y = 1.42 * v * (1.0 - 0.12 * u.powi(4));
                let z = 0.52 * (1.0 - u * u) * (1.0 - 0.75 * v * v) + 0.13 * u * v;
                rest.push(Vec3::new(x, y, z));

                if row + 1 < ROWS && col + 1 < COLS {
                    let i = row * COLS + col;
                    quads.push([i, i + 1, i + COLS + 1, i + COLS]);
                }
            }
        }
        Self {
            rest,
            quads,
            body_faces: Vec::new(),
        }
    }

    pub fn body() -> Self {
        let bytes = include_bytes!("../assets/body.ktfmesh");
        assert_eq!(&bytes[..8], b"KTFMESH1");
        let mut words = bytes[8..].chunks_exact(4);
        let mut read = || u32::from_le_bytes(words.next().unwrap().try_into().unwrap());
        let vertex_count = read() as usize;
        let face_count = read() as usize;
        let rest = (0..vertex_count)
            .map(|_| {
                Vec3::new(
                    f32::from_bits(read()),
                    f32::from_bits(read()),
                    f32::from_bits(read()),
                )
            })
            .collect();
        let body_faces = (0..face_count)
            .map(|_| {
                let count = read();
                assert!((3..=8).contains(&count));
                (0..count)
                    .map(|_| {
                        let index = read() as usize;
                        assert!(index < vertex_count);
                        index
                    })
                    .collect()
            })
            .collect();
        assert!(words.next().is_none() && words.remainder().is_empty());
        Self {
            rest,
            quads: Vec::new(),
            body_faces,
        }
    }

    pub fn is_body(&self) -> bool {
        !self.body_faces.is_empty()
    }

    pub fn faces(&self) -> impl Iterator<Item = &[usize]> {
        self.quads
            .iter()
            .map(|quad| quad.as_slice())
            .chain(self.body_faces.iter().map(|face| face.as_ref()))
    }

    pub fn normals(&self, positions: &[Vec3], out: &mut [Vec3]) {
        out.fill(Vec3::ZERO);
        for face in self.faces() {
            let origin = positions[face[0]];
            let normal: Vec3 = face[1..]
                .windows(2)
                .map(|edge| (positions[edge[0]] - origin).cross(positions[edge[1]] - origin))
                .sum();
            for &i in face {
                out[i] += normal;
            }
        }
        for normal in out {
            *normal = normal.normalize_or_zero();
        }
    }
}
