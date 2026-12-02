use crate::microstructure::Vertex;
use std::collections::{HashMap, HashSet};

struct PolygonLayout {
    triangles: Vec<(usize, [f32; 3])>,
    rest_areas: Vec<f32>,
}

impl PolygonLayout {
    fn new(surface: &Surface, polygons: &[Box<[usize]>]) -> Self {
        let mut owners = HashMap::new();
        let mut edges = HashSet::new();
        let edge = |a: usize, b: usize| (a.min(b), a.max(b));
        for (id, face) in polygons.iter().enumerate() {
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                edges.insert(edge(a, b));
            }
            for a in 0..face.len() {
                for b in a + 1..face.len() {
                    for c in b + 1..face.len() {
                        let mut key = [face[a], face[b], face[c]];
                        key.sort_unstable();
                        owners.insert(key, id);
                    }
                }
            }
        }
        let mut rest_areas = vec![0.0; polygons.len() + surface.body_faces.len()];
        let triangles = surface
            .body_faces
            .iter()
            .enumerate()
            .map(|(i, face)| {
                let [a, b, c] = [face[0], face[1], face[2]];
                let mut key = [a, b, c];
                key.sort_unstable();
                let owner = owners.get(&key).copied();
                let id = owner.unwrap_or(polygons.len() + i);
                let flags = [(b, c), (c, a), (a, b)]
                    .map(|(u, v)| f32::from(owner.is_none() || edges.contains(&edge(u, v))));
                rest_areas[id] += Self::area([a, b, c].map(|v| surface.rest[v]));
                (id, flags)
            })
            .collect();
        Self {
            triangles,
            rest_areas,
        }
    }

    fn area([a, b, c]: [Vec3; 3]) -> f32 {
        (b - a).cross(c - a).length() * 0.5
    }

    fn color(&self, vertices: &[Vertex]) -> Vec<Vertex> {
        let mut area = vec![0.0; self.rest_areas.len()];
        for (face, &(id, _)) in vertices.chunks_exact(4).zip(&self.triangles) {
            area[id] += Self::area([0, 1, 2].map(|i| Vec3::from_array(face[i].position)));
        }
        let mut shaded = vertices.to_vec();
        let barycentric = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1. / 3.; 3]];
        for (face, &(id, edges)) in shaded.chunks_exact_mut(4).zip(&self.triangles) {
            let rest = self.rest_areas[id];
            let strain = if rest > 1e-10 {
                ((area[id] / rest - 1.0) / 0.35).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            for (vertex, bary) in face.iter_mut().zip(barycentric) {
                vertex.edge_and_mask[1] = 0.5 + 0.5 * strain;
                vertex.optics = bary;
                vertex.dsn.rest_position = edges;
            }
        }
        shaded
    }

    fn mark_topology(&self, vertices: &mut [Vertex]) {
        for (face, &(_, edges)) in vertices.chunks_exact_mut(4).zip(&self.triangles) {
            for vertex in face {
                vertex.edge_and_mask[0] = edges[0] + 2. * edges[1] + 4. * edges[2];
            }
        }
    }
}
