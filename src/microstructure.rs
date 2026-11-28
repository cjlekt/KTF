use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

use crate::{
    data::{Surface, COLS, ROWS},
    dynamic_normals::{DsnVertex, Sample},
    skin_optics::PATCH_THICKNESS,
};

const SUBDIVISIONS: usize = 8;
const WIDTH: usize = (COLS - 1) * SUBDIVISIONS + 1;
const HEIGHT: usize = (ROWS - 1) * SUBDIVISIONS + 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub edge_and_mask: [f32; 2],
    pub dsn: DsnVertex,
    pub optics: [f32; 3],
}

pub struct MicroMesh {
    rest_spans: Vec<Vec2>,
    frames: Vec<Frame>,
    points: Vec<Vec3>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy, Default)]
struct Frame {
    normal: Vec3,
    stretch: Vec2,
}

impl MicroMesh {
    pub fn new(surface: &Surface) -> Self {
        let rest_spans = (0..surface.rest.len())
            .map(|i| spans(&surface.rest, i))
            .map(|(u, v)| Vec2::new(u.length(), v.length()))
            .collect();
        let mut indices = Vec::with_capacity((WIDTH - 1) * (HEIGHT - 1) * 6);
        for y in 0..HEIGHT - 1 {
            for x in 0..WIDTH - 1 {
                let a = (y * WIDTH + x) as u32;
                let b = a + 1;
                let d = a + WIDTH as u32;
                let c = d + 1;
                indices.extend([a, b, c, a, c, d]);
            }
        }
        let mut mesh = Self {
            rest_spans,
            frames: vec![Frame::default(); surface.rest.len()],
            points: vec![Vec3::ZERO; WIDTH * HEIGHT],
            vertices: vec![Vertex::zeroed(); WIDTH * HEIGHT],
            indices,
        };
        mesh.update(surface, &surface.rest, true);
        for vertex in &mut mesh.vertices {
            vertex.optics = [PATCH_THICKNESS, 0.0, 0.0];
        }
        mesh
    }

    pub fn update(&mut self, surface: &Surface, positions: &[Vec3], relief: bool) {
        for (i, frame) in self.frames.iter_mut().enumerate() {
            let (u, v) = spans(positions, i);
            frame.normal = u.cross(v).normalize_or_zero();
            frame.stretch = Vec2::new(u.length(), v.length()) / self.rest_spans[i];
        }

        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let cell_x = (x / SUBDIVISIONS).min(COLS - 2);
                let cell_y = (y / SUBDIVISIONS).min(ROWS - 2);
                let [a, b, c, d] = surface.quads[cell_y * (COLS - 1) + cell_x];
                let s = (x - cell_x * SUBDIVISIONS) as f32 / SUBDIVISIONS as f32;
                let t = (y - cell_y * SUBDIVISIONS) as f32 / SUBDIVISIONS as f32;
                let base = blend(positions[a], positions[b], positions[c], positions[d], s, t);
                let uv = Vec2::new(
                    x as f32 / (WIDTH - 1) as f32,
                    y as f32 / (HEIGHT - 1) as f32,
                );
                let i = y * WIDTH + x;
                self.vertices[i].uv = uv.to_array();
                self.points[i] = base;

                if relief {
                    let [a, b, c, d] = [a, b, c, d].map(|j| self.frames[j]);
                    let normal =
                        blend(a.normal, b.normal, c.normal, d.normal, s, t).normalize_or_zero();
                    let stretch = a
                        .stretch
                        .lerp(b.stretch, s)
                        .lerp(d.stretch.lerp(c.stretch, s), t);
                    self.points[i] += normal * relief_height(uv, stretch);
                }
            }
        }

        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let i = y * WIDTH + x;
                let u = self.points[y * WIDTH + (x + 1).min(WIDTH - 1)]
                    - self.points[y * WIDTH + x.saturating_sub(1)];
                let v = self.points[(y + 1).min(HEIGHT - 1) * WIDTH + x]
                    - self.points[y.saturating_sub(1) * WIDTH + x];
                self.vertices[i].position = self.points[i].to_array();
                self.vertices[i].normal = u.cross(v).normalize_or_zero().to_array();
            }
        }
    }

    pub fn apply_strain(&mut self, surface: &Surface, values: &[f32]) {
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let cell_x = (x / SUBDIVISIONS).min(COLS - 2);
                let cell_y = (y / SUBDIVISIONS).min(ROWS - 2);
                let [a, b, c, d] = surface.quads[cell_y * (COLS - 1) + cell_x];
                let u = (x - cell_x * SUBDIVISIONS) as f32 / SUBDIVISIONS as f32;
                let v = (y - cell_y * SUBDIVISIONS) as f32 / SUBDIVISIONS as f32;
                let lower = values[a] + u * (values[b] - values[a]);
                let upper = values[d] + u * (values[c] - values[d]);
                self.vertices[y * WIDTH + x].edge_and_mask[1] = lower + v * (upper - lower);
            }
        }
    }

    pub fn apply_dsn(&mut self, surface: &Surface, samples: &[Sample]) {
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let cell_x = (x / SUBDIVISIONS).min(COLS - 2);
                let cell_y = (y / SUBDIVISIONS).min(ROWS - 2);
                let [a, b, c, d] = surface.quads[cell_y * (COLS - 1) + cell_x];
                let u = (x - cell_x * SUBDIVISIONS) as f32 / SUBDIVISIONS as f32;
                let v = (y - cell_y * SUBDIVISIONS) as f32 / SUBDIVISIONS as f32;
                let rest = blend(
                    surface.rest[a],
                    surface.rest[b],
                    surface.rest[c],
                    surface.rest[d],
                    u,
                    v,
                );
                let sample = samples[a]
                    .lerp(samples[b], u)
                    .lerp(samples[d].lerp(samples[c], u), v);
                self.vertices[y * WIDTH + x].dsn = sample.pack(rest);
            }
        }
    }
}

fn blend(a: Vec3, b: Vec3, c: Vec3, d: Vec3, u: f32, v: f32) -> Vec3 {
    a.lerp(b, u).lerp(d.lerp(c, u), v)
}

fn spans(points: &[Vec3], i: usize) -> (Vec3, Vec3) {
    let x = i % COLS;
    let y = i / COLS;
    (
        points[y * COLS + (x + 1).min(COLS - 1)] - points[y * COLS + x.saturating_sub(1)],
        points[(y + 1).min(ROWS - 1) * COLS + x] - points[y.saturating_sub(1) * COLS + x],
    )
}

pub(crate) fn groove(phase: f32, across: f32, along: f32) -> f32 {
    let load = 0.75 * across + 0.25 * along;
    let depth = (1.0 + 3.8 * (1.0 - load)).clamp(0.12, 2.6);
    let width = (2.4 + 2.5 * (across - 1.0)).clamp(1.1, 4.0);
    -depth * (0.5 + 0.5 * phase.sin()).powf(width)
}

fn relief_height(uv: Vec2, stretch: Vec2) -> f32 {
    let phase_u = TAU * (20.0 * uv.x + 0.39 * (TAU * 2.9 * uv.y).sin() + 0.27 * uv.y);
    let phase_v = TAU * (26.0 * uv.y + 0.47 * (TAU * 2.3 * uv.x).sin());
    let crease = (1.0 - stretch.y).clamp(0.0, 0.5)
        * (TAU * (12.0 * uv.y + 0.35 * (TAU * uv.x).sin()))
            .sin()
            .powi(3);
    0.013 * groove(phase_u, stretch.x, stretch.y)
        + 0.010 * groove(phase_v, stretch.y, stretch.x)
        + 0.04 * crease
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_across_groove_changes_its_depth_more_than_load_along_it() {
        let phase = TAU / 4.0;
        let resting = groove(phase, 1.0, 1.0);
        let across = groove(phase, 1.3, 1.0);
        let along = groove(phase, 1.0, 1.3);
        let compressed = groove(phase, 0.7, 1.0);
        assert!(across > along && along > resting && resting > compressed);
    }

    #[test]
    fn relief_offsets_render_vertices_and_recovers_after_unloading() {
        let surface = Surface::patch();
        let mut mesh = MicroMesh::new(&surface);
        let rest_mesh = mesh.points.clone();
        mesh.update(&surface, &surface.rest, false);
        assert!(mesh
            .points
            .iter()
            .zip(&rest_mesh)
            .any(|(a, b)| a.distance(*b) > 0.01));
        let compressed: Vec<_> = surface
            .rest
            .iter()
            .map(|p| *p * Vec3::new(1.0, 0.75, 1.0))
            .collect();
        mesh.update(&surface, &compressed, false);
        let compressed_base = mesh.points.clone();
        mesh.update(&surface, &compressed, true);
        assert!(mesh
            .points
            .iter()
            .zip(&compressed_base)
            .any(|(a, b)| a.distance(*b) > 0.027));
        mesh.update(&surface, &surface.rest, true);
        assert_eq!(mesh.points, rest_mesh);
    }
}
