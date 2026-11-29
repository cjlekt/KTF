use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use crate::data::{Surface, COLS, ROWS};
use crate::rig::Pose;
use glam::{Vec2, Vec3};

pub const STEP: f32 = 1.0 / 240.0;
const DISTANCE_UNITS: f32 = 100_000.0;
const SKIN_MIN_STRETCH: f32 = 0.86;
const SKIN_MAX_STRETCH: f32 = 1.14;
const PULL_EXTRA_TRAVEL: f32 = 2.75;

pub struct Material {
    pub stiffness: f32,
    pub recovery: f32,
    pub damping: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            stiffness: 1.0,
            recovery: 1.0,
            damping: 1.0,
        }
    }
}

struct SkinSupport {
    normals: Vec<Vec3>,
    firmness: Vec<f32>,
    travel: Vec<Vec2>,
    anatomical_mobility: Vec<f32>,
    mobility: Vec<f32>,
    predicted: Vec<Vec3>,
    edge_springs: Vec<usize>,
    pull_lift: f32,
    pull_allowance: Vec<f32>,
}

struct Spring {
    a: usize,
    b: usize,
    length: f32,
    stiffness: f32,
    longitudinal: f32,
}

pub struct Hit {
    pub point: Vec3,
    vertices: [usize; 3],
    weights: Vec3,
}

pub struct Grab {
    hit: Hit,
    neighbors: Vec<(usize, f32)>,
    deep_neighbors: Vec<(usize, f32)>,
    pub target: Vec3,
    pub normal: Vec3,
    radius: f32,
    gather_gain: f32,
    draw_direction: Option<Vec3>,
}

impl Grab {
    pub fn set_draw_direction(&mut self, offset: Vec3) {
        let tangent = offset - self.normal * offset.dot(self.normal);
        if tangent.length_squared() > 0.0004 {
            self.draw_direction = Some(tangent.normalize());
        }
    }
}

pub struct Simulation {
    pub surface: Surface,
    pub positions: Vec<Vec3>,
    pub material: Material,
    pub mask: Vec<f32>,
    pub(crate) mask_revision: u32,
    pub mobility_offset: f32,
    pub fiber_tension: f32,
    velocities: Vec<Vec3>,
    forces: Vec<Vec3>,
    springs: Vec<Spring>,
    edges: Vec<Vec<(usize, u32)>>,
    paint_edges: Vec<Vec<(usize, u32)>>,
    anchors: Vec<f32>,
    support: Vec<Vec3>,
    skin: Option<SkinSupport>,
    fitted_anatomy: bool,
    subcutaneous: Vec<f32>,
}

impl Simulation {
    pub fn new(surface: Surface) -> Self {
        Self::with_anatomy(surface, true)
    }

    pub fn imported(surface: Surface) -> Self {
        Self::with_anatomy(surface, false)
    }

    fn with_anatomy(surface: Surface, fitted_anatomy: bool) -> Self {
        let mut springs = Vec::new();
        let mut edge_springs = Vec::new();
        let mut edges = vec![Vec::new(); surface.rest.len()];
        let mut paint_edges = vec![Vec::new(); surface.rest.len()];
        let mut anchors = vec![30.0; surface.rest.len()];
        if surface.is_body() {
            let mut links = BTreeMap::new();
            for face in surface.faces() {
                for (i, &a) in face.iter().enumerate() {
                    for (j, &b) in face.iter().enumerate().skip(i + 1) {
                        if a == b {
                            continue;
                        }
                        let edge = j == i + 1 || (i == 0 && j + 1 == face.len());
                        let key = (a.min(b), a.max(b));
                        links
                            .entry(key)
                            .and_modify(|direct| *direct |= edge)
                            .or_insert(edge);
                    }
                }
            }
            for ((a, b), edge) in links {
                let span = surface.rest[b] - surface.rest[a];
                let length = span.length();
                let center = (surface.rest[a] + surface.rest[b]) * 0.5;
                let arm = smooth_unit((center.x.abs() - 0.48) / 0.31)
                    * smooth_unit((center.y - 1.15) / 0.34);
                let fiber = Vec3::Y.lerp(Vec3::X, arm).normalize_or_zero();
                let longitudinal = if fitted_anatomy {
                    span.normalize_or_zero().dot(fiber).powi(2)
                } else {
                    0.0
                };
                let distance = distance_units(length).max(1);
                // Polygon diagonals reduce the grid bias of brush distance.
                paint_edges[a].push((b, distance));
                paint_edges[b].push((a, distance));
                springs.push(Spring {
                    a,
                    b,
                    length,
                    stiffness: if edge { 175.0 } else { 52.0 },
                    longitudinal,
                });
                if edge {
                    edge_springs.push(springs.len() - 1);
                    edges[a].push((b, distance));
                    edges[b].push((a, distance));
                }
            }
        } else {
            // Direct, diagonal, and two-edge links resist stretch, shear, and bending.
            for row in 0..ROWS {
                for col in 0..COLS {
                    let a = row * COLS + col;
                    for (dx, dy, stiffness) in [
                        (1, 0, 130.0),
                        (0, 1, 130.0),
                        (1, 1, 65.0),
                        (-1, 1, 65.0),
                        (2, 0, 22.0),
                        (0, 2, 22.0),
                    ] {
                        let x = col as isize + dx;
                        let y = row + dy;
                        if (0..COLS as isize).contains(&x) && y < ROWS {
                            let b = y * COLS + x as usize;
                            if stiffness == 130.0 {
                                let distance =
                                    distance_units(surface.rest[a].distance(surface.rest[b]))
                                        .max(1);
                                edges[a].push((b, distance));
                                edges[b].push((a, distance));
                            }
                            springs.push(Spring {
                                a,
                                b,
                                length: surface.rest[a].distance(surface.rest[b]),
                                stiffness,
                                longitudinal: 0.0,
                            });
                        }
                    }
                }
            }

            for (i, stiffness) in anchors.iter_mut().enumerate() {
                let (row, col) = (i / COLS, i % COLS);
                let edge = row == 0 || col == 0 || row + 1 == ROWS || col + 1 == COLS;
                *stiffness = if edge { 34.0 } else { 9.0 };
            }
        }
        let positions = surface.rest.clone();
        let velocities = vec![Vec3::ZERO; positions.len()];
        let forces = velocities.clone();
        let mask = vec![1.0; positions.len()];
        let mut support = positions.clone();
        let skin = surface.is_body().then(|| {
            let mut normals = vec![Vec3::ZERO; support.len()];
            let mut firmness = vec![0.0; support.len()];
            if fitted_anatomy {
                Pose::default().solve_support(&surface.rest, &mut support, &mut firmness);
            }
            surface.normals(&support, &mut normals);
            let anatomical_mobility: Vec<_> = surface
                .rest
                .iter()
                .map(|&point| {
                    if fitted_anatomy {
                        body_mobility(point)
                    } else {
                        0.35
                    }
                })
                .collect();
            let travel = surface
                .rest
                .iter()
                .zip(&anatomical_mobility)
                .map(|(&point, &mobility)| {
                    skin_travel(if fitted_anatomy { point } else { Vec3::ZERO }, mobility)
                })
                .collect();
            SkinSupport {
                normals,
                firmness,
                travel,
                mobility: anatomical_mobility.clone(),
                anatomical_mobility,
                predicted: support.clone(),
                edge_springs,
                pull_lift: 0.0,
                pull_allowance: vec![0.0; support.len()],
            }
        });
        Self {
            surface,
            positions,
            material: Material::default(),
            mask_revision: 0,
            mask,
            mobility_offset: 0.0,
            fiber_tension: 0.35,
            velocities,
            forces,
            springs,
            edges,
            paint_edges,
            anchors,
            support,
            skin,
            fitted_anatomy,
            subcutaneous: Vec::new(),
        }
    }

    pub fn replace_rest(&mut self, rest: Vec<Vec3>) {
        let surface = Surface {
            rest,
            quads: self.surface.quads.clone(),
            body_faces: self.surface.body_faces.clone(),
        };
        let mut next = Self::with_anatomy(surface, self.fitted_anatomy);
        next.material = std::mem::take(&mut self.material);
        next.mask.clone_from(&self.mask);
        next.mask_revision = self.mask_revision;
        next.fiber_tension = self.fiber_tension;
        next.set_mobility_offset(self.mobility_offset);
        *self = next;
    }

    pub fn sculpt_region(&self, hit: &Hit, radius: f32) -> Vec<(usize, f32)> {
        self.region(hit, radius, false)
    }

    pub fn reset(&mut self) {
        self.positions.copy_from_slice(&self.support);
        self.velocities.fill(Vec3::ZERO);
        if let Some(skin) = &mut self.skin {
            skin.pull_lift = 0.0;
            skin.pull_allowance.fill(0.0);
        }
    }

    pub fn uses_demo_anatomy(&self) -> bool {
        self.fitted_anatomy && self.surface.is_body()
    }

    pub fn deformation_output(&self) -> crate::tissue_solver::DeformationOutput<'_> {
        crate::tissue_solver::DeformationOutput {
            positions: &self.positions,
        }
    }

    pub fn skin_support_normals(&self) -> &[Vec3] {
        self.skin.as_ref().map_or(&[], |skin| &skin.normals)
    }

    pub fn skin_support(&self) -> &[Vec3] {
        &self.support
    }

    pub fn is_settled(&self) -> bool {
        self.positions
            .iter()
            .zip(&self.support)
            .zip(&self.velocities)
            .all(|((p, rest), v)| p.distance_squared(*rest) < 1.0e-8 && v.length_squared() < 1.0e-6)
    }

    pub fn set_pose(&mut self, pose: Pose) {
        if let Some(skin) = &mut self.skin {
            let mut support = Vec::with_capacity(self.support.len());
            pose.solve_support(&self.surface.rest, &mut support, &mut skin.firmness);
            self.apply_skin_support(support, None);
        }
    }

    pub fn set_imported_support(&mut self, support: Vec<Vec3>) -> bool {
        if support.len() != self.support.len() || support.iter().any(|p| !p.is_finite()) {
            return false;
        }
        self.apply_skin_support(support, None)
    }

    pub fn clear_imported_firmness(&mut self) {
        if let Some(skin) = &mut self.skin {
            skin.firmness.fill(0.0);
        }
    }

    pub fn set_imported_firmness(&mut self, firmness: &[f32]) {
        if let Some(skin) = &mut self.skin {
            skin.firmness.copy_from_slice(firmness);
        }
    }

    pub fn set_animated_support(&mut self, support: Vec<Vec3>, zones: &[f32]) -> bool {
        if support.len() != self.support.len() || support.iter().any(|p| !p.is_finite()) {
            return false;
        }
        self.apply_skin_support(support, Some(zones))
    }

    fn apply_skin_support(&mut self, support: Vec<Vec3>, animated: Option<&[f32]>) -> bool {
        let Some(skin) = &mut self.skin else {
            return false;
        };
        self.surface.normals(&support, &mut skin.predicted);
        for (i, position) in self.positions.iter_mut().enumerate() {
            let offset = *position - self.support[i];
            let velocity = self.velocities[i];
            let before = skin.normals[i];
            let after = skin.predicted[i];
            if (offset != Vec3::ZERO || velocity != Vec3::ZERO)
                && before != Vec3::ZERO
                && after != Vec3::ZERO
            {
                let motion = glam::Quat::from_rotation_arc(before, after);
                *position = support[i] + motion * offset;
                self.velocities[i] = motion * velocity;
            } else {
                *position = support[i] + offset;
            }
            if let Some(zones) = animated {
                // Transfer the moving support at a fixed animation step, allowing the skin to lag.
                let local = 0.22 + 0.78 * zones.get(i).copied().unwrap_or(0.0);
                let lag = (self.support[i] - support[i]).clamp_length_max(0.032) * local;
                *position += lag * (0.16 + 0.40 * skin.mobility[i]);
            }
        }
        std::mem::swap(&mut skin.normals, &mut skin.predicted);
        self.support = support;
        self.refresh_support_lengths();
        true
    }

    fn refresh_support_lengths(&mut self) {
        for spring in &mut self.springs {
            spring.length = self.support[spring.a].distance(self.support[spring.b]);
        }
        for (i, neighbors) in self.edges.iter_mut().enumerate() {
            for (j, distance) in neighbors {
                *distance = distance_units(self.support[i].distance(self.support[*j])).max(1);
            }
        }
    }

    pub fn set_subcutaneous(&mut self, weights: Vec<f32>) {
        assert_eq!(weights.len(), self.positions.len());
        self.subcutaneous = weights;
    }

    pub fn grab(&self, hit: Hit, radius: f32, pinch: bool) -> Grab {
        let mut normal = Vec3::Z;
        let mut local_radius = radius;
        let neighbors = if let Some(skin) = &self.skin {
            let [a, b, c] = hit.vertices;
            let w = hit.weights;
            normal = (w.x * skin.normals[a] + w.y * skin.normals[b] + w.z * skin.normals[c])
                .normalize_or_zero();
            let mobility = w.x * skin.mobility[a] + w.y * skin.mobility[b] + w.z * skin.mobility[c];
            local_radius *= 0.36 + mobility * 0.83;
            self.region(&hit, local_radius, false)
        } else {
            self.positions
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    let weight = falloff(p.distance(hit.point), radius);
                    (weight > 0.0).then_some((i, weight))
                })
                .collect()
        };
        Grab {
            deep_neighbors: if self.subcutaneous.is_empty() {
                Vec::new()
            } else {
                self.region(&hit, local_radius * 1.55, false)
            },
            target: hit.point,
            hit,
            neighbors,
            normal,
            radius: local_radius,
            gather_gain: if pinch { 1.0 } else { 0.65 },
            draw_direction: None,
        }
    }

    fn region(&self, hit: &Hit, radius: f32, paint: bool) -> Vec<(usize, f32)> {
        // Brushes use the reference surface, so joint flexion and skin drag do not
        // change the size of a stroke in the material.
        let points = if paint {
            &self.surface.rest
        } else {
            &self.positions
        };
        let edges = if paint {
            &self.paint_edges
        } else {
            &self.edges
        };
        let [a, b, c] = hit.vertices;
        let w = hit.weights;
        let origin = { w.x * points[a] + w.y * points[b] + w.z * points[c] };
        let limit = distance_units(radius);
        let mut queue = BinaryHeap::new();
        let mut distances = vec![u32::MAX; self.positions.len()];
        let mut region = Vec::new();
        for i in hit.vertices {
            let distance = distance_units(points[i].distance(origin));
            if distance < distances[i] {
                distances[i] = distance;
                queue.push((Reverse(distance), i));
            }
        }
        while let Some((Reverse(distance), i)) = queue.pop() {
            if distance >= limit {
                break;
            }
            if distance != distances[i] {
                continue;
            }
            let distance_world = distance as f32 / DISTANCE_UNITS;
            let weight = if paint {
                1.0 - smooth_unit((distance_world / radius - 0.20) / 0.80)
            } else {
                falloff(distance_world, radius)
            };
            region.push((i, weight));
            for &(j, length) in &edges[i] {
                let next = distance.saturating_add(length);
                if next < limit && next < distances[j] {
                    distances[j] = next;
                    queue.push((Reverse(next), j));
                }
            }
        }
        region
    }

    pub fn overlay_values(&self, show_mobility: bool) -> &[f32] {
        if show_mobility {
            if let Some(skin) = &self.skin {
                return &skin.mobility;
            }
        }
        &self.mask
    }

    pub fn set_mobility_offset(&mut self, offset: f32) {
        self.mobility_offset = offset;
        if let Some(skin) = &mut self.skin {
            for i in 0..self.mask.len() {
                let location = if self.fitted_anatomy {
                    self.surface.rest[i]
                } else {
                    Vec3::ZERO
                };
                update_mobility(skin, i, location, self.mask[i], offset);
            }
        }
    }

    pub fn fill_mask(&mut self, weight: f32) {
        if self.mask.iter().all(|&current| current == weight) {
            return;
        }
        self.mask.fill(weight);
        self.mask_revision = self.mask_revision.wrapping_add(1);
        self.set_mobility_offset(self.mobility_offset);
    }

    pub fn paint(&mut self, hit: &Hit, radius: f32, erase: bool) {
        let mut changed = false;
        for (i, weight) in self.region(hit, radius, true) {
            let next = if erase {
                self.mask[i].min(1.0 - weight)
            } else {
                self.mask[i].max(weight)
            };
            if self.mask[i] == next {
                continue;
            }
            self.mask[i] = next;
            changed = true;
            if let Some(skin) = &mut self.skin {
                update_mobility(
                    skin,
                    i,
                    if self.fitted_anatomy {
                        self.surface.rest[i]
                    } else {
                        Vec3::ZERO
                    },
                    self.mask[i],
                    self.mobility_offset,
                );
            }
        }
        self.mask_revision = self.mask_revision.wrapping_add(u32::from(changed));
    }

    pub fn step(&mut self, grab: Option<&Grab>) {
        let body = self.surface.is_body();
        let damping = if body { 11.0 } else { 5.0 };
        let recovery_delta = self.material.recovery - 1.0;
        let damping_delta = self.material.damping - 1.0;
        let stiffness_delta = self.material.stiffness - 1.0;
        for (i, force) in self.forces.iter_mut().enumerate() {
            *force = (self.support[i] - self.positions[i])
                * self.anchors[i]
                * (1.0 + self.mask[i] * recovery_delta)
                - damping * (1.0 + self.mask[i] * damping_delta) * self.velocities[i];
        }

        if let Some(skin) = &self.skin {
            for (i, force) in self.forces.iter_mut().enumerate() {
                let normal = skin.normals[i];
                let mobility = skin.mobility[i];
                let offset = self.positions[i] - self.support[i];
                let height = normal.dot(offset);
                let firmness = skin.firmness[i];
                let grip = 62.0 * (1.0 - mobility) + 28.0 * firmness;
                let contact = 88.0 + 112.0 * (1.0 - mobility) + 123.0 * firmness;
                *force -= grip * offset + normal * (contact * height);
            }
        }

        for spring in &self.springs {
            let delta = self.positions[spring.b] - self.positions[spring.a];
            let length = delta.length();
            if length > 1.0e-6 {
                let influence = 0.5 * (self.mask[spring.a] + self.mask[spring.b]);
                let extension = length - spring.length;
                let reinforcement = if extension > 0.0 {
                    1.0 + influence * self.fiber_tension * spring.longitudinal
                } else {
                    1.0
                };
                let force = delta
                    * (spring.stiffness
                        * reinforcement
                        * (1.0 + influence * stiffness_delta)
                        * extension
                        / length);
                self.forces[spring.a] += force;
                self.forces[spring.b] -= force;
            }
        }

        if let Some(skin) = &mut self.skin {
            for value in &mut skin.pull_allowance {
                // Leave time for a released crest to settle before restoring the travel limit.
                *value *= 1.0 - STEP / 0.24;
                if *value < 0.0001 {
                    *value = 0.0;
                }
            }
        }
        if let Some(grab) = grab {
            self.apply_grab(grab);
        } else if let Some(skin) = &mut self.skin {
            skin.pull_lift = 0.0;
        }

        for i in 0..self.positions.len() {
            self.velocities[i] += STEP * self.forces[i];
            self.positions[i] += STEP * self.velocities[i];
        }
        if let Some(skin) = &mut self.skin {
            skin.predicted.copy_from_slice(&self.positions);
            self.constrain_skin();
        }
    }

    fn apply_grab(&mut self, grab: &Grab) {
        let [a, b, c] = grab.hit.vertices;
        let w = grab.hit.weights;
        let Some(skin) = &mut self.skin else {
            let point = w.x * self.positions[a] + w.y * self.positions[b] + w.z * self.positions[c];
            let speed =
                w.x * self.velocities[a] + w.y * self.velocities[b] + w.z * self.velocities[c];
            let force = 520.0 * (grab.target - point).clamp_length_max(1.5) - 25.0 * speed;
            for &(i, weight) in &grab.neighbors {
                self.forces[i] += weight * force;
            }
            return;
        };

        let surface_point = w.x * self.support[a] + w.y * self.support[b] + w.z * self.support[c];
        let command = grab.target - grab.hit.point;
        let lift = command.dot(grab.normal);
        let slide = command - grab.normal * lift;
        let lateral = slide.length();
        let draw = lift.max(0.0).max(lateral * 0.65);
        let prestretch = smooth_unit(lift / 0.059);
        let recruitment = smooth_unit((draw - 0.044) / 0.125);
        let normal_lift = smooth_unit((lift - 0.024) / 0.108);
        let lateral_lift = 0.20 * smooth_unit((lateral - 0.018) / 0.075);
        let press = smooth_unit(-lift / 0.09);
        let directional_lift = if grab.draw_direction.is_some() || lateral > 0.020 {
            // The raised strip approaches its full height before the shoulder stops gathering.
            normal_lift / (1.0 + 0.76 * normal_lift)
        } else {
            normal_lift
        };
        let lift_target = directional_lift.max(lateral_lift * (1.0 - press));
        let outward_ratio = lift.max(0.0) / (lift.max(0.0) + 0.80 * lateral + 1.0e-5);
        let outward_pull = smooth_unit((outward_ratio - 0.52) / 0.43);
        skin.pull_lift += (lift_target - skin.pull_lift) * (STEP / 0.042);
        let captured_span = [a, b, c]
            .into_iter()
            .map(|i| self.support[i].distance(surface_point))
            .fold(0.0, f32::max);
        // Resolve the shoulder over several edges, with a nearly level center next to the grip.
        let width = (2.8 * captured_span / grab.radius).clamp(0.53, 0.72);
        let draw_axis = grab
            .draw_direction
            .or_else(|| (lateral > 0.020).then(|| slide / lateral));
        let cross_axis = draw_axis.map(|axis| grab.normal.cross(axis).normalize_or_zero());

        // A broader compliant layer indents beneath the contact and redistributes
        // some tissue toward its shoulder. Distances follow connected mesh edges.
        for &(i, weight) in &grab.deep_neighbors {
            let normal = skin.normals[i];
            let depth = self.subcutaneous[i] * grab.radius.min(0.3);
            let displacement = deep_profile(weight, press, skin.pull_lift) * depth;
            self.forces[i] += normal * (340.0 * displacement);
        }
        for &(i, falloff) in &grab.neighbors {
            let normal = skin.normals[i];
            let mut travel = skin.travel[i];
            let offset = self.positions[i] - self.support[i];
            let normalized_distance = (1.0 - falloff.sqrt()).max(0.0).sqrt();
            let local_slide = slide - normal * slide.dot(normal);
            let inward = surface_point - self.support[i];
            let across_skin = (inward - normal * inward.dot(normal)) / grab.radius;

            // Deeper pulls recruit skin from the shoulder while the lifted center follows the grip.
            let shoulder = smooth_unit(normalized_distance / 0.48);
            let gather = across_skin.clamp_length_max(1.0)
                * (travel.x
                    * (0.40 * prestretch + 1.09 * recruitment * shoulder)
                    * falloff
                    * grab.gather_gain);
            let drag = local_slide.clamp_length_max(0.68 * travel.x) * falloff;
            let distance = cross_axis.map_or(normalized_distance, |axis| {
                (0.60 * normalized_distance.powi(2) + 1.68 * across_skin.dot(axis).powi(2)).sqrt()
            });
            let profile = smooth_unit((1.0 - distance / width) / 0.76);
            let plateau = smooth_unit((1.0 - distance / width) / 0.48);
            let compliance = 0.50 + 0.50 * skin.mobility[i];
            let bonus = outward_pull * compliance * (1.0 - 0.35 * skin.firmness[i]);
            let height = travel.y
                * ((0.81 + 1.50 * bonus) * skin.pull_lift * profile - 0.28 * press * falloff);
            let allowance = bonus * skin.pull_lift * profile;

            skin.pull_allowance[i] = skin.pull_allowance[i].max(allowance);
            if height > 0.0 {
                travel.y *= 1.0 + PULL_EXTRA_TRAVEL * skin.pull_allowance[i];
            }
            let goal = bounded_skin_offset(gather + drag + normal * height, normal, travel);
            // Keep the grip responsive while fading the coupling toward its perimeter.
            let coverage = smooth_unit(falloff);
            let error = goal - offset;
            let axial_error = error.dot(normal);
            let tangent_error = error - normal * axial_error;
            let spring = tangent_error * 345.0 + normal * (axial_error * (125.0 + 780.0 * plateau));
            self.forces[i] += coverage * (spring - 25.0 * self.velocities[i]);
        }
    }

    fn constrain_skin(&mut self) {
        let Some(skin) = &self.skin else { return };
        // Solve edge strain relative to the posed support, then enforce the skin's travel envelope.
        for _ in 0..3 {
            for &link in &skin.edge_springs {
                let spring = &self.springs[link];
                let delta = self.positions[spring.b] - self.positions[spring.a];
                let peak_allowance =
                    skin.pull_allowance[spring.a].max(skin.pull_allowance[spring.b]);
                let range = [
                    (spring.length * SKIN_MIN_STRETCH).max(1.0e-6),
                    (spring.length * (SKIN_MAX_STRETCH + 0.34 * peak_allowance)).max(1.0e-6),
                ];
                let length_sq = delta.length_squared();
                if length_sq > 1.0e-12
                    && (length_sq < range[0] * range[0] || length_sq > range[1] * range[1])
                {
                    let length = length_sq.sqrt();
                    let correction =
                        delta * (0.5 * (1.0 - length.clamp(range[0], range[1]) / length));
                    self.positions[spring.a] += correction;
                    self.positions[spring.b] -= correction;
                }
            }
            for (i, position) in self.positions.iter_mut().enumerate() {
                let offset = *position - self.support[i];
                let normal = skin.normals[i];
                let mut travel = skin.travel[i];
                if let Some(&softness) = self.subcutaneous.get(i) {
                    travel.y += 0.037 * softness;
                }
                if offset.dot(normal) > 0.0 {
                    travel.y *= 1.0 + PULL_EXTRA_TRAVEL * skin.pull_allowance[i];
                }
                let bounded = bounded_skin_offset(offset, normal, travel);
                if offset != bounded {
                    *position = self.support[i] + bounded;
                }
            }
        }
        for (i, velocity) in self.velocities.iter_mut().enumerate() {
            *velocity += (self.positions[i] - skin.predicted[i]) / STEP;
        }
    }

    pub fn pick(&self, origin: Vec3, direction: Vec3) -> Option<Hit> {
        self.pick_on(&self.positions, origin, direction)
    }

    pub fn pick_on(&self, positions: &[Vec3], origin: Vec3, direction: Vec3) -> Option<Hit> {
        let mut nearest = f32::INFINITY;
        let mut hit = None;
        for face in self.surface.faces() {
            for edge in face[1..].windows(2) {
                let vertices = [face[0], edge[0], edge[1]];
                let [p, q, r] = vertices.map(|i| positions[i]);
                if let Some((distance, weights)) = ray_triangle(origin, direction, p, q, r) {
                    if distance < nearest {
                        nearest = distance;
                        hit = Some(Hit {
                            point: origin + direction * distance,
                            vertices,
                            weights,
                        });
                    }
                }
            }
        }
        hit
    }
}

fn deep_profile(weight: f32, pressure: f32, pull: f32) -> f32 {
    let r2 = 1.0 - weight.sqrt();
    // A narrow negative center, a lower positive shoulder, and zero at the boundary.
    pressure * weight * (0.85 * r2 - 0.20) + 0.075 * pull * weight
}

#[test]
fn deep_contact_indents_and_displaces_the_shoulder_only_under_load() {
    assert!(deep_profile(1.0, 1.0, 0.0) < 0.0);
    assert!(deep_profile(0.25, 1.0, 0.0) > 0.0);
    assert!(deep_profile(0.5, 0.0, 1.0) > 0.0);
    assert_eq!(deep_profile(0.0, 1.0, 1.0), 0.0);
    assert_eq!(deep_profile(0.5, 0.0, 0.0), 0.0);
}

fn body_mobility(point: Vec3) -> f32 {
    let mirrored = Vec3::new(point.x.abs(), point.y, point.z);
    let abdomen = soft_zone(
        point,
        Vec3::new(0.0, 0.69, 0.60),
        Vec3::new(0.60, 0.56, 0.46),
    );
    let armpit = soft_zone(
        mirrored,
        Vec3::new(0.54, 1.48, 0.32),
        Vec3::new(0.33, 0.29, 0.37),
    );
    let inner_thigh = soft_zone(
        mirrored,
        Vec3::new(0.19, -0.23, 0.49),
        Vec3::new(0.27, 0.61, 0.44),
    );
    0.14 + (0.77 * abdomen).max(0.73 * armpit).max(0.65 * inner_thigh)
}

fn soft_zone(point: Vec3, center: Vec3, extent: Vec3) -> f32 {
    let proximity = (1.0 - ((point - center) / extent).length_squared()).clamp(0.0, 1.0);
    proximity * proximity * (3.0 - 2.0 * proximity)
}

fn update_mobility(skin: &mut SkinSupport, i: usize, point: Vec3, mask: f32, offset: f32) {
    let effective = (skin.anatomical_mobility[i] + mask * offset).clamp(0.0, 1.0);
    skin.mobility[i] = effective;
    skin.travel[i] = skin_travel(point, effective);
}

fn skin_travel(point: Vec3, mobility: f32) -> Vec2 {
    let extremity = ((point.x.abs() - 1.57) / 0.30)
        .clamp(0.0, 1.0)
        .max(((-point.y - 1.49) / 0.34).clamp(0.0, 1.0));
    Vec2::new(0.033, 0.009).lerp(Vec2::new(0.088, 0.047), mobility) * (1.0 - 0.40 * extremity)
}

fn bounded_skin_offset(offset: Vec3, normal: Vec3, travel: Vec2) -> Vec3 {
    let height = offset.dot(normal);
    let tangent = offset - normal * height;
    let height_limit = if height < 0.0 {
        travel.y * 0.50
    } else {
        travel.y
    };
    let extent_squared =
        tangent.length_squared() / (travel.x * travel.x) + (height / height_limit).powi(2);
    if extent_squared > 1.0 {
        offset / extent_squared.sqrt()
    } else {
        offset
    }
}

fn smooth_unit(amount: f32) -> f32 {
    let amount = amount.clamp(0.0, 1.0);
    amount * amount * (3.0 - 2.0 * amount)
}

fn distance_units(distance: f32) -> u32 {
    (distance * DISTANCE_UNITS).round() as u32
}

fn falloff(distance: f32, radius: f32) -> f32 {
    (1.0 - (distance / radius).powi(2)).max(0.0).powi(2)
}

pub(crate) fn ray_triangle(
    origin: Vec3,
    ray: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
) -> Option<(f32, Vec3)> {
    let ab = b - a;
    let ac = c - a;
    let p = ray.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1.0e-7 {
        return None;
    }
    let t = origin - a;
    let v = t.dot(p) / det;
    let q = t.cross(ab);
    let w = ray.dot(q) / det;
    let distance = ac.dot(q) / det;
    (v >= 0.0 && w >= 0.0 && v + w <= 1.0 && distance > 0.0)
        .then_some((distance, Vec3::new(1.0 - v - w, v, w)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_is_an_equilibrium() {
        let mut sim = Simulation::new(Surface::patch());
        for _ in 0..240 {
            sim.step(None);
        }
        assert_eq!(sim.positions, sim.surface.rest);
    }

    #[test]
    fn grab_moves_surface_then_it_recovers() {
        let mut sim = Simulation::new(Surface::patch());
        let hit = sim.pick(Vec3::new(0.05, 0.06, 5.0), -Vec3::Z).unwrap();
        let mut grab = sim.grab(hit, 0.85, false);
        grab.target += 0.8 * Vec3::Z;
        for _ in 0..150 {
            sim.step(Some(&grab));
        }
        let error = |sim: &Simulation| {
            sim.positions
                .iter()
                .zip(&sim.surface.rest)
                .map(|(a, b)| a.distance(*b))
                .fold(0.0, f32::max)
        };
        assert!(error(&sim) > 0.25);
        for _ in 0..1000 {
            sim.step(None);
        }
        assert!(error(&sim) < 0.005);
        sim.reset();
        assert_eq!(sim.positions, sim.surface.rest);
    }

    #[test]
    fn pick_returns_nearest_surface_and_rejects_miss() {
        let sim = Simulation::new(Surface::patch());
        let start = Vec3::new(0.1, 0.12, 5.0);
        assert!(sim.pick(start, -Vec3::Z).unwrap().point.z > 0.4);
        assert!(sim.pick(start, Vec3::Z).is_none());
        assert!(sim.pick(start + 10.0 * Vec3::X, -Vec3::Z).is_none());
        assert!(sim.pick(start - 10.0 * Vec3::Z, Vec3::Z).is_some());
    }

    #[test]
    fn imported_body_can_be_painted_deformed_and_recovered() {
        let mut sim = Simulation::new(Surface::body());
        assert_eq!(sim.positions.len(), 22_955);
        assert_eq!(sim.surface.faces().count(), 22_915);
        assert_eq!(sim.surface.faces().filter(|f| f.len() == 4).count(), 22_868);
        let hit = sim.pick(Vec3::new(0.0, 0.75, 5.0), -Vec3::Z).unwrap();
        sim.mask.fill(0.0);
        sim.paint(&hit, 0.30, false);
        assert!(sim.mask.iter().any(|&mask| mask > 0.9));
        assert!(sim.mask.iter().filter(|&&mask| mask > 0.0).count() < sim.positions.len() / 8);
        let mut grab = sim.grab(hit, 0.30, false);
        grab.target += Vec3::new(3.0, 1.0, 0.5);
        sim.material.stiffness = 2.5;
        for _ in 0..120 {
            sim.step(Some(&grab));
        }
        let displacement = |sim: &Simulation| {
            sim.positions
                .iter()
                .zip(&sim.surface.rest)
                .map(|(p, rest)| p.distance(*rest))
                .fold(0.0, f32::max)
        };
        assert!((0.014..=0.089).contains(&displacement(&sim)));
        let skin = sim.skin.as_ref().unwrap();
        for (i, point) in sim.positions.iter().enumerate() {
            let offset = *point - sim.support[i];
            let height = offset.dot(skin.normals[i]);
            assert!((-0.5 * skin.travel[i].y - 1e-5..=skin.travel[i].y + 1e-5).contains(&height));
            if sim.support[i].distance(grab.hit.point) > 0.60 {
                assert!(offset.length() < 0.003, "distant deformation: {offset:?}");
            }
        }
        for _ in 0..610 {
            sim.step(None);
        }
        assert!(sim.positions.iter().all(|p| p.is_finite()));
        assert!(displacement(&sim) < 0.002);
    }

    #[test]
    fn material_changes_are_weighted_by_the_mask() {
        let make_sim = || {
            let surface = Surface {
                rest: vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y],
                quads: Vec::new(),
                body_faces: vec![vec![0, 1, 2, 3].into_boxed_slice()],
            };
            let mut sim = Simulation::new(surface);
            sim.fiber_tension = 0.0;
            sim.positions[1] += Vec3::X * 0.012;
            sim.velocities[1] = Vec3::X * 0.4;
            sim
        };
        let mut baseline = make_sim();
        baseline.step(None);
        let expected = baseline.velocities[1].x;
        for (index, configure) in [
            (
                0,
                (|m: &mut Material| m.stiffness = 2.0) as fn(&mut Material),
            ),
            (1, |m: &mut Material| m.recovery = 2.0),
            (2, |m: &mut Material| m.damping = 2.0),
        ] {
            let mut unmasked = make_sim();
            let mut masked = make_sim();
            configure(&mut unmasked.material);
            configure(&mut masked.material);
            unmasked.mask.fill(0.0);
            masked.mask.fill(0.5);
            unmasked.step(None);
            masked.step(None);
            assert_eq!(unmasked.velocities[1].x, expected);
            assert!(
                masked.velocities[1].x < expected,
                "material parameter {index}"
            );
        }
    }

    #[test]
    fn hand_grab_keeps_the_posed_arm_and_elbow_in_place() {
        let mut sim = Simulation::new(Surface::body());
        sim.set_pose(Pose {
            left_elbow: 64.0,
            ..Pose::default()
        });
        let i = sim
            .surface
            .rest
            .iter()
            .enumerate()
            .filter(|(_, p)| p.x > 1.70)
            .min_by(|(_, a), (_, b)| {
                a.distance_squared(Vec3::new(1.80, 1.63, 0.28))
                    .total_cmp(&b.distance_squared(Vec3::new(1.80, 1.63, 0.28)))
            })
            .unwrap()
            .0;
        let target = sim.positions[i];
        let hit = sim.pick(target + Vec3::Z * 4.0, -Vec3::Z).unwrap();
        assert!(hit.point.distance(target) < 0.20);
        let mut grab = sim.grab(hit, 0.30, false);
        grab.target += Vec3::new(1.0, -4.0, 1.5);
        for _ in 0..160 {
            sim.step(Some(&grab));
        }
        let moved = sim
            .positions
            .iter()
            .zip(&sim.support)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0, f32::max);
        assert!((0.002..0.040).contains(&moved), "hand displacement {moved}");
        assert!(sim.positions.iter().zip(&sim.support).all(|(point, base)| {
            base.distance(grab.hit.point) < 0.50 || point.distance(*base) < 0.001
        }));
        let skin = sim.skin.as_ref().unwrap();
        let excessive_strain = skin
            .edge_springs
            .iter()
            .filter(|&&link| {
                let edge = &sim.springs[link];
                let length = sim.positions[edge.a].distance(sim.positions[edge.b]);
                edge.length > 0.001 && !(0.80..=1.20).contains(&(length / edge.length))
            })
            .count();
        assert_eq!(excessive_strain, 0);
        sim.reset();
        assert_eq!(sim.positions, sim.support);
        assert_ne!(sim.positions, sim.surface.rest);
    }

    #[test]
    fn equal_pinch_lifts_and_gathers_more_skin_on_the_abdomen() {
        let mut sim = Simulation::new(Surface::body());
        let probe = |sim: &mut Simulation, x, y| {
            sim.reset();
            let hit = sim.pick(Vec3::new(x, y, 5.0), -Vec3::Z).unwrap();
            let mut grab = sim.grab(hit, 0.29, true);
            grab.target += grab.normal * 0.25;
            let radius = grab
                .neighbors
                .iter()
                .map(|&(i, _)| sim.support[i].distance(grab.hit.point))
                .fold(0.0, f32::max);
            for _ in 0..90 {
                sim.step(Some(&grab));
            }
            let lifted = sim
                .positions
                .iter()
                .zip(&sim.support)
                .map(|(p, base)| (*p - *base).dot(grab.normal))
                .fold(0.0, f32::max);
            let skin = sim.skin.as_ref().unwrap();
            let gathered = grab.neighbors.iter().any(|&(i, weight)| {
                let n = skin.normals[i];
                let toward = grab.hit.point - sim.support[i];
                let tangent = (toward - n * toward.dot(n)).normalize_or_zero();
                weight > 0.15
                    && weight < 0.65
                    && (sim.positions[i] - sim.support[i]).dot(tangent) > 0.001
            });
            (radius, lifted, gathered)
        };
        let belly = probe(&mut sim, 0.0, 0.69);
        let forearm = probe(&mut sim, 1.43, 1.63);
        assert!(belly.0 > forearm.0 * 1.5, "{belly:?} vs {forearm:?}");
        assert!(belly.1 > forearm.1 * 1.5, "{belly:?} vs {forearm:?}");
        assert!(belly.2, "pinch should gather nearby skin");
    }

    #[test]
    fn mobility_offset_changes_only_vertices_in_the_painted_area() {
        let mut sim = Simulation::new(Surface::body());
        let initial = sim.overlay_values(true).to_vec();
        sim.fill_mask(0.0);
        let hit = sim.pick(Vec3::new(1.43, 1.63, 5.0), -Vec3::Z).unwrap();
        sim.paint(&hit, 0.13, false);
        sim.set_mobility_offset(0.5);
        let mobility = sim.overlay_values(true);
        assert!(mobility.iter().zip(&initial).any(|(a, b)| a - b > 0.25));
        assert!(mobility
            .iter()
            .zip(&initial)
            .zip(&sim.mask)
            .all(|((a, b), &w)| w > 0.0 || a == b));
    }

    #[test]
    fn material_brush_is_invariant_under_deep_pose() {
        let mut sim = Simulation::new(Surface::body());
        let hit = sim.pick(Vec3::new(1.10, 1.63, 5.0), -Vec3::Z).unwrap();
        sim.fill_mask(0.0);
        sim.paint(&hit, 0.18, false);
        let rest_stamp = sim.mask.clone();
        let [a, b, c] = hit.vertices;
        sim.set_pose(Pose {
            left_elbow: 140.0,
            ..Pose::default()
        });
        let posed_hit = Hit {
            point: hit.weights.x * sim.positions[a]
                + hit.weights.y * sim.positions[b]
                + hit.weights.z * sim.positions[c],
            ..hit
        };
        sim.fill_mask(0.0);
        sim.paint(&posed_hit, 0.18, false);
        assert_eq!(sim.mask, rest_stamp);
        assert!(sim.mask.iter().any(|&weight| weight == 1.0));
        assert!(sim.mask.iter().any(|&weight| weight > 0.0 && weight < 1.0));
    }

    #[test]
    fn fibers_resist_masked_longitudinal_tension_and_leave_compression_alone() {
        let force_at = |angle: bool, stretch: f32, mask: f32, anisotropy: f32| {
            let edge = if angle { Vec3::Y } else { Vec3::X };
            let other = if angle { Vec3::X } else { Vec3::Y };
            let surface = Surface {
                rest: vec![Vec3::ZERO, edge, edge + other, other],
                quads: Vec::new(),
                body_faces: vec![vec![0, 1, 2, 3].into()],
            };
            let mut sim = Simulation::new(surface);
            sim.fill_mask(mask);
            sim.fiber_tension = anisotropy;
            sim.positions[1] *= stretch;
            sim.positions[2] = edge * stretch + other;
            sim.step(None);
            sim.forces[1].dot(edge).abs()
        };
        let against = |along, stretch, mask| {
            force_at(along, stretch, mask, 0.8) - force_at(along, stretch, mask, 0.0)
        };
        assert!(against(true, 1.08, 1.0) > against(false, 1.08, 1.0) + 5.0);
        assert_eq!(against(true, 0.92, 1.0), 0.0);
        assert_eq!(against(true, 1.08, 0.0), 0.0);
    }

    #[test]
    fn gentle_pinch_gathers_on_the_support_before_lifting_the_center() {
        let mut sim = Simulation::new(Surface::body());
        let hit = sim.pick(Vec3::new(0.0, 0.69, 5.0), -Vec3::Z).unwrap();
        let mut grab = sim.grab(hit, 0.29, true);
        grab.target += grab.normal * 0.026;
        for _ in 0..100 {
            sim.step(Some(&grab));
        }

        let measures = |sim: &Simulation, grab: &Grab| {
            let skin = sim.skin.as_ref().unwrap();
            let mut slide: f32 = 0.0;
            let mut crest: f32 = 0.0;
            let mut fringe: f32 = 0.0;
            for &(i, weight) in &grab.neighbors {
                let offset = sim.positions[i] - sim.support[i];
                let n = skin.normals[i];
                let normal_move = offset.dot(n);
                slide = slide.max((offset - n * normal_move).length());
                crest = crest.max(normal_move);
                if weight < 0.48 {
                    fringe = fringe.max(normal_move);
                }
            }
            (slide, crest, fringe)
        };
        let early = measures(&sim, &grab);
        assert!(early.0 > 0.0015 && early.1 < 0.004, "{early:?}");
        grab.target = grab.hit.point + grab.normal * 0.23;
        for _ in 0..150 {
            sim.step(Some(&grab));
        }
        let drawn = measures(&sim, &grab);
        assert!(drawn.1 > 0.038 && drawn.2 < drawn.1 * 0.29, "{drawn:?}");
        for _ in 0..630 {
            sim.step(None);
        }
        assert!(sim.is_settled());
    }

    #[test]
    fn directional_pinch_limits_the_crest_and_recruits_the_shoulder_later() {
        let mut sim = Simulation::new(Surface::body());
        let hit = sim.pick(Vec3::new(0.0, 0.69, 5.0), -Vec3::Z).unwrap();
        let mut grab = sim.grab(hit, 0.30, true);
        grab.set_draw_direction(Vec3::X);
        let mut measure = |lift: f32| {
            grab.target = grab.hit.point + grab.normal * lift;
            for _ in 0..150 {
                sim.step(Some(&grab));
            }
            let skin = sim.skin.as_ref().unwrap();
            let mut crest: f32 = 0.0;
            let mut gathering: f32 = 0.0;
            for &(i, _) in &grab.neighbors {
                let normal = skin.normals[i];
                let offset = sim.positions[i] - sim.support[i];
                crest = crest.max(offset.dot(normal));
                let toward = grab.hit.point - sim.support[i];
                if (0.105..0.18).contains(&toward.length()) {
                    let tangent = (toward - normal * toward.dot(normal)).normalize_or_zero();
                    gathering = gathering.max(offset.dot(tangent));
                }
            }
            (crest, gathering)
        };
        let early = measure(0.055);
        let formed = measure(0.12);
        let drawn = measure(0.18);
        assert!((0.006..0.020).contains(&early.0), "{early:?}");
        assert!((0.034..0.058).contains(&drawn.0), "{drawn:?}");
        assert!(
            (drawn.0 - formed.0).abs() < 0.012,
            "{formed:?} -> {drawn:?}"
        );
        assert!(
            drawn.1 > early.1 * 2.5 && drawn.1 > formed.1 + 0.0015,
            "{early:?}, {formed:?}, {drawn:?}"
        );
    }

    #[test]
    fn active_thigh_changes_the_support_and_preserves_free_skin() {
        let mut sim = Simulation::new(Surface::body());
        let nearest = |p| {
            sim.surface
                .rest
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
                .unwrap()
                .0
        };
        let back = nearest(Vec3::new(0.31, -0.37, 0.19));
        let front = nearest(Vec3::new(0.31, -0.38, 0.58));
        let other_leg = nearest(Vec3::new(-0.31, -0.37, 0.19));
        let passive = Pose {
            left_knee: 90.0,
            muscle_tone: 0.0,
            ..Pose::default()
        };
        sim.set_pose(passive);
        let relaxed = [
            sim.support[back],
            sim.support[front],
            sim.support[other_leg],
        ];
        let relaxed_firmness = sim.skin.as_ref().unwrap().firmness[back];
        let n = sim.skin_support_normals()[back];
        sim.positions[back] += n * 0.007;
        sim.mask[back] = 0.42;

        sim.set_pose(Pose {
            muscle_tone: 1.0,
            ..passive
        });
        assert!(relaxed[0].z - sim.support[back].z > 0.006);
        assert!(relaxed[1].z - sim.support[front].z > 0.002);
        assert_eq!(relaxed[2], sim.support[other_leg]);
        assert!(sim.skin.as_ref().unwrap().firmness[back] > relaxed_firmness + 0.1);
        let gap = (sim.positions[back] - sim.support[back]).dot(sim.skin_support_normals()[back]);
        assert!((gap - 0.007).abs() < 1e-5 && sim.mask[back] == 0.42);
        for _ in 0..360 {
            sim.step(None);
        }
        assert!(sim.is_settled());
    }

    #[test]
    fn imported_support_rotates_skin_offsets_without_changing_material_masks() {
        let surface = Surface {
            rest: vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y],
            quads: Vec::new(),
            body_faces: vec![vec![0, 1, 2, 3].into()],
        };
        let mut sim = Simulation::imported(surface);
        sim.fill_mask(0.42);
        sim.positions[0] += Vec3::Z * 0.02;
        let rotor = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let pose = sim.surface.rest.iter().map(|&p| rotor * p).collect();
        assert!(sim.set_imported_support(pose));
        assert!(sim.positions[0].distance(Vec3::X * 0.02) < 1e-6);
        assert!(sim.mask.iter().all(|&weight| weight == 0.42));
        assert!(!sim.set_imported_support(vec![Vec3::ZERO]));
    }
}
