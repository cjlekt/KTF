use glam::Vec3;
use std::collections::BTreeSet;

/// Read-only geometry at the boundary with the renderer. Legacy state uses KTF units.
pub struct DeformationOutput<'a> {
    pub positions: &'a [Vec3],
}

pub struct PhysicsState {
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
}

impl PhysicsState {
    pub fn output(&self) -> DeformationOutput<'_> {
        DeformationOutput {
            positions: &self.positions,
        }
    }
}

struct Tet {
    nodes: [usize; 4],
    rest_volume: f32,
}

struct RestProfile {
    positions: Vec<Vec3>,
    tetrahedra: Vec<Tet>,
    edges: Vec<([usize; 2], f32)>,
    inverse_mass: Vec<f32>,
    skin: Option<SkinShell>,
}

impl RestProfile {
    fn new(
        positions: Vec<Vec3>,
        elements: &[[usize; 4]],
        inverse_mass: Vec<f32>,
    ) -> Result<Self, &'static str> {
        if positions.len() != inverse_mass.len()
            || positions.iter().any(|p| !p.is_finite())
            || inverse_mass.iter().any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err("Invalid rest positions or inverse masses");
        }
        let mut tetrahedra = Vec::with_capacity(elements.len());
        let mut unique_edges = BTreeSet::new();
        for &nodes in elements {
            if nodes.iter().any(|&i| i >= positions.len()) {
                return Err("Invalid tetrahedron node index");
            }
            let rest_volume = volume(nodes.map(|i| positions[i])).0;
            if !rest_volume.is_finite() || rest_volume <= 1e-9 {
                return Err("Nonpositive or degenerate rest volume");
            }
            tetrahedra.push(Tet { nodes, rest_volume });
            for i in 0..4 {
                for j in i + 1..4 {
                    unique_edges.insert([nodes[i].min(nodes[j]), nodes[i].max(nodes[j])]);
                }
            }
        }
        let edges = unique_edges
            .into_iter()
            .map(|nodes| (nodes, positions[nodes[0]].distance(positions[nodes[1]])))
            .collect();
        Ok(Self {
            positions,
            tetrahedra,
            edges,
            inverse_mass,
            skin: None,
        })
    }

    fn initial_state(&self) -> PhysicsState {
        PhysicsState {
            positions: self.positions.clone(),
            velocities: vec![Vec3::ZERO; self.positions.len()],
        }
    }
}

struct SkinAttachment {
    skin: usize,
    support: usize,
    frame: [usize; 3],
    thickness: f32,
}

struct SkinShell {
    patches: Vec<ShellPatch>,
    attachments: Vec<SkinAttachment>,
    membrane: Vec<([usize; 2], f32)>,
    bending: Vec<([usize; 2], f32)>,
}

impl SkinShell {
    fn new(
        profile: &mut RestProfile,
        support_nodes: &[usize],
        faces: &[[usize; 3]],
        thickness: f32,
    ) -> Result<Self, &'static str> {
        if !thickness.is_finite()
            || thickness <= 0.0
            || support_nodes.iter().any(|&i| i >= profile.positions.len())
        {
            return Err("Invalid skin support");
        }
        let first = profile.positions.len();
        let mut hinges = std::collections::BTreeMap::<[usize; 2], Vec<usize>>::new();
        let mut frames = vec![None; support_nodes.len()];
        for &face in faces {
            if face.iter().any(|&i| i >= support_nodes.len()) {
                return Err("Invalid skin face");
            }
            let [a, b, c] = face.map(|i| profile.positions[support_nodes[i]]);
            if (b - a).cross(c - a).length_squared() < 1e-12 {
                return Err("Degenerate skin face");
            }
            for corner in 0..3 {
                let i = face[corner];
                let j = face[(corner + 1) % 3];
                let opposite = face[(corner + 2) % 3];
                frames[i].get_or_insert(face.map(|v| support_nodes[v]));
                hinges
                    .entry([i.min(j) + first, i.max(j) + first])
                    .or_default()
                    .push(opposite + first);
            }
        }
        if frames.iter().any(Option::is_none) || hinges.values().any(|v| v.len() > 2) {
            return Err("Skin must have valid support frames and manifold edges");
        }
        let attachments: Vec<_> = support_nodes
            .iter()
            .zip(frames)
            .enumerate()
            .map(|(i, (&support, frame))| SkinAttachment {
                skin: first + i,
                support,
                frame: frame.unwrap(),
                thickness,
            })
            .collect();
        for a in &attachments {
            profile
                .positions
                .push(profile.positions[a.support] + a.normal(&profile.positions) * thickness);
            profile.inverse_mass.push(4.0);
        }
        let with_length = |ids: [usize; 2]| {
            (
                ids,
                profile.positions[ids[0]].distance(profile.positions[ids[1]]),
            )
        };
        let membrane = hinges.keys().copied().map(with_length).collect();
        let bending = hinges
            .values()
            .filter_map(|v| {
                if let &[a, b] = v.as_slice() {
                    Some(with_length([a, b]))
                } else {
                    None
                }
            })
            .collect();
        let patch = ShellPatch::new(faces.iter().map(|face| face.map(|i| i + first)).collect());
        Ok(Self {
            patches: vec![patch],
            attachments,
            membrane,
            bending,
        })
    }
}

impl SkinAttachment {
    fn normal(&self, positions: &[Vec3]) -> Vec3 {
        let [a, b, c] = self.frame.map(|i| positions[i]);
        (b - a).cross(c - a).normalize_or_zero()
    }
}
fn volume([a, b, c, d]: [Vec3; 4]) -> (f32, [Vec3; 4]) {
    let ab = b - a;
    let ac = c - a;
    let ad = d - a;
    let gb = ac.cross(ad) / 6.0;
    let gc = ad.cross(ab) / 6.0;
    let gd = ab.cross(ac) / 6.0;
    (ab.dot(gb), [-gb - gc - gd, gb, gc, gd])
}

#[derive(Clone, Copy)]
struct Plane {
    unit_normal: Vec3,
    offset: f32,
}

#[derive(Clone, Copy)]
struct Capsule {
    a: Vec3,
    b: Vec3,
    radius: f32,
}

impl Capsule {
    fn gap(self, point: Vec3) -> (f32, Vec3) {
        let axis = self.b - self.a;
        let t = ((point - self.a).dot(axis) / axis.length_squared().max(1e-12)).clamp(0.0, 1.0);
        let radial = point - (self.a + axis * t);
        let fallback = axis
            .try_normalize()
            .map_or(Vec3::X, |direction| direction.any_orthonormal_vector());
        (radial.length() - self.radius, radial.normalize_or(fallback))
    }
}
struct ShellPatch {
    vertices: Vec<usize>,
    faces: Vec<[usize; 3]>,
    edges: BTreeSet<[usize; 2]>,
}

impl ShellPatch {
    fn new(faces: Vec<[usize; 3]>) -> Self {
        let vertices: BTreeSet<_> = faces.iter().flatten().copied().collect();
        let mut edges = BTreeSet::new();
        for &[a, b, c] in &faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                edges.insert([u.min(v), u.max(v)]);
            }
        }
        Self {
            vertices: vertices.into_iter().collect(),
            faces,
            edges,
        }
    }

    fn is_adjacent(&self, vertex: usize, face: [usize; 3]) -> bool {
        face.into_iter()
            .any(|i| i == vertex || self.edges.contains(&[i.min(vertex), i.max(vertex)]))
    }
}

struct SoftContact {
    nodes: [usize; 4],
    weights: [f32; 4],
    normal: Vec3,
}

impl SoftContact {
    const CLEARANCE: f32 = 0.002;

    fn gap(&self, x: &[Vec3]) -> f32 {
        self.nodes
            .iter()
            .zip(self.weights)
            .map(|(&i, w)| x[i] * w)
            .sum::<Vec3>()
            .dot(self.normal)
            - Self::CLEARANCE
    }
}

fn detect_shell_contacts(skin: &SkinShell, points: &[Vec3]) -> Vec<SoftContact> {
    const SEARCH: f32 = 0.06;
    let mut contacts = Vec::new();
    for (id, patch) in skin.patches.iter().enumerate() {
        let mut normals = vec![Vec3::ZERO; points.len()];
        for &face in &patch.faces {
            let [a, b, c] = face.map(|i| points[i]);
            let normal = (b - a).cross(c - a);
            for i in face {
                normals[i] += normal;
            }
        }
        for (other_id, other) in skin.patches.iter().enumerate() {
            for &vertex in &patch.vertices {
                let point = points[vertex];
                let source_normal = normals[vertex].normalize_or_zero();
                for &face in &other.faces {
                    let same_shell = id == other_id;
                    if same_shell && patch.is_adjacent(vertex, face) {
                        continue;
                    }
                    let [a, b, c] = face.map(|i| points[i]);
                    let radius = Vec3::splat(SEARCH);
                    if point.cmplt(a.min(b).min(c) - radius).any()
                        || point.cmpgt(a.max(b).max(c) + radius).any()
                    {
                        continue;
                    }
                    let Some((normal, bary, gap)) = face_projection(point, [a, b, c]) else {
                        continue;
                    };
                    if !(-SEARCH..=SEARCH).contains(&gap) {
                        continue;
                    }
                    if same_shell && normal.dot(source_normal) > -0.15 {
                        continue;
                    }
                    contacts.push(SoftContact {
                        nodes: [vertex, face[0], face[1], face[2]],
                        weights: [1.0, -bary.x, -bary.y, -bary.z],
                        normal,
                    });
                }
            }
        }
    }
    contacts
}

/// Finds the first inward passage through the moving triangle plane.
fn swept_vertex_face(
    vertex: usize,
    face: [usize; 3],
    start: &[Vec3],
    end: &[Vec3],
) -> Option<(f32, SoftContact)> {
    let [a, b, c] = face.map(|i| start[i]);
    let [a1, b1, c1] = face.map(|i| end[i]);
    let (p, p1) = (start[vertex], end[vertex]);
    let old = [a, b, c];
    let new = [a1, b1, c1];
    let lo = a.min(b).min(c).min(a1).min(b1).min(c1);
    let hi = a.max(b).max(c).max(a1).max(b1).max(c1);
    if p.min(p1).cmpgt(hi).any() || p.max(p1).cmplt(lo).any() {
        return None;
    }

    let r = p - a;
    let u = b - a;
    let v = c - a;
    let dr = (p1 - a1) - r;
    let du = (b1 - a1) - u;
    let dv = (c1 - a1) - v;
    let n0 = u.cross(v);
    let n1 = du.cross(v) + u.cross(dv);
    let n2 = du.cross(dv);
    // Coplanarity is cubic because all four vertices move linearly.
    let [d, c, b, a] = [
        r.dot(n0),
        dr.dot(n0) + r.dot(n1),
        dr.dot(n1) + r.dot(n2),
        dr.dot(n2),
    ];
    let value = |t: f32| ((a * t + b) * t + c) * t + d;
    let mut cuts = vec![0.0, 1.0];
    if a.abs() > 1e-10 {
        let discriminant = b * b - 3.0 * a * c;
        if discriminant >= 0.0 {
            let root = discriminant.sqrt();
            cuts.extend(
                [(-b - root) / (3.0 * a), (-b + root) / (3.0 * a)]
                    .into_iter()
                    .filter(|t| *t > 0.0 && *t < 1.0),
            );
        }
    } else if b.abs() > 1e-10 {
        let t = -c / (2.0 * b);
        if t > 0.0 && t < 1.0 {
            cuts.push(t);
        }
    }
    cuts.sort_unstable_by(f32::total_cmp);
    for pair in cuts.windows(2) {
        let (mut lower, mut upper) = (pair[0], pair[1]);
        if value(lower) < 0.0 || value(upper) >= 0.0 {
            continue;
        }
        for _ in 0..22 {
            let mid = (lower + upper) * 0.5;
            if value(mid) > 0.0 {
                lower = mid;
            } else {
                upper = mid;
            }
        }
        let time = (lower + upper) * 0.5;
        let triangle = std::array::from_fn(|i| old[i].lerp(new[i], time));
        let Some((normal, bary, _)) = face_projection(p.lerp(p1, time), triangle) else {
            continue;
        };
        return Some((
            time,
            SoftContact {
                nodes: [vertex, face[0], face[1], face[2]],
                weights: [1.0, -bary.x, -bary.y, -bary.z],
                normal,
            },
        ));
    }
    None
}

fn detect_swept_contacts(
    skin: &SkinShell,
    start: &[Vec3],
    end: &[Vec3],
    discrete: &[SoftContact],
) -> Vec<SoftContact> {
    let existing: BTreeSet<_> = discrete.iter().map(|contact| contact.nodes).collect();
    let mut contacts = Vec::new();
    for (id, patch) in skin.patches.iter().enumerate() {
        for &vertex in &patch.vertices {
            let mut earliest: Option<(f32, SoftContact)> = None;
            for (other_id, other) in skin.patches.iter().enumerate() {
                for &face in &other.faces {
                    if (id == other_id && patch.is_adjacent(vertex, face))
                        || existing.contains(&[vertex, face[0], face[1], face[2]])
                    {
                        continue;
                    }
                    if let Some(hit) = swept_vertex_face(vertex, face, start, end) {
                        if earliest.as_ref().is_none_or(|(time, _)| hit.0 < *time) {
                            earliest = Some(hit);
                        }
                    }
                }
            }
            if let Some((_, contact)) = earliest {
                contacts.push(contact);
            }
        }
    }
    contacts
}
fn edge_contact(a: [usize; 2], b: [usize; 2], start: &[Vec3], end: &[Vec3]) -> Option<SoftContact> {
    let [p, q] = a.map(|i| end[i]);
    let [r, s] = b.map(|i| end[i]);
    let u = q - p;
    let v = s - r;
    let cross = u.cross(v);
    let area = cross.length_squared();
    if area <= 1e-12 || area < 1e-5 * u.length_squared() * v.length_squared() {
        return None;
    }
    let between = r - p;
    let t = between.cross(v).dot(cross) / area;
    let w = between.cross(u).dot(cross) / area;
    if !(0.01..=0.99).contains(&t) || !(0.01..=0.99).contains(&w) {
        return None;
    }
    let mut normal = cross / area.sqrt();
    let old = start[a[0]].lerp(start[a[1]], t) - start[b[0]].lerp(start[b[1]], w);
    if old.dot(normal) < 0.0 {
        normal = -normal;
    }
    let gap = (p.lerp(q, t) - r.lerp(s, w)).dot(normal);
    if gap.abs() > 0.06 || gap > SoftContact::CLEARANCE {
        return None;
    }
    Some(SoftContact {
        nodes: [a[0], a[1], b[0], b[1]],
        weights: [1.0 - t, t, w - 1.0, -w],
        normal,
    })
}

fn detect_edge_contacts(skin: &SkinShell, start: &[Vec3], end: &[Vec3]) -> Vec<SoftContact> {
    let mut contacts = Vec::new();
    for (id, patch) in skin.patches.iter().enumerate() {
        for (other_id, other) in skin.patches.iter().enumerate().skip(id) {
            for &a in &patch.edges {
                let [p, q] = a.map(|i| end[i]);
                let pad = Vec3::splat(0.06);
                let lo = p.min(q) - pad;
                let hi = p.max(q) + pad;
                for &b in &other.edges {
                    if id == other_id
                        && (a >= b
                            || a.into_iter().any(|i| {
                                b.into_iter()
                                    .any(|j| i == j || patch.edges.contains(&[i.min(j), i.max(j)]))
                            }))
                    {
                        continue;
                    }
                    let [r, s] = b.map(|i| end[i]);
                    if r.min(s).cmpgt(hi).any() || r.max(s).cmplt(lo).any() {
                        continue;
                    }
                    contacts.extend(edge_contact(a, b, start, end));
                }
            }
        }
    }
    contacts
}
/// KTF-DESIGN KTF-024: CCD on the same contact patches as the imported solver.
/// A swept grid only visits faces whose motion can overlap each vertex trajectory.
pub(crate) fn solve_imported_sweep(
    start: &[Vec3],
    end: &mut [Vec3],
    chest: &[[usize; 3]],
    limb: &[[usize; 3]],
    edges: &[[usize; 2]],
    mobility: &[f32],
) -> usize {
    if start.len() != end.len() || start == end || chest.is_empty() || limb.is_empty() {
        return 0;
    }
    #[cfg(test)]
    let pairs = crate::contact_profile::stage("ccd_pairs");
    #[cfg(feature = "anatomy-trace")]
    let mut observer = crate::model_view::anatomy_trace::SweepObserver::begin(start, end);
    let cell = |p: Vec3| (p / 0.20).floor().as_ivec3();
    let mut contacts = Vec::new();
    for (source, target) in [(chest, limb), (limb, chest)] {
        let mut grid = std::collections::HashMap::<_, Vec<usize>>::new();
        for (index, face) in target.iter().enumerate() {
            let [lo, hi] = face.iter().fold(
                [Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)],
                |[lo, hi], &i| [lo.min(start[i]).min(end[i]), hi.max(start[i]).max(end[i])],
            );
            let (lo, hi) = (cell(lo), cell(hi));
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        grid.entry((x, y, z)).or_default().push(index);
                    }
                }
            }
        }
        let vertices: BTreeSet<_> = source.iter().flatten().copied().collect();
        let mut visited = vec![usize::MAX; target.len()];
        for vertex in vertices {
            let lo = cell(start[vertex].min(end[vertex]));
            let hi = cell(start[vertex].max(end[vertex]));
            let mut earliest: Option<(f32, SoftContact)> = None;
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let Some(indices) = grid.get(&(x, y, z)) else {
                            continue;
                        };
                        for &index in indices {
                            if visited[index] == vertex {
                                continue;
                            }
                            visited[index] = vertex;
                            let face = target[index];
                            if face.into_iter().any(|i| {
                                i == vertex
                                    || edges.binary_search(&[i.min(vertex), i.max(vertex)]).is_ok()
                            }) {
                                continue;
                            }
                            if let Some((time, pair)) = swept_vertex_face(vertex, face, start, end)
                            {
                                if pair.gap(end) + SoftContact::CLEARANCE < 0.0
                                    && earliest.as_ref().is_none_or(|(first, _)| time < *first)
                                {
                                    earliest = Some((time, pair));
                                }
                            }
                        }
                    }
                }
            }
            if let Some((_time, pair)) = earliest {
                #[cfg(feature = "anatomy-trace")]
                if let Some(trace) = &mut observer {
                    trace.selected(_time, pair.nodes, pair.weights, pair.normal);
                }
                contacts.push(pair);
            }
        }
    }
    #[cfg(test)]
    drop(pairs);
    if contacts.is_empty() {
        #[cfg(feature = "anatomy-trace")]
        if let Some(trace) = observer { trace.finish(); }
        return 0;
    }
    #[cfg(test)]
    let _deformation = crate::contact_profile::stage("ccd_deform");
    let lengths: Vec<_> = edges
        .iter()
        .map(|&edge| (edge, end[edge[0]].distance(end[edge[1]])))
        .collect();
    let mut edge_lambda = vec![0.0; lengths.len()];
    let mut contact_lambda = vec![0.0; contacts.len()];
    for _iteration in 0..6 {
        solve_lengths(end, mobility, &lengths, &mut edge_lambda, 0.65);
        #[cfg(feature = "anatomy-trace")]
        if let Some(trace) = &mut observer { trace.after_lengths(_iteration + 1, end); }
        for (_order, (pair, lambda)) in contacts.iter().zip(&mut contact_lambda).enumerate() {
            #[cfg(feature = "anatomy-trace")]
            let before = observer.as_ref().and_then(|trace| trace.before_pair(_order, end));
            // Geometric contact has zero clearance. Only the normal is projected.
            project_soft_contact(end, mobility, pair, lambda, 0.0);
            #[cfg(feature = "anatomy-trace")]
            if let (Some(trace), Some(before)) = (&mut observer, before) {
                trace.after_pair(_order, before, end, *lambda);
            }
        }
        #[cfg(feature = "anatomy-trace")]
        if let Some(trace) = &mut observer { trace.after_iteration(end); }
    }
    #[cfg(feature = "anatomy-trace")]
    if let Some(trace) = observer { trace.finish(); }
    contact_lambda.iter().filter(|&&value| value > 0.0).count()
}

/// Local surface-only solve for imported assets. Distances use normalized KTF units.
pub fn solve_imported_contact(
    rest: &[Vec3],
    points: &mut [Vec3],
    chest_faces: &[[usize; 3]],
    limb_faces: &[[usize; 3]],
    strength: f32,
) -> usize {
    if strength <= 0.0 || chest_faces.is_empty() || limb_faces.is_empty() {
        return 0;
    }
    #[cfg(test)]
    let setup = crate::contact_profile::stage("discrete_setup");
    let mut mass = vec![0.0; points.len()];
    let mut edges = BTreeSet::new();
    for (faces, mobility) in [(chest_faces, 1.0), (limb_faces, 1.0 / 3.0)] {
        for &[a, b, c] in faces {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                mass[u] = mobility;
                edges.insert([u.min(v), u.max(v)]);
            }
        }
    }
    let reference = points.to_vec();
    let lengths: Vec<_> = edges
        .into_iter()
        .map(|e| (e, reference[e[0]].distance(reference[e[1]])))
        .collect();
    let chest_patch = ShellPatch::new(chest_faces.to_vec());
    let limb_patch = ShellPatch::new(limb_faces.to_vec());
    #[cfg(test)]
    drop(setup);
    let mut reactions = 0;
    for _ in 0..3 {
        let mut contacts = imported_pairs(rest, points, chest_faces, limb_faces);
        contacts.extend(imported_edge_pairs(
            rest,
            &reference,
            points,
            &chest_patch,
            &limb_patch,
        ));
        if contacts.is_empty() {
            break;
        }
        #[cfg(test)]
        let _deformation = crate::contact_profile::stage("discrete_deform");
        let mut edge_lambda = vec![0.0; lengths.len()];
        let mut contact_lambda = vec![0.0; contacts.len()];
        for _ in 0..10 {
            solve_lengths(points, &mass, &lengths, &mut edge_lambda, 0.65);
            for (contact, lambda) in contacts.iter().zip(&mut contact_lambda) {
                project_soft_contact(points, &mass, contact, lambda, 0.002 * strength);
            }
        }
        reactions += contact_lambda.iter().filter(|&&x| x > 0.0).count();
    }
    if points.iter().any(|p| !p.is_finite()) {
        points.copy_from_slice(&reference);
        return 0;
    }
    reactions
}

fn imported_edge_pairs(
    rest: &[Vec3],
    reference: &[Vec3],
    points: &[Vec3],
    chest: &ShellPatch,
    limb: &ShellPatch,
) -> Vec<SoftContact> {
    #[cfg(test)]
    let _pairs = crate::contact_profile::stage("discrete_edge_pairs");
    use std::collections::HashMap;
    const CLEARANCE: f32 = SoftContact::CLEARANCE;
    let key = |p: Vec3| (p / 0.04).floor().as_ivec3();
    let mut cells = HashMap::<_, Vec<[usize; 2]>>::new();
    let pad = Vec3::splat(CLEARANCE);
    for &edge in &limb.edges {
        let [a, b] = edge.map(|i| points[i]);
        let lo = key(a.min(b) - pad);
        let hi = key(a.max(b) + pad);
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    cells.entry((x, y, z)).or_default().push(edge);
                }
            }
        }
    }
    let mut contacts = Vec::new();
    for &edge in &chest.edges {
        let [a, b] = edge.map(|i| points[i]);
        let lo = key(a.min(b));
        let hi = key(a.max(b));
        let mut best = None;
        let mut smallest = 0.0;
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    let Some(candidates) = cells.get(&(x, y, z)) else {
                        continue;
                    };
                    for &other in candidates {
                        let Some(pair) = edge_contact(edge, other, reference, points) else {
                            continue;
                        };
                        let [a, b, c, d] = pair.nodes.map(|i| rest[i]);
                        let [wa, wb, wc, wd] = pair.weights;
                        if (a * wa + b * wb + c * wc + d * wd).length_squared() < 0.08_f32.powi(2) {
                            continue;
                        }
                        let gap = pair.gap(points);
                        if gap < smallest && gap >= -0.008 {
                            smallest = gap;
                            best = Some(pair);
                        }
                    }
                }
            }
        }
        contacts.extend(best);
    }
    contacts
}
fn imported_pairs(
    rest: &[Vec3],
    points: &[Vec3],
    chest: &[[usize; 3]],
    limb: &[[usize; 3]],
) -> Vec<SoftContact> {
    #[cfg(test)]
    let _pairs = crate::contact_profile::stage("discrete_face_pairs");
    use std::collections::HashMap;
    const SEARCH: f32 = 0.045;
    let key = |p: Vec3| (p / 0.10).floor().as_ivec3();
    let mut result = Vec::new();
    for (source, target) in [(chest, limb), (limb, chest)] {
        let mut cells = HashMap::<_, Vec<[usize; 3]>>::new();
        for &face in target {
            let [a, b, c] = face.map(|i| points[i]);
            let pad = Vec3::splat(SEARCH);
            let lo = key(a.min(b).min(c) - pad);
            let hi = key(a.max(b).max(c) + pad);
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        cells.entry((x, y, z)).or_default().push(face);
                    }
                }
            }
        }
        let mut source_normals = vec![Vec3::ZERO; points.len()];
        let mut vertices = BTreeSet::new();
        for &face in source {
            let [a, b, c] = face.map(|i| points[i]);
            let normal = (b - a).cross(c - a);
            for i in face {
                source_normals[i] += normal;
                vertices.insert(i);
            }
        }
        for vertex in vertices {
            let point = points[vertex];
            let cell = key(point);
            let Some(faces) = cells.get(&(cell.x, cell.y, cell.z)) else {
                continue;
            };
            let mut best = None;
            let mut closest = SEARCH;
            for &face in faces {
                let Some((normal, bary, gap)) = face_projection(point, face.map(|i| points[i]))
                else {
                    continue;
                };
                if gap.abs() >= closest
                    || gap > 0.004
                    || normal.dot(source_normals[vertex].normalize_or_zero()) > -0.15
                {
                    continue;
                }
                let [a, b, c] = face.map(|i| rest[i]);
                if rest[vertex].distance(a * bary.x + b * bary.y + c * bary.z) < 0.08 {
                    continue;
                }
                closest = gap.abs();
                best = Some(SoftContact {
                    nodes: [vertex, face[0], face[1], face[2]],
                    weights: [1.0, -bary.x, -bary.y, -bary.z],
                    normal,
                });
            }
            result.extend(best);
        }
    }
    result
}

/// Shortest sampled vertex-to-face distance in the imported contact search band.
/// Return None when there is no admissible sample in the band.
pub(crate) fn imported_contact_gap(
    rest: &[Vec3],
    points: &[Vec3],
    chest: &[[usize; 3]],
    limb: &[[usize; 3]],
) -> Option<f32> {
    imported_pairs(rest, points, chest, limb)
        .iter()
        .map(|pair| (pair.gap(points) + SoftContact::CLEARANCE).abs())
        .min_by(f32::total_cmp)
}

fn face_projection(point: Vec3, [a, b, c]: [Vec3; 3]) -> Option<(Vec3, Vec3, f32)> {
    let ab = b - a;
    let ac = c - a;
    let cross = ab.cross(ac);
    let area = cross.length_squared();
    if !area.is_finite() || area <= 1e-12 {
        return None;
    }
    let d = point - a;
    let v = d.cross(ac).dot(cross) / area;
    let w = ab.cross(d).dot(cross) / area;
    let bary = Vec3::new(1.0 - v - w, v, w);
    if !bary.is_finite() || bary.min_element() < -1e-5 {
        return None;
    }
    let bary = bary.max(Vec3::ZERO);
    let normal = cross / area.sqrt();
    Some((normal, bary / bary.element_sum(), d.dot(normal)))
}

fn project_soft_contact(
    x: &mut [Vec3],
    mass: &[f32],
    pair: &SoftContact,
    lambda: &mut f32,
    clearance: f32,
) {
    let gap = pair.gap(x) + SoftContact::CLEARANCE - clearance;
    let effective_mass: f32 = pair
        .nodes
        .iter()
        .zip(pair.weights)
        .map(|(&i, w)| mass[i] * w * w)
        .sum();
    if effective_mass <= 1e-12 {
        return;
    }
    let next = (*lambda - gap / effective_mass).max(0.0);
    let shift = pair.normal * (next - *lambda);
    for (&i, w) in pair.nodes.iter().zip(pair.weights) {
        x[i] += shift * (mass[i] * w);
    }
    *lambda = next;
}
struct Step {
    dt: f32,
    iterations: usize,
    volume_compliance: f32,
    edge_compliance: f32,
    gravity: Vec3,
    friction: f32,
}

fn project<const N: usize>(
    x: &mut [Vec3],
    mass: &[f32],
    ids: [usize; N],
    gradients: [Vec3; N],
    error: f32,
    alpha: f32,
    lambda: &mut f32,
) {
    let sum: f32 = ids
        .into_iter()
        .zip(gradients)
        .map(|(i, g)| mass[i] * g.length_squared())
        .sum();
    let den = sum + alpha;
    if den <= 1e-12 {
        return;
    }
    let delta = (-error - alpha * *lambda) / den;
    *lambda += delta;
    for (i, g) in ids.into_iter().zip(gradients) {
        x[i] += g * (mass[i] * delta);
    }
}

fn apply_contact_friction(
    velocities: &mut [Vec3],
    inverse_mass: &[f32],
    contacts: &[SoftContact],
    normal_lambdas: &[f32],
    dt: f32,
    coefficient: f32,
) -> f32 {
    if coefficient == 0.0 {
        return 0.0;
    }
    let mut dissipated = 0.0;
    for (contact, &lambda) in contacts.iter().zip(normal_lambdas) {
        if lambda <= 0.0 {
            continue;
        }
        let relative: Vec3 = contact
            .nodes
            .iter()
            .zip(contact.weights)
            .map(|(&i, w)| velocities[i] * w)
            .sum();
        let tangent = relative - contact.normal * relative.dot(contact.normal);
        let effective_mass: f32 = contact
            .nodes
            .iter()
            .zip(contact.weights)
            .map(|(&i, w)| inverse_mass[i] * w * w)
            .sum();
        if effective_mass <= 1e-12 {
            continue;
        }
        // A velocity impulse stops sliding only up to the Coulomb bound.
        let impulse = (-tangent / effective_mass).clamp_length_max(coefficient * lambda / dt);
        dissipated +=
            (-impulse.dot(tangent) - 0.5 * effective_mass * impulse.length_squared()).max(0.0);
        for (&i, w) in contact.nodes.iter().zip(contact.weights) {
            velocities[i] += impulse * (inverse_mass[i] * w);
        }
    }
    dissipated
}

fn solve_lengths(
    points: &mut [Vec3],
    mass: &[f32],
    edges: &[([usize; 2], f32)],
    multipliers: &mut [f32],
    alpha: f32,
) {
    for (&(nodes, rest), lambda) in edges.iter().zip(multipliers) {
        let edge = points[nodes[1]] - points[nodes[0]];
        let length = edge.length();
        let axis = edge.normalize_or_zero();
        project(
            points,
            mass,
            nodes,
            [-axis, axis],
            length - rest,
            alpha,
            lambda,
        );
    }
}
// SI units. Constraint multipliers are kept across iterations of the fixed step.
fn step(
    profile: &RestProfile,
    state: &mut PhysicsState,
    planes: &[Plane],
    capsules: &[Capsule],

    cfg: &Step,
) -> Result<f32, &'static str> {
    let dt2 = cfg.dt * cfg.dt;
    let mut x = state.positions.clone();
    for ((p, v), &w) in x
        .iter_mut()
        .zip(&state.velocities)
        .zip(&profile.inverse_mass)
    {
        if w > 0.0 {
            *p += *v * cfg.dt + cfg.gravity * dt2;
        }
    }
    let mut volume_lambda = vec![0.0; profile.tetrahedra.len()];
    let mut edge_lambda = vec![0.0; profile.edges.len()];
    let mut soft_contacts = profile.skin.as_ref().map_or_else(Vec::new, |skin| {
        let mut contacts = detect_shell_contacts(skin, &x);
        contacts.extend(detect_swept_contacts(skin, &state.positions, &x, &contacts));
        contacts.extend(detect_edge_contacts(skin, &state.positions, &x));
        contacts
    });
    let mut soft_lambda = vec![0.0_f32; soft_contacts.len()];
    let mut skin_lambda = profile.skin.as_ref().map(|skin| {
        (
            vec![[0.0; 3]; skin.attachments.len()],
            vec![0.0; skin.membrane.len()],
            vec![0.0; skin.bending.len()],
        )
    });
    let predicted = profile.skin.as_ref().map(|_| x.clone());
    for iteration in 0..cfg.iterations {
        for (tet, lambda) in profile.tetrahedra.iter().zip(&mut volume_lambda) {
            let (v, g) = volume(tet.nodes.map(|i| x[i]));
            project(
                &mut x,
                &profile.inverse_mass,
                tet.nodes,
                g.map(|d| d / tet.rest_volume),
                v / tet.rest_volume - 1.0,
                cfg.volume_compliance / dt2,
                lambda,
            );
        }
        solve_lengths(
            &mut x,
            &profile.inverse_mass,
            &profile.edges,
            &mut edge_lambda,
            cfg.edge_compliance / dt2,
        );
        if let Some((skin, (anchors, membrane, bending))) =
            profile.skin.as_ref().zip(skin_lambda.as_mut())
        {
            solve_lengths(
                &mut x,
                &profile.inverse_mass,
                &skin.membrane,
                membrane,
                0.001 / dt2,
            );
            // Opposite-vertex distance is a first approximation to shell bending.
            solve_lengths(
                &mut x,
                &profile.inverse_mass,
                &skin.bending,
                bending,
                0.012 / dt2,
            );
            for (attachment, lambda) in skin.attachments.iter().zip(anchors) {
                let normal = attachment.normal(&x);
                if normal == Vec3::ZERO {
                    continue;
                }
                let u = normal.any_orthonormal_vector();
                let v = normal.cross(u);
                let ids = [attachment.support, attachment.skin];
                for ((axis, alpha), multiplier) in [(normal, 1e-8), (u, 0.008), (v, 0.008)]
                    .into_iter()
                    .zip(lambda)
                {
                    let offset = x[ids[1]] - x[ids[0]] - normal * attachment.thickness;
                    project(
                        &mut x,
                        &profile.inverse_mass,
                        ids,
                        [-axis, axis],
                        offset.dot(axis),
                        alpha / dt2,
                        multiplier,
                    );
                }
            }
        }
        // KTF-DESIGN KTF-009: one bounded refresh catches contacts created by
        // volume or membrane projection. Keep existing swept contacts and their multipliers.
        if iteration == cfg.iterations / 2 {
            if let Some((skin, predicted)) = profile.skin.as_ref().zip(predicted.as_ref()) {
                if x.iter()
                    .zip(predicted)
                    .any(|(a, b)| a.distance_squared(*b) > SoftContact::CLEARANCE.powi(2))
                {
                    let mut known: BTreeSet<_> =
                        soft_contacts.iter().map(|pair| pair.nodes).collect();
                    let swept = detect_swept_contacts(skin, predicted, &x, &soft_contacts);
                    for pair in swept
                        .into_iter()
                        .chain(detect_shell_contacts(skin, &x))
                        .chain(detect_edge_contacts(skin, predicted, &x))
                    {
                        if known.insert(pair.nodes) {
                            soft_contacts.push(pair);
                            soft_lambda.push(0.0);
                        }
                    }
                }
            }
        }
        for (pair, lambda) in soft_contacts.iter().zip(&mut soft_lambda) {
            project_soft_contact(
                &mut x,
                &profile.inverse_mass,
                pair,
                lambda,
                SoftContact::CLEARANCE,
            );
        }
        for (p, &w) in x.iter_mut().zip(&profile.inverse_mass) {
            if w == 0.0 {
                continue;
            }
            for capsule in capsules {
                let (gap, normal) = capsule.gap(*p);
                *p -= normal * gap.min(0.0);
            }
            for plane in planes {
                let gap = p.dot(plane.unit_normal) - plane.offset;
                *p -= plane.unit_normal * gap.min(0.0);
            }
        }
    }
    if x.iter().any(|p| !p.is_finite())
        || profile
            .tetrahedra
            .iter()
            .any(|tet| volume(tet.nodes.map(|i| x[i])).0 <= 0.0)
    {
        return Err("Step produced invalid or inverted nodes");
    }
    for ((v, &new), &old) in state.velocities.iter_mut().zip(&x).zip(&state.positions) {
        *v = (new - old) * (0.90 / cfg.dt);
    }
    let dissipation = apply_contact_friction(
        &mut state.velocities,
        &profile.inverse_mass,
        &soft_contacts,
        &soft_lambda,
        cfg.dt,
        cfg.friction,
    );
    state.positions = x;
    Ok(dissipation)
}

fn block() -> RestProfile {
    let positions = (0..8)
        .map(|i| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32))
        .collect();
    RestProfile::new(
        positions,
        &[
            [0, 1, 3, 7],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
            [0, 4, 5, 7],
            [0, 5, 1, 7],
        ],
        vec![1.0; 8],
    )
    .unwrap()
}

pub fn press_probe() -> Result<(f32, f32, f32), &'static str> {
    let profile = block();
    let mut state = profile.initial_state();
    let cfg = Step {
        dt: 1.0 / 120.0,
        iterations: 24,
        volume_compliance: 1e-8,
        edge_compliance: 0.012,
        gravity: Vec3::ZERO,
        friction: 0.0,
    };
    let mut planes = [
        Plane {
            unit_normal: Vec3::Y,
            offset: 0.0,
        },
        Plane {
            unit_normal: -Vec3::Y,
            offset: -1.0,
        },
    ];
    for i in 0..120 {
        planes[1].offset = -1.0 + 0.2 * (i as f32 / 59.0).min(1.0);
        step(&profile, &mut state, &planes, &[], &cfg)?;
    }
    let points = state.output().positions;
    let error = profile
        .tetrahedra
        .iter()
        .map(|tet| (volume(tet.nodes.map(|i| points[i])).0 / tet.rest_volume - 1.0).abs())
        .fold(0.0, f32::max);
    let penetration = points
        .iter()
        .flat_map(|p| {
            planes
                .iter()
                .map(move |plane| (plane.offset - p.dot(plane.unit_normal)).max(0.0))
        })
        .fold(0.0, f32::max);
    let extent = |axis: usize| {
        points
            .iter()
            .map(|p| p[axis])
            .fold(f32::NEG_INFINITY, f32::max)
            - points.iter().map(|p| p[axis]).fold(f32::INFINITY, f32::min)
    };
    Ok((error, penetration, 0.5 * (extent(0) + extent(2)) - 1.0))
}

pub fn rigid_core_probe() -> Result<(f32, f32), &'static str> {
    let profile = block();
    let mut state = profile.initial_state();
    let capsule = Capsule {
        a: Vec3::new(-0.08, 0.0, 0.0),
        b: Vec3::new(-0.08, 1.0, 0.0),
        radius: 0.16,
    };
    let cfg = Step {
        dt: 1.0 / 120.0,
        iterations: 24,
        volume_compliance: 1e-8,
        edge_compliance: 0.012,
        gravity: Vec3::ZERO,
        friction: 0.0,
    };
    for _ in 0..120 {
        step(&profile, &mut state, &[], &[capsule], &cfg)?;
    }
    let points = state.output().positions;
    let penetration = points
        .iter()
        .map(|&p| (-capsule.gap(p).0).max(0.0))
        .fold(0.0, f32::max);
    let error = profile
        .tetrahedra
        .iter()
        .map(|tet| (volume(tet.nodes.map(|i| points[i])).0 / tet.rest_volume - 1.0).abs())
        .fold(0.0, f32::max);
    Ok((error, penetration))
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShellMetrics {
    pub volume_error: f32,
    pub node_penetration_m: f32,
    pub attachment_error_m: f32,
    pub shell_travel_m: f32,
}

pub fn shell_probe() -> Result<ShellMetrics, &'static str> {
    let mut profile = block();
    profile.skin = Some(SkinShell::new(
        &mut profile,
        &[2, 3, 7, 6],
        &[[0, 2, 1], [0, 3, 2]],
        0.025,
    )?);
    let mut state = profile.initial_state();
    let cfg = Step {
        dt: 1.0 / 120.0,
        iterations: 36,
        volume_compliance: 1e-7,
        edge_compliance: 0.006,
        gravity: Vec3::ZERO,
        friction: 0.0,
    };
    let floor = Plane {
        unit_normal: Vec3::Y,
        offset: 0.0,
    };
    let mut metrics = ShellMetrics {
        volume_error: 0.0,
        node_penetration_m: 0.0,
        attachment_error_m: 0.0,
        shell_travel_m: 0.0,
    };
    let shell = profile.skin.as_ref().unwrap();
    for frame in 0..150 {
        let amount = (frame as f32 / 74.0).min(1.0);
        let ceiling = Plane {
            unit_normal: -Vec3::Y,
            offset: -(1.025 - 0.17 * amount),
        };
        let bone = Capsule {
            a: Vec3::new(-0.23 + 0.15 * amount, 0.0, 0.0),
            b: Vec3::new(-0.23 + 0.15 * amount, 0.7, 0.0),
            radius: 0.16,
        };
        step(&profile, &mut state, &[floor, ceiling], &[bone], &cfg)?;
        let points = state.output().positions;
        for p in points {
            metrics.node_penetration_m = metrics
                .node_penetration_m
                .max(-bone.gap(*p).0)
                .max(-p.y)
                .max(p.y + ceiling.offset);
        }
        for tet in &profile.tetrahedra {
            let ratio = volume(tet.nodes.map(|i| points[i])).0 / tet.rest_volume;
            metrics.volume_error = metrics.volume_error.max((ratio - 1.0).abs());
        }
        for a in &shell.attachments {
            let gap = (points[a.skin] - points[a.support]).dot(a.normal(points));
            metrics.attachment_error_m = metrics.attachment_error_m.max((gap - a.thickness).abs());
            metrics.shell_travel_m = metrics
                .shell_travel_m
                .max(points[a.skin].distance(profile.positions[a.skin]));
        }
    }
    Ok(metrics)
}
pub fn soft_contact_probe() -> Result<(f32, f32, f32), &'static str> {
    let (volume, gap, travel, _, _) = run_soft_contact(0.0, false)?;
    Ok((volume, gap, travel))
}

pub fn friction_probe() -> Result<(f32, f32, f32, f32, f32), &'static str> {
    let (_, _, _, free, free_energy) = run_soft_contact(0.0, true)?;
    let (volume, gap, _, friction, energy) = run_soft_contact(0.5, true)?;
    debug_assert_eq!(free_energy, 0.0);
    Ok((free, friction, volume, gap, energy))
}

fn run_soft_contact(friction: f32, slide: bool) -> Result<(f32, f32, f32, f32, f32), &'static str> {
    let first = block();
    let mut positions = first.positions.clone();
    positions.extend(
        first
            .positions
            .iter()
            .map(|&p| p + Vec3::new(0.21, 1.06, 0.13)),
    );
    let mut elements: Vec<_> = first.tetrahedra.iter().map(|t| t.nodes).collect();
    elements.extend(first.tetrahedra.iter().map(|t| t.nodes.map(|i| i + 8)));
    let mut profile = RestProfile::new(positions, &elements, vec![1.0; 16])?;
    let mut skin = SkinShell::new(&mut profile, &[2, 3, 7, 6], &[[0, 2, 1], [0, 3, 2]], 0.025)?;
    let second = SkinShell::new(
        &mut profile,
        &[8, 9, 13, 12],
        &[[0, 1, 2], [0, 2, 3]],
        0.025,
    )?;
    skin.patches.extend(second.patches);
    skin.attachments.extend(second.attachments);
    skin.membrane.extend(second.membrane);
    skin.bending.extend(second.bending);
    profile.skin = Some(skin);
    let mut state = profile.initial_state();
    let cfg = Step {
        dt: 1.0 / 120.0,
        iterations: 48,
        volume_compliance: 1e-7,
        edge_compliance: 0.006,
        gravity: Vec3::ZERO,
        friction,
    };
    let mut max_gap = 0.0_f32;
    let mut max_volume = 0.0_f32;
    let mut interior_contact = false;
    let mut relative_slip = 0.0_f32;
    let mut dissipated = 0.0_f32;
    for i in 0..120 {
        if slide && i >= 65 {
            for v in &mut state.velocities[8..16] {
                v.x += 0.02;
            }
            for v in &mut state.velocities[..8] {
                v.x -= 0.02;
            }
        }
        let preload = 0.12 * (i as f32 / 59.0).min(1.0);
        let sustained_load = if slide {
            0.06 * ((i as f32 - 65.0) / 54.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let shift = preload + sustained_load;
        let planes = [
            Plane {
                unit_normal: Vec3::Y,
                offset: shift,
            },
            Plane {
                unit_normal: -Vec3::Y,
                offset: -2.06 + shift,
            },
        ];
        dissipated += step(&profile, &mut state, &planes, &[], &cfg)?;
        if slide && i >= 65 {
            let vx = |nodes: std::ops::Range<usize>| {
                state.velocities[nodes].iter().map(|v| v.x).sum::<f32>() / 8.0
            };
            relative_slip += (vx(8..16) - vx(0..8)).abs() * cfg.dt;
        }
        let contacts = detect_shell_contacts(profile.skin.as_ref().unwrap(), &state.positions);
        interior_contact |= contacts
            .iter()
            .any(|c| c.gap(&state.positions) < 0.0001 && c.weights[1..].iter().all(|&w| w < -0.01));
        max_gap = contacts
            .iter()
            .fold(max_gap, |m, c| m.max(-c.gap(&state.positions)));
        max_volume = profile.tetrahedra.iter().fold(max_volume, |m, t| {
            m.max((volume(t.nodes.map(|i| state.positions[i])).0 / t.rest_volume - 1.0).abs())
        });
    }
    if !interior_contact {
        return Err("No loaded vertex-to-triangle interior contact");
    }
    let travel = profile
        .skin
        .as_ref()
        .unwrap()
        .attachments
        .iter()
        .map(|a| (state.positions[a.skin].x - profile.positions[a.skin].x).abs())
        .fold(0.0_f32, f32::max);
    Ok((max_volume, max_gap, travel, relative_slip, dissipated))
}
pub fn self_contact_probe() -> Result<(usize, f32, f32), &'static str> {
    // A continuous strip with a U-turn. Opposing flaps start inside the contact margin.
    let rows = [
        (0.0, 0.0),
        (0.0, 0.24),
        (0.0, 0.48),
        (0.08, 0.63),
        (0.001, 0.48),
        (0.001, 0.24),
        (0.001, 0.0),
    ];
    let positions: Vec<_> = rows
        .into_iter()
        .flat_map(|(y, z)| [Vec3::new(0.0, y, z), Vec3::new(0.3, y, z)])
        .collect();
    let mut faces = Vec::new();
    for row in 0..rows.len() - 1 {
        let i = row * 2;
        faces.extend([[i, i + 2, i + 1], [i + 1, i + 2, i + 3]]);
    }
    let patch = ShellPatch::new(faces);
    let membrane = patch
        .edges
        .iter()
        .map(|&e| (e, positions[e[0]].distance(positions[e[1]])))
        .collect();
    let mut profile = RestProfile::new(positions, &[], vec![1.0; rows.len() * 2])?;
    profile.skin = Some(SkinShell {
        patches: vec![patch],
        attachments: Vec::new(),
        membrane,
        bending: Vec::new(),
    });
    let skin = profile.skin.as_ref().unwrap();
    let at_start = detect_shell_contacts(skin, &profile.positions);
    if at_start
        .iter()
        .any(|c| skin.patches[0].is_adjacent(c.nodes[0], [c.nodes[1], c.nodes[2], c.nodes[3]]))
    {
        return Err("Self-contact included neighboring faces");
    }
    let loaded = at_start
        .iter()
        .filter(|c| c.gap(&profile.positions) < 0.0)
        .count();
    let deficit = |contacts: &[SoftContact], points: &[Vec3]| {
        contacts
            .iter()
            .map(|c| (-c.gap(points)).max(0.0))
            .fold(0.0, f32::max)
    };
    let before = deficit(&at_start, &profile.positions);
    let mut state = profile.initial_state();
    let cfg = Step {
        dt: 1.0 / 120.0,
        iterations: 48,
        volume_compliance: 1e-7,
        edge_compliance: 0.006,
        gravity: Vec3::ZERO,
        friction: 0.25,
    };
    for _ in 0..12 {
        step(&profile, &mut state, &[], &[], &cfg)?;
    }
    let end = detect_shell_contacts(skin, &state.positions);
    // Recheck the original opposing sites too, so moving outside the search
    // band cannot make the measured deficit disappear.
    let after = deficit(&end, &state.positions).max(deficit(&at_start, &state.positions));
    Ok((loaded, before, after))
}
pub fn edge_contact_probe() -> Result<(usize, f32, f32), &'static str> {
    let mut profile = RestProfile::new(
        vec![
            Vec3::new(-0.3, 0.0, 0.0),
            Vec3::new(0.3, 0.0, 0.0),
            Vec3::new(-0.3, 0.0, 0.025),
            Vec3::new(0.0, 0.003, -0.3),
            Vec3::new(0.0, 0.003, 0.3),
            Vec3::new(0.025, 0.003, -0.3),
        ],
        &[],
        vec![1.0; 6],
    )?;
    profile.skin = Some(SkinShell {
        patches: vec![
            ShellPatch::new(vec![[0, 2, 1]]),
            ShellPatch::new(vec![[3, 5, 4]]),
        ],
        attachments: Vec::new(),
        membrane: Vec::new(),
        bending: Vec::new(),
    });
    let mut state = profile.initial_state();
    let cfg = Step {
        dt: 1.0 / 120.0,
        iterations: 48,
        volume_compliance: 1e-7,
        edge_compliance: 0.006,
        gravity: Vec3::ZERO,
        friction: 0.0,
    };
    for v in &mut state.velocities[3..] {
        *v = -0.24 * Vec3::Y;
    }
    let predicted: Vec<_> = state
        .positions
        .iter()
        .zip(&state.velocities)
        .map(|(&p, &v)| p + v * cfg.dt)
        .collect();
    let skin = profile.skin.as_ref().unwrap();
    if !detect_shell_contacts(skin, &predicted).is_empty() {
        return Err("Edge-only test also triggered vertex-face contact");
    }
    let pairs = detect_edge_contacts(skin, &state.positions, &predicted);
    let deficit = |points: &[Vec3]| {
        pairs
            .iter()
            .map(|p| (-p.gap(points)).max(0.0))
            .fold(0.0, f32::max)
    };
    let before = deficit(&predicted);
    step(&profile, &mut state, &[], &[], &cfg)?;
    Ok((pairs.len(), before, deficit(&state.positions)))
}
pub fn swept_contact_probe() -> Result<(f32, f32, f32), &'static str> {
    let mut profile = RestProfile::new(
        vec![
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.15, -0.2),
            Vec3::new(2.0, 0.15, -0.2),
            Vec3::new(0.0, 0.15, 2.0),
        ],
        &[],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    )?;
    profile.skin = Some(SkinShell {
        patches: vec![
            ShellPatch::new(vec![[0, 2, 1]]),
            ShellPatch::new(vec![[3, 4, 5]]),
        ],
        attachments: Vec::new(),
        membrane: Vec::new(),
        bending: Vec::new(),
    });
    let mut state = profile.initial_state();
    let cfg = Step {
        dt: 1.0 / 120.0,
        iterations: 24,
        volume_compliance: 1e-7,
        edge_compliance: 0.006,
        gravity: Vec3::ZERO,
        friction: 0.0,
    };
    for v in &mut state.velocities[3..] {
        *v = -36.0 * Vec3::Y;
    }
    let predicted: Vec<_> = state
        .positions
        .iter()
        .zip(&state.velocities)
        .map(|(&p, &v)| p + v * cfg.dt)
        .collect();
    let skin = profile.skin.as_ref().unwrap();
    if !detect_shell_contacts(skin, &predicted).is_empty()
        || !detect_edge_contacts(skin, &state.positions, &predicted).is_empty()
    {
        return Err("Continuous collision case already triggered discrete contacts");
    }
    let (time, _) = swept_vertex_face(3, [0, 2, 1], &state.positions, &predicted)
        .ok_or("Missed swept vertex-face collision")?;
    step(&profile, &mut state, &[], &[], &cfg)?;
    Ok((time, predicted[3].y, state.positions[3].y))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imported_sweep_removes_inward_motion_without_damping_slide() {
        let start = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::new(0.2, 0.2, 0.1),
            Vec3::new(0.2, 0.3, 0.1),
            Vec3::new(0.3, 0.2, 0.1),
        ];
        let mut predicted = start;
        for p in &mut predicted[3..] {
            *p += Vec3::new(0.15, 0.0, -0.3);
        }
        let requested = predicted;
        let hits = solve_imported_sweep(
            &start,
            &mut predicted,
            &[[0, 1, 2]],
            &[[3, 4, 5]],
            &[],
            &[0., 0., 0., 1., 1., 1.],
        );
        assert_eq!(hits, 3);
        for (actual, goal) in predicted[3..].iter().zip(&requested[3..]) {
            assert!(actual.z.abs() < 1e-6);
            assert_eq!((actual.x, actual.y), (goal.x, goal.y));
        }
    }

    #[test]
    fn imported_sweep_retains_contact_starting_on_the_plane() {
        let start = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(0.2, 0.2, 0.0)];
        let mut end = start;
        end[3] += Vec3::new(0.1, 0.0, -0.2);
        let (time, pair) = swept_vertex_face(3, [0, 1, 2], &start, &end).unwrap();
        assert!(time < 1e-6);
        let mut lambda = 0.0;
        project_soft_contact(&mut end, &[0., 0., 0., 1.], &pair, &mut lambda, 0.0);
        assert!(end[3].z.abs() < 1e-6 && end[3].x > 0.29);
    }

    #[test]
    fn imported_edge_search_finds_contact_between_long_edges() {
        let posed = vec![
            Vec3::new(-0.3, 0.0, 0.0),
            Vec3::new(0.3, 0.0, 0.0),
            Vec3::new(-0.3, 0.0, 0.025),
            Vec3::new(0.0, 0.001, -0.3),
            Vec3::new(0.0, 0.001, 0.3),
            Vec3::new(0.025, 0.001, -0.3),
        ];
        let mut rest = posed.clone();
        for p in &mut rest[3..] {
            p.y += 0.2;
        }
        let chest = ShellPatch::new(vec![[0, 2, 1]]);
        let limb = ShellPatch::new(vec![[3, 5, 4]]);
        assert!(imported_pairs(&rest, &posed, &chest.faces, &limb.faces).is_empty());
        let pairs = imported_edge_pairs(&rest, &posed, &posed, &chest, &limb);
        assert!(!pairs.is_empty());
        let mut solved = posed.clone();
        assert!(solve_imported_contact(&rest, &mut solved, &chest.faces, &limb.faces, 1.0) > 0);
        assert!(pairs.iter().all(|pair| pair.gap(&solved) > -1e-4));
        assert!(solved[..3] != posed[..3] && solved[3..] != posed[3..]);
    }
    #[test]
    fn swept_contact_stops_fast_vertex_between_steps() {
        let (time, before, after) = swept_contact_probe().unwrap();
        assert!((time - 0.5).abs() < 1e-5 && before < -0.1);
        assert!(after >= SoftContact::CLEARANCE - 1e-6);
        let start = [Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::new(0.2, 0.12, 0.3)];
        let mut end = start.map(|p| p + 0.04 * Vec3::Y);
        end[3].y = -0.08;
        let (moving_time, contact) = swept_vertex_face(3, [0, 1, 2], &start, &end).unwrap();
        assert!((moving_time - 0.5).abs() < 1e-5 && contact.weights[1..].iter().all(|&w| w < 0.0));
        end[3].x = 2.0;
        assert!(swept_vertex_face(3, [0, 1, 2], &start, &end).is_none());
    }
    #[test]
    fn edge_only_contact_solves_interior_crossing() {
        let (pairs, before, after) = edge_contact_probe().unwrap();
        assert!(pairs > 0 && before > 0.0009 && after < 1e-5);
        assert_eq!((pairs, before, after), edge_contact_probe().unwrap());
    }
    #[test]
    fn folded_shell_rejects_adjacent_faces_and_resolves_nonlocal_contact() {
        let (loaded, before, after) = self_contact_probe().unwrap();
        println!("self-contact: {loaded} active pairs, deficit {before:.6} -> {after:.6}");
        assert!(loaded > 0 && before > 0.0005 && after < before * 0.1);
        assert_eq!((loaded, before, after), self_contact_probe().unwrap());
    }
    #[test]
    fn contact_friction_obeys_normal_load_and_preserves_momentum() {
        let contact = SoftContact {
            nodes: [0, 1, 2, 3],
            weights: [1.0, -0.25, -0.25, -0.5],
            normal: Vec3::Y,
        };
        let mut velocities = [Vec3::X, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO];
        let mass = [1.0; 4];
        apply_contact_friction(
            &mut velocities,
            &mass,
            std::slice::from_ref(&contact),
            &[0.0],
            0.1,
            0.5,
        );
        assert_eq!(velocities, [Vec3::X, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO]);
        apply_contact_friction(
            &mut velocities,
            &mass,
            std::slice::from_ref(&contact),
            &[0.04],
            0.1,
            0.5,
        );
        assert!((velocities[0].x - 0.8).abs() < 1e-6);
        assert!(velocities.into_iter().sum::<Vec3>().distance(Vec3::X) < 1e-6);
        apply_contact_friction(
            &mut velocities,
            &mass,
            std::slice::from_ref(&contact),
            &[1.0],
            0.1,
            0.5,
        );
        let slip = velocities
            .iter()
            .zip(contact.weights)
            .map(|(v, w)| v.x * w)
            .sum::<f32>();
        assert!(slip.abs() < 1e-6);
    }
    #[test]
    fn sliding_contact_dissipates_energy_without_breaking_volume_or_contact() {
        let (free, friction, volume, gap, energy) = friction_probe().unwrap();
        println!("relative slip {free:.6} -> {friction:.6}; volume {volume:.6}; deficit {gap:.6}; dissipated {energy:.6}");
        assert!(energy > 1e-5 && gap < SoftContact::CLEARANCE && volume < 0.04);
    }
    #[test]
    fn automatic_shell_contacts_keep_offset_soft_blocks_apart_under_load() {
        let (volume, gap, travel) = soft_contact_probe().unwrap();
        println!(
            "automatic contact: volume {volume}, clearance deficit {gap}, lateral displacement {travel}"
        );
        assert!(volume < 0.04 && gap < SoftContact::CLEARANCE && travel > 0.01);
        assert_eq!((volume, gap, travel), soft_contact_probe().unwrap());
    }
    #[test]
    fn shell_and_volume_react_together_to_moving_boundaries() {
        let m = shell_probe().unwrap();
        println!("{m:?}");
        assert!(m.volume_error < 0.06);
        assert!(m.node_penetration_m < 1e-5);
        assert!(m.attachment_error_m < 0.012);
        assert!(m.shell_travel_m > 0.09);
        assert_eq!(m, shell_probe().unwrap());
    }
    #[test]
    fn rigid_capsule_projects_nodes_and_preserves_positive_volume() {
        let (volume_error, penetration) = rigid_core_probe().unwrap();
        assert!(penetration < 1e-6);
        assert!(volume_error < 0.035);
    }
    #[test]
    fn affine_volume_and_analytic_gradient() {
        let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        let (v, g) = volume(points);
        let stretched = points.map(|p| p * Vec3::new(0.5, 2.0, 1.5));
        assert!((volume(stretched).0 / v - 1.5).abs() < 1e-6);
        for i in 0..4 {
            for axis in 0..3 {
                let mut plus = points;
                let mut minus = points;
                plus[i][axis] += 0.001;
                minus[i][axis] -= 0.001;
                let delta = (volume(plus).0 - volume(minus).0) / 0.002;
                assert!((delta - g[i][axis]).abs() < 1e-4);
            }
        }
        assert!(RestProfile::new(points.to_vec(), &[[0, 2, 1, 3]], vec![1.0; 4]).is_err());
    }

    #[test]
    fn press_preserves_volume_and_expands_laterally() {
        let (volume_error, penetration, expansion) = press_probe().unwrap();
        assert!(penetration < 1e-6);
        assert!(volume_error < 0.035);
        assert!(expansion > 0.05);
        assert_eq!(
            (volume_error, penetration, expansion),
            press_probe().unwrap()
        );
    }
}
