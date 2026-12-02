struct Camera {
    view_projection: mat4x4<f32>,
    eye_and_grid: vec4<f32>,
    options: vec4<f32>,
    details: vec4<f32>,
    backlight: vec4<f32>,
    display_style: vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var baked_normals: texture_2d<f32>;
@group(0) @binding(2) var normal_sampler: sampler;

struct ImportedMaterial {
    base: vec4<f32>,
    pbr: vec4<f32>,
    emissive: vec4<f32>,
    controls: vec4<f32>,
}
@group(1) @binding(0) var<uniform> material: ImportedMaterial;
@group(1) @binding(1) var material_sampler: sampler;
@group(1) @binding(2) var material_color: texture_2d<f32>;
@group(1) @binding(3) var material_normal: texture_2d<f32>;
@group(1) @binding(4) var material_mr: texture_2d<f32>;
@group(1) @binding(5) var material_ao: texture_2d<f32>;
@group(1) @binding(6) var material_emissive: texture_2d<f32>;

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) edge_and_mask: vec2<f32>,
    @location(4) rest: vec3<f32>,
    @location(5) strain_a: vec4<f32>,
    @location(6) strain_b: vec4<f32>,
    @location(7) rotation: vec4<f32>,
    @location(8) metric_a: vec4<f32>,
    @location(9) metric_b: vec4<f32>,
    @location(10) optics: vec3<f32>,
    @location(11) topology_barycentric: vec3<f32>,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) edge_and_mask: vec2<f32>,
    @location(4) rest: vec3<f32>,
    @location(5) strain_a: vec4<f32>,
    @location(6) strain_b: vec4<f32>,
    @location(7) rotation: vec4<f32>,
    @location(8) metric_a: vec4<f32>,
    @location(9) metric_b: vec4<f32>,
    @location(10) optics: vec3<f32>,
) -> VertexOut {
    // Imported BodyMesh emits three corner vertices and a centroid for each triangle.
    let corner = vertex_index % 4u;
    let barycentric = select(vec3(select(0.0, 1.0, corner == 0u),
        select(0.0, 1.0, corner == 1u), select(0.0, 1.0, corner == 2u)),
        vec3(1.0 / 3.0), corner == 3u);
    return VertexOut(camera.view_projection * vec4(position, 1.0), position, normal, uv, edge_and_mask, rest, strain_a, strain_b, rotation, metric_a, metric_b, optics, barycentric);
}

// Fixed material-space axes. The projected directions cover the tangent plane.
const DSN_AXES = array<vec3<f32>, 7>(
    vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0),
    vec3(0.57735, 0.57735, 0.57735), vec3(-0.57735, -0.57735, 0.57735),
    vec3(-0.57735, 0.57735, -0.57735), vec3(0.57735, -0.57735, -0.57735)
);

fn rotate_direction(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

fn directional_strain(t: vec3<f32>, a: vec4<f32>, b: vec4<f32>) -> f32 {
    let pairs = vec3(t.x * t.y, t.x * t.z, t.y * t.z);
    return dot(t * t, a.xyz) + 2.0 * dot(pairs, vec3(a.w, b.xy));
}


struct TangentMetric {
    u: vec3<f32>,
    v: vec3<f32>,
    inverse_stretch: mat2x2<f32>,
    area: f32,
}

fn strain_product(v: vec3<f32>, a: vec4<f32>, b: vec4<f32>) -> vec3<f32> {
    return vec3(
        a.x * v.x + a.w * v.y + b.x * v.z,
        a.w * v.x + a.y * v.y + b.y * v.z,
        b.x * v.x + b.y * v.y + a.z * v.z
    );
}

fn tangent_metric(normal: vec3<f32>, a: vec4<f32>, b: vec4<f32>) -> TangentMetric {
    let axis = select(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0), abs(normal.z) > 0.90);
    let u = normalize(cross(axis, normal));
    let v = cross(normal, u);
    let eu = strain_product(u, a, b);
    let ev = strain_product(v, a, b);
    // Packed metric components equal half of the geometric Green-Lagrange strain.
    let x = 1.0 + 4.0 * dot(u, eu);
    let y = 1.0 + 4.0 * dot(v, ev);
    let shear = 4.0 * dot(v, eu);
    let mean = 0.5 * (x + y);
    let smallest = mean - length(vec2(0.5 * (x - y), shear));
    let regularize = max(0.25 - smallest, 0.0);
    let xx = x + regularize;
    let yy = y + regularize;
    let area = sqrt(max(xx * yy - shear * shear, 0.0625));
    // Analytic inverse square root of the two-dimensional stretch tensor C.
    let den = max((xx + area) * (yy + area) - shear * shear, 1.0e-4);
    let inverse = mat2x2(vec2(yy + area, -shear), vec2(-shear, xx + area))
        * (sqrt(xx + yy + 2.0 * area) / den);
    return TangentMetric(u, v, inverse, area);
}

fn deform_gradient(metric: TangentMetric, g: vec3<f32>) -> vec3<f32> {
    let local = metric.inverse_stretch * vec2(dot(g, metric.u), dot(g, metric.v));
    return metric.u * local.x + metric.v * local.y;
}

const CELL_AXES = array<vec3<f32>, 3>(
    vec3(0.7636, 0.5411, 0.3517), vec3(-0.6477, 0.6173, 0.4453),
    vec3(0.2694, -0.4589, 0.8466)
);

fn stretch_ratio(strain: f32) -> f32 {
    return sqrt(max(0.36, 1.0 + 2.0 * strain));
}

fn phase_span(tangent: vec3<f32>, view: vec3<f32>, normal: vec3<f32>, pixel: f32) -> f32 {
    let facing = max(abs(dot(view, normal)), 0.25);
    let grazing = dot(tangent, view) / facing;
    return pixel * sqrt(dot(tangent, tangent) + grazing * grazing);
}

fn pair_score(a: vec3<f32>, b: vec3<f32>, normal: vec3<f32>) -> f32 {
    let score = dot(cross(a, b), normal);
    let square = score * score;
    return square * square;
}

struct FoldField {
    slope: vec3<f32>,
    offset: vec3<f32>,
    offset_gradient: mat3x3<f32>,
    valley: f32,
}

// In the import viewer, favor bands perpendicular to the principal shortening.
// Keep their phases in rest space as neighboring points change orientation.
fn joint_fold_slope(in: VertexOut, n: vec3<f32>, view: vec3<f32>, pixel: f32) -> vec3<f32> {
    let basis = tangent_metric(n, in.metric_a, in.metric_b);
    let eu = strain_product(basis.u, in.strain_a, in.strain_b);
    let ev = strain_product(basis.v, in.strain_a, in.strain_b);
    let xx = dot(basis.u, eu);
    let yy = dot(basis.v, ev);
    let mean = 0.5 * (xx + yy);
    let radius = length(vec2(0.5 * (xx - yy), dot(basis.v, eu)));
    let low = mean - radius;
    let high = mean + radius;
    let compression = smoothstep(0.012, 0.13, -low);
    if compression <= 0.0 { return vec3(0.0); }
    var slope = vec3(0.0);
    var total = 0.0;
    for (var i = 0u; i < 7u; i += 1u) {
        let axis = DSN_AXES[i];
        let t = axis - dot(axis, n) * n;
        let span = length(t);
        let along = t / max(0.001, span);
        let load = directional_strain(along, in.strain_a, in.strain_b);
        let alignment = clamp((high - load) / max(0.001, 2.0 * radius), 0.0, 1.0);
        let weight = pow(alignment, 8.0) * smoothstep(0.35, 0.85, span);
        let shortening = -2.0 * directional_strain(along, in.metric_a, in.metric_b);
        let inner = smoothstep(0.0, 0.07, max(shortening, -in.strain_b.z));
        let stretch_fade = smoothstep(-0.035, 0.0, shortening);
        let warp = DSN_AXES[(i + 2u) % 7u];
        let w = 17.0 * dot(in.rest, warp) + f32(i);
        let phase = 112.0 * dot(in.rest, axis) + 0.45 * sin(w) + f32(i) * 2.07;
        let grad = t + (warp - n * dot(warp, n)) * (7.65 / 112.0 * cos(w));
        let band_filter = 1.0 - smoothstep(0.7, 2.6, 112.0 * phase_span(grad, view, n, pixel) / stretch_ratio(load));
        // Gradient of a narrow, smooth trough with a broad shoulder.
        let profile = sin(phase) * exp(1.8 * (cos(phase) - 1.0));
        slope += weight * inner * stretch_fade * band_filter * profile * grad;
        total += weight;
    }
    return slope * (0.24 * compression * smoothstep(0.003, 0.03, radius) / max(0.35, total));
}
fn fold_field(in: VertexOut, rest_normal: vec3<f32>, view: vec3<f32>, pixel: f32) -> FoldField {
    let flexibility = in.strain_b.w;
    let animated = (u32(camera.options.w) & 4u) != 0u;
    let grip_damping = 1.0 - 0.98 * smoothstep(0.0008, 0.014, in.optics.z);
    let concavity = max(0.0, -in.strain_b.z) * grip_damping;
    var loads: array<f32, 7>;
    var strongest = 0.0;
    for (var i = 0u; i < 7u; i += 1u) {
        let axis = DSN_AXES[i];
        let tangent = axis - rest_normal * dot(axis, rest_normal);
        let tangent_sq = dot(tangent, tangent);
        let alignment = smoothstep(0.03, 0.42, tangent_sq);
        let strain = directional_strain(tangent, in.strain_a, in.strain_b) / max(0.05, tangent_sq);
        loads[i] = strain * grip_damping;
        strongest = max(strongest, -loads[i] * alignment);
    }

    var fold = FoldField(vec3(0.0), vec3(0.0), mat3x3<f32>(), 0.0);
    if strongest <= 0.008 { return fold; }
    var gathering_weight = 0.0;
    for (var i = 0u; i < 7u; i += 1u) {
        let axis = DSN_AXES[i];
        let tangent = axis - rest_normal * dot(axis, rest_normal);
        let orient = smoothstep(0.03, 0.72, dot(tangent, tangent));
        let strain = loads[i];
        let aligned = smoothstep(0.52, 0.94, -strain / max(0.015, strongest));
        let compress = smoothstep(0.018, 0.17, -strain) * aligned;
        let j = f32(i);

        // The curved fold profile is anchored to the reference surface.
        let warp = DSN_AXES[(i + 2u) % 7u];
        let warp_phase = dot(in.rest, warp) * 21.0 + j * 1.47;
        let warp_offset = sin(warp_phase);
        let warp_tangent = warp - rest_normal * dot(warp, rest_normal);
        let warp_rate = 21.0 * cos(warp_phase);
        let coordinate = dot(in.rest, axis);
        let broad_frequency = (78.0 + j * 4.0) * select(1.0, 1.31, animated);
        let broad_phase = coordinate * broad_frequency + 0.68 * warp_offset + j * 2.07;
        let broad_direction = tangent + warp_tangent * (0.68 * warp_rate / broad_frequency);
        let broad_span = phase_span(broad_direction, view, rest_normal, pixel)
            * broad_frequency / stretch_ratio(strain);
        let broad_filter = 1.0 - smoothstep(0.72, 2.65, broad_span);
        let harmonic = 0.28 * compress * (1.0 - smoothstep(0.70, 2.60, 2.0 * broad_span));
        let profile = sin(broad_phase) + harmonic * sin(2.0 * broad_phase);
        let weight = orient * compress * broad_filter * select(1.0, 0.70, animated);
        fold.slope += weight * (0.13 + 0.19 * flexibility)
            * (1.0 + 0.45 * concavity) * profile * broad_direction;
        gathering_weight += weight;
        if pixel < 0.0028 {
            // Sampling the same profile draws the fine grooves toward each fold trough.
            // Columns are gradients of the displacement components in material space.
            let cosine = cos(broad_phase);
            let profile_rate = cosine + 2.0 * harmonic * cos(2.0 * broad_phase);
            let gather = weight * (0.43 + 0.15 * flexibility);
            fold.offset += tangent * (gather * profile / broad_frequency);
            let rate = broad_direction * (gather * profile_rate);
            fold.offset_gradient += mat3x3(rate * tangent.x, rate * tangent.y, rate * tangent.z);
            fold.valley += weight * smoothstep(0.10, 0.92, cosine);

        }
    }
    let normalization = max(1.0, gathering_weight);
    fold.slope /= normalization;
    fold.offset /= normalization;
    fold.offset_gradient = fold.offset_gradient * (1.0 / normalization);
    fold.valley /= normalization;
    return fold;
}

struct CellInterior {
    height: f32,
    slope: vec3<f32>,
    visibility: f32,
}

fn crown_slope(a: CellInterior, b: CellInterior) -> vec3<f32> {
    // The product reaches zero with a flat slope at both sets of groove edges.
    return min(a.visibility, b.visibility) * (a.slope * b.height + b.slope * a.height);
}

fn cell_gradient(in: VertexOut, rest_normal: vec3<f32>, view: vec3<f32>, pixel: f32, metric: TangentMetric, fold: FoldField) -> vec3<f32> {
    if pixel >= 0.0028 { return vec3(0.0); }
    let distance_fade = 1.0 - smoothstep(0.00115, 0.0028, pixel);
    let ab = 1.26 * pair_score(CELL_AXES[0], CELL_AXES[1], rest_normal);
    let bc = pair_score(CELL_AXES[1], CELL_AXES[2], rest_normal);
    let ca = pair_score(CELL_AXES[2], CELL_AXES[0], rest_normal);
    let pair_weights = vec3(ab, bc, ca) / max(1e-4, ab + bc + ca);
    let weights = pair_weights.xyz + pair_weights.zxy;
    var cuts: array<f32, 3>;
    var slopes: array<vec3<f32>, 3>;
    var interiors: array<CellInterior, 3>;
    let position = in.rest + fold.offset;

    for (var i = 0u; i < 3u; i += 1u) {
        let family = CELL_AXES[i];
        let adjacent = CELL_AXES[(i + 1u) % 3u];
        let other = CELL_AXES[(i + 2u) % 3u];
        let f = f32(i);
        let frequency = 374.0 + 26.0 * f;

        // Warped scalar fields share a material-space origin across the entire mesh.
        let curve_a = dot(position, adjacent) * (234.0 + 18.0 * f) + 2.41 * f;
        let curve_b = dot(position, other) * (538.0 - 32.0 * f) + 1.62;
        let direction = family
            + adjacent * (0.30 * (234.0 + 18.0 * f) / frequency * cos(curve_a))
            + other * (0.15 * (538.0 - 32.0 * f) / frequency * cos(curve_b));
        let tangent = direction - rest_normal * dot(direction, rest_normal);
        let tangent_length_sq = dot(tangent, tangent);
        let strain = 2.0 * directional_strain(tangent, in.metric_a, in.metric_b) / max(0.055, tangent_length_sq);
        let tension = smoothstep(0.015, 0.22, strain);
        let gather_gradient = fold.offset_gradient * tangent;
        let phase = dot(position, family) * frequency
            + 0.30 * sin(curve_a) + 0.15 * sin(curve_b) + 0.71 * f;
        let deformed = deform_gradient(metric, tangent + gather_gradient);
        let convergence = dot(tangent, gather_gradient) / max(0.055, tangent_length_sq);
        let along_fold = smoothstep(0.05, 0.36, convergence);
        let crossing_fade = 1.0 - 0.85 * fold.valley * (1.0 - along_fold);
        let compression = smoothstep(0.025, 0.18, -strain);
        let span = phase_span(deformed, view, rest_normal, pixel) * frequency;
        let fade = 1.0 - smoothstep(0.13, 0.40, span);
        let projection = smoothstep(0.035, 0.51, tangent_length_sq);
        let local_depth = (0.0044 + 0.0090 * in.strain_b.w) * (1.0 - 0.19 * tension)
            * (1.0 + 0.51 * compression);
        let groove_width = (0.114 - 0.023 * tension + 0.016 * compression)
            * (0.94 + 0.13 * cos(curve_a - curve_b * 0.41));

        // Compact furrow profile: value and slope reach zero before each repeat boundary.
        // Filter subpixel grooves instead of hiding the entire cell at close inspection.
        let width = sqrt(groove_width * groove_width + 0.25 * span * span);
        let cell_phase = fract(phase);
        let distance = (fract(cell_phase + 0.5) - 0.5) / width;
        let support = max(0.0, 1.0 - distance * distance);
        let weight = weights[i] * fade * projection * distance_fade * crossing_fade * (groove_width / width);
        cuts[i] = weight * support * support * support;
        slopes[i] = deformed * local_depth * weight
            * (6.0 * distance * support * support / width);

        // The same phases locate the groove and the rounded crest halfway between grooves.
        let angle = 6.2831853 * cell_phase;
        let height = 0.5 * (1.0 - cos(angle));
        let slope = deformed * (3.14159265 * sin(angle));
        let visibility = fade * projection * crossing_fade
            * (1.0 - 0.62 * tension) * (1.0 + 0.15 * compression);
        interiors[i] = CellInterior(height, slope, visibility);
    }

    let crowns = pair_weights.x * crown_slope(interiors[0], interiors[1])
        + pair_weights.y * crown_slope(interiors[1], interiors[2])
        + pair_weights.z * crown_slope(interiors[2], interiors[0]);
    let crown_strength = (0.017 + 0.013 * in.strain_b.w) * distance_fade;
    // Soft union of furrows keeps the shared borders shallow at junctions.
    return crown_strength * crowns + slopes[0] * (1.0 - cuts[1]) * (1.0 - cuts[2])
        + slopes[1] * (1.0 - cuts[2]) * (1.0 - cuts[0])
        + slopes[2] * (1.0 - cuts[0]) * (1.0 - cuts[1]);
}

fn normal_from_dsn(in: VertexOut, base: vec3<f32>, view: vec3<f32>) -> vec3<f32> {
    let q = in.rotation * inverseSqrt(max(dot(in.rotation, in.rotation), 1e-8));
    let inverse = vec4(-q.xyz, q.w);
    let rest_normal = rotate_direction(inverse, base);
    let rest_view = rotate_direction(inverse, view);
    let pixel = distance(camera.eye_and_grid.xyz, in.world) / max(1.0, camera.details.y);
    let metric = tangent_metric(rest_normal, in.metric_a, in.metric_b);
    if camera.details.x > 1.5 {
        let folded = rotate_direction(q, joint_fold_slope(in, rest_normal, rest_view, pixel));
        return normalize(base - folded / max(1.0, length(folded) / 0.12));
    }
    let fold = fold_field(in, rest_normal, rest_view, pixel);
    let gradients = fold.slope + cell_gradient(in, rest_normal, rest_view, pixel, metric, fold);
    let transported = rotate_direction(q, gradients);
    let slope = transported / max(1.0, length(transported) * 1.33);
    return normalize(base - slope);
}

fn transmitted_skin(in: VertexOut, base: vec3<f32>, normal: vec3<f32>, view: vec3<f32>, body: bool) -> vec3<f32> {
    let lamp = camera.backlight.xyz;
    let incidence = max(0.0, dot(-normal, lamp));
    if incidence < 0.015 || camera.backlight.w <= 0.0 { return vec3(0.0); }
    let q = in.rotation * inverseSqrt(max(dot(in.rotation, in.rotation), 1e-8));
    let rest_normal = rotate_direction(vec4(-q.xyz, q.w), normal);
    let metric = tangent_metric(rest_normal, in.metric_a, in.metric_b);
    let stretch = clamp(metric.area, 0.65, 3.0);
    // A pulled lip has a shorter optical path than the attached bulk tissue.
    let free_skin = select(0.0, smoothstep(0.012, 0.076, in.optics.y), body);
    let attached = max(0.011, in.optics.x);
    let lifted = min(0.020, attached);
    let thickness = mix(attached, lifted, free_skin) / mix(1.0, stretch, 0.70 + 0.30 * free_skin);
    let path = thickness / max(0.23, incidence);
    let transmission = exp(-path * vec3(9.0, 57.0, 125.0));
    let forward = 0.27 + 0.73 * pow(max(0.0, dot(view, -lamp)), 1.5);
    let response = (0.60 + 0.40 * sqrt(max(0.0, base.r))) * incidence * forward;
    return transmission * camera.backlight.w * response * vec3(0.98, 0.62, 0.44);
}

fn with_tangent_normal(in: VertexOut, base: vec3<f32>, detail: vec3<f32>, texel: vec3<f32>) -> vec3<f32> {
    let px = dpdx(in.world);
    let py = dpdy(in.world);
    let ux = dpdx(in.uv);
    let uy = dpdy(in.uv);
    let determinant = ux.x * uy.y - ux.y * uy.x;
    if abs(determinant) < 1e-10 { return detail; }
    let parity = sign(determinant);
    let u = parity * (px * uy.y - py * ux.y);
    let v = parity * (py * ux.x - px * uy.x);
    let tangent_u = u - base * dot(u, base);
    if dot(tangent_u, tangent_u) < 1e-14 { return detail; }
    let axis_u = normalize(tangent_u);
    let axis_v = cross(base, axis_u);
    let handedness = select(-1.0, 1.0, dot(axis_v, v) >= 0.0);
    // The UV sidecar flips V to image coordinates; the baked green channel points up.
    let slope = (axis_u * texel.x + handedness * axis_v * texel.y) / max(0.30, texel.z);
    return normalize(detail + slope);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let body = camera.options.y > 0.5;
    let smooth_normal = in.normal * inverseSqrt(max(dot(in.normal, in.normal), 1e-8));
    let cross_normal = cross(dpdx(in.world), dpdy(in.world));
    let geometric = cross_normal * inverseSqrt(max(dot(cross_normal, cross_normal), 1e-12));
    let aligned = geometric * select(-1.0, 1.0, dot(geometric, smooth_normal) >= 0.0);
    let strain_visible = camera.details.z > 0.5;
    let dsn_enabled = camera.details.x > 0.5 && !strain_visible;
    let surface_options = u32(camera.options.w);
    let detail = select(0.0, 0.15, body && (surface_options & 1u) != 0u && !dsn_enabled);
    let normal_base = normalize(mix(smooth_normal, aligned, detail) + vec3(0.0, 0.0, 1e-6));
    let view = normalize(camera.eye_and_grid.xyz - in.world);
    var normal = normal_base;
    if dsn_enabled {
        normal = normal_from_dsn(in, normal_base, view);
    }
    if (surface_options & 2u) != 0u && !strain_visible {
        let texel = textureSample(baked_normals, normal_sampler, in.uv).xyz * 2.0 - 1.0;
        normal = with_tangent_normal(in, normal_base, normal, texel * vec3(0.80, -0.80, 1.0));
    }
    if material.controls.y > 0.5 && !strain_visible {
        let texel = textureSample(material_normal, material_sampler, in.uv).xyz * 2.0 - 1.0;
        normal = with_tangent_normal(in, normal_base, normal, vec3(texel.xy * material.pbr.z, texel.z));
    }
    normal *= select(-1.0, 1.0, front);
    let light = normalize(vec3(-0.55, 0.8, 0.65));
    let fill = select(0.0, 0.18 * max(dot(normal, view), 0.0), body);
    let diffuse = 0.31 + fill * (1.0 - max(dot(normal, light), 0.0)) + 0.68 * max(dot(normal, light), 0.0);
    let specular = pow(max(dot(normal, normalize(light + view)), 0.0), 25.0);
    let rim = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    let patch_base = mix(vec3(0.47, 0.128, 0.091), vec3(0.76, 0.27, 0.17), in.uv.y);
    let clay = mix(vec3(0.34, 0.25, 0.20), vec3(0.63, 0.48, 0.39), clamp(in.world.y * 0.18 + 0.55, 0.0, 1.0));
    var surface_color = select(patch_base, clay, body);
    var metal = 0.0;
    var roughness = 0.5;
    var ambient = 1.0;
    var emission = vec3(0.0);
    var opacity = 1.0;
    if material.controls.x > 0.5 {
        let color_map = textureSample(material_color, material_sampler, in.uv) * material.base;
        let mr = textureSample(material_mr, material_sampler, in.uv);
        surface_color = color_map.rgb;
        opacity = color_map.a;
        roughness = clamp(mr.g * material.pbr.x, 0.045, 1.0);
        metal = mr.b * material.pbr.y;
        ambient = mix(1.0, textureSample(material_ao, material_sampler, in.uv).r, material.controls.z);
        emission = textureSample(material_emissive, material_sampler, in.uv).rgb * material.emissive.rgb;
    }
    let mask_blend = in.edge_and_mask.y * 0.8 * camera.options.z;
    let base = mix(surface_color, vec3(0.055, 0.52, 0.42), mask_blend);
    var color = base * diffuse + vec3(1.0, 0.74, 0.52) * specular * 0.24
        + vec3(0.27, 0.17, 0.16) * rim;
    if material.controls.x > 0.5 {
        let h = normalize(light + view);
        let ndotl = max(0.0, dot(normal, light));
        let ndotv = max(0.001, dot(normal, view));
        let ndoth = max(0.0, dot(normal, h));
        let a2 = roughness * roughness * roughness * roughness;
        let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
        let distribution = a2 / max(0.0001, 3.14159265 * d * d);
        let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
        let geometry = ndotl * ndotv / max(0.001, (ndotl * (1.0 - k) + k) * (ndotv * (1.0 - k) + k));
        let f0 = mix(vec3(0.04), base, metal);
        let fresnel = f0 + (vec3(1.0) - f0) * pow(1.0 - max(0.0, dot(view, h)), 5.0);
        color = base * (ambient * (0.28 + fill * (1.0 - ndotl)) + (1.0 - metal) * ndotl * 0.65)
            + fresnel * (distribution * geometry / max(0.004, 4.0 * ndotv)) + emission;
    }
    if camera.details.w > 0.5 && !strain_visible {
        let soft_front = 0.23 * max(0.0, 1.0 - abs(dot(normal_base, light) + 0.26));
        color += base * vec3(0.62, 0.19, 0.086) * soft_front;
        color += transmitted_skin(in, base, normal_base * select(-1.0, 1.0, front), view, body);
    }
    if strain_visible {
        let display_strain = clamp(2.0 * in.edge_and_mask.y - 1.0, -1.0, 1.0);
        let cold = vec3(0.025, 0.34, 0.82);
        let hot = vec3(0.92, 0.115, 0.033);
        let neutral = vec3(0.30, 0.33, 0.36);
        let palette = mix(neutral, select(cold, hot, display_strain >= 0.0), abs(display_strain));
        color = palette * (0.72 + 0.28 * max(0.0, dot(smooth_normal, light)));
    }
    if camera.display_style.z > 0.5 {
        let lit = 0.36 + 0.47 * max(0.0, dot(normal, light)) + 0.16 * fill;
        color = vec3(0.208, 0.226, 0.253) * lit
            + vec3(0.58, 0.61, 0.66) * specular * 0.11;
    }
    if camera.display_style.y > 0.5 {
        let weight = clamp(in.edge_and_mask.y, 0.0, 1.0);
        let low = vec3(0.050, 0.178, 0.604);
        let middle = vec3(0.051, 0.508, 0.283);
        let high = vec3(0.888, 0.122, 0.058);
        let palette = select(mix(low, middle, weight * 2.0),
            mix(middle, high, weight * 2.0 - 1.0), weight >= 0.5);
        color = palette;
    }
    let tile = in.uv * vec2(18.0, 14.0);
    let distance_to_edge = abs(fract(tile + 0.5) - 0.5);
    let pixel = max(fwidth(tile), vec2(0.00001));
    let lines = 1.0 - smoothstep(vec2(0.15), vec2(1.15), distance_to_edge / pixel);
    let edge_px = in.edge_and_mask.x / max(fwidth(in.edge_and_mask.x), 0.00001);
    let barycentric = select(in.optics, in.topology_barycentric, camera.display_style.w > 0.5);
    let bary_px = barycentric / max(fwidth(barycentric), vec3(0.00001));
    var edges = in.rest;
    if camera.display_style.w > 0.5 {
        let bits = u32(round(in.edge_and_mask.x));
        edges = vec3<f32>(f32(bits & 1u), f32((bits >> 1u) & 1u), f32((bits >> 2u) & 1u));
    }
    let polygon_edges = edges * (vec3(1.0) - smoothstep(vec3(0.12), vec3(1.35), bary_px));
    let polygon_lines = max(polygon_edges.x, max(polygon_edges.y, polygon_edges.z));
    if camera.display_style.w > 1.5 && polygon_lines < 0.26 {
        discard;
    }
    let model_lines = select(1.0 - smoothstep(0.08, 0.8, edge_px), polygon_lines, camera.details.z > 1.5);
    let grid = select(max(lines.x, lines.y), model_lines, body);
    var linear = mix(color, vec3(0.035, 0.02, 0.019), grid * camera.eye_and_grid.w * 0.79);
    if camera.display_style.w > 1.5 {
        linear = vec3(0.19, 0.34, 0.49) * (0.65 + polygon_lines * 0.35);
    } else if camera.display_style.w > 0.5 {
        linear = mix(linear, vec3(0.032, 0.046, 0.065), polygon_lines * 0.85);
    }
    // Bone Lab reserves negative edge markers for explicit diagnostics and reference wire.
    if in.edge_and_mask.x < -1.5 {
        let diagnostic = vec3(in.uv, in.edge_and_mask.y);
        linear = mix(diagnostic * (0.72 + 0.28 * max(0.0, dot(smooth_normal, light))),
                     vec3(0.035, 0.02, 0.019), polygon_lines * camera.eye_and_grid.w * 0.79);
    } else if in.edge_and_mask.x < -0.5 {
        if polygon_lines < 0.5 { discard; }
        linear = vec3(0.075, 0.73, 0.94);
    }
    let encoded = select(1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055, linear * 12.92,
        linear <= vec3(0.0031308));
    if material.controls.x > 0.5 && opacity < material.pbr.w { discard; }
    // Coverage transparency preserves depth ordering in the opaque surface pass.
    if camera.display_style.x < 1.0 {
        let pattern = array<u32, 16>(0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
        let sample_pos = vec2<u32>(in.clip.xy) % vec2<u32>(4u);
        if camera.display_style.x <= (f32(pattern[sample_pos.y * 4u + sample_pos.x]) + 0.5) / 16.0 {
            discard;
        }
    }
    return vec4(select(encoded, linear, camera.options.x > 0.5), 1.0);
}
