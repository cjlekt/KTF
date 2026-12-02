"""AFR V3 zonal meshing with direct quad strips."""

import argparse
import ctypes
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from afr_closed_surface import Flow, Profile, end_errors, flow_metrics, serialize_guides, unit
from axial_flow_retopology import CASES, diagnosis, read_atlas_part, surface_frame
from prepare_bone_library import pack, read_component
from retopologize_bone_library import Anatomy, mesh_at, nearest, polygon_ratios, unpack


ZONE_NAMES = ("shaft", "rounded", "taper", "concave", "ridge", "transition", "conflict", "joint")


def src_zones(flow, profiles, samples, travel):
    source = flow.anatomy.source
    centroids = samples.mean(axis=1)
    contours = samples - centroids[:, None, :]
    width = np.linalg.svd(contours, compute_uv=False)[:, :2] / np.sqrt(samples.shape[1])
    perimeter = np.asarray([pr.perimeter for pr in profiles])
    taper = np.abs(np.gradient(np.log(np.maximum(perimeter, 1e-8)), travel)) * width[:, 0]
    roundness = width[:, 1] / np.maximum(width[:, 0], 1e-8)
    faces = flow.t[source.faces].mean(axis=1)
    levels = np.asarray([p.level for p in profiles])
    rows = np.clip(np.searchsorted(levels, faces), 0, len(profiles) - 1)
    bends = flow.anatomy.bend
    concave = np.zeros(len(faces))
    adj = source.face_adjacency[~source.face_adjacency_convex]
    np.maximum.at(concave, adj.ravel(), np.repeat(source.face_adjacency_angles[~source.face_adjacency_convex], 2))
    hazard = cKDTree(flow.profile_geometry.reshape(-1, 3)).query(source.triangles_center)[1]
    cost = flow.energy_map.ravel()[hazard]
    zones = np.zeros(len(faces), dtype=np.uint8)
    zones[roundness[rows] > .67] = 1
    zones[taper[rows] > .20] = 2
    zones[concave > .19] = 3
    zones[(bends > .20) & (concave < bends * .55)] = 4
    zones[(taper[rows] > .39) & (bends > .12)] = 5
    zones[cost > np.quantile(cost, .92)] = 6
    distance = np.minimum(travel[rows], travel[-1] - travel[rows])
    zones[(distance < 1.65 * width[rows, 0]) & (roundness[rows] > .44)] = 7
    return zones, taper, perimeter, width[:, 0]


class Bands:
    def __init__(self, flow):
        self.flow = flow
        self.profiles = [Profile(flow.anatomy.source, flow.t, level)
                         for level in .5 - .5 * np.cos(np.linspace(.015, np.pi - .015, 289))]
        self.samples = np.asarray([p.sample(64, 0)[0] for p in self.profiles])
        center = self.samples.mean(axis=1)
        path = np.vstack((flow.poles[:1], center, flow.poles[1:]))
        distance = np.linalg.norm(np.diff(path, axis=0), axis=1)
        self.travel = np.cumsum(distance)[:-1]
        self.length = distance.sum()
        self.zones, taper, self.perimeter, width = src_zones(flow, self.profiles, self.samples, self.travel)
        self.width = width
        self.taper = taper
        tangent = unit(np.gradient(center, axis=0))
        turns = np.linalg.norm(np.gradient(tangent, axis=0), axis=1)
        self.rate = 1 + np.clip(taper, 0, .8) * .8 + np.clip(turns * 2, 0, .8)
        # A speed proportional to perimeter change and transverse width
        # retains end details instead of placing fixed axial percentages.
        self.rate += .35 * np.clip(np.median(width) / np.maximum(width, .0002) - 1, 0, 1)
        geographic = flow.t[flow.anatomy.source.faces].mean(axis=1)
        station = np.searchsorted([p.level for p in self.profiles], geographic)
        station = np.minimum(station, len(self.profiles) - 1)
        area = flow.anatomy.source.area_faces
        needs_detail = np.isin(self.zones, [3, 4, 5, 6, 7])
        smooth = np.ones(13)
        regional_area = np.convolve(np.bincount(station, area, minlength=len(center)), smooth, "same")
        regional_detail = np.convolve(np.bincount(station, area * needs_detail, minlength=len(center)),
                                      smooth, "same")
        self.zone_rate = regional_detail / np.maximum(regional_area, 1e-14)

    def stations(self, count, bias, zone_gain):
        samples = self.rate + zone_gain * self.zone_rate
        travel = np.r_[0., self.travel, self.length]
        rate = np.r_[samples[0], samples, samples[-1]]
        weights = np.r_[0., np.cumsum(np.diff(travel) * (rate[:-1] + rate[1:]) / 2)]
        at = np.linspace(bias, 1 - bias, count) * weights[-1]
        x = np.interp(at, weights, travel)
        values = np.interp(x, travel, np.r_[0., [p.level for p in self.profiles], 1.])
        return [Profile(self.flow.anatomy.source, self.flow.t, k) for k in values]


def phased_sections(flow, profiles, sides, phase=0):
    # Direct contour arclength samples. At the middle section the closed AFR
    # field fixes the starting meridian, then fit both directions outward.
    n = 96
    probe = np.asarray([p.sample(n, 0)[0] for p in profiles])
    idx = np.arange(n)
    anchor = int(np.argmax([p.perimeter for p in profiles]))
    first = flow.level_ring(profiles[anchor].level, 1)[0]
    start = np.argmin(np.linalg.norm(probe[anchor] - first, axis=1))
    phases = np.zeros(len(probe))
    phases[anchor] = (start + phase) / n
    for sequence in (range(anchor + 1, len(probe)), range(anchor - 1, -1, -1)):
        before = anchor
        for i in sequence:
            target = profiles[before].sample(n, phases[before])[0]
            old = target - target.mean(axis=0)
            cur = probe[i] - probe[i].mean(axis=0)
            scores = np.square(cur[(idx[:, None] + idx) % n] - old).sum(axis=(1, 2))
            k = int(np.argmin(scores))
            # Subsample phase by quadratic interpolation of the correlation.
            a, b, c = scores[(k - 1) % n], scores[k], scores[(k + 1) % n]
            shift = .5 * (a - c) / max(a + c - 2 * b, 1e-16)
            phases[i] = (k + np.clip(shift, -.5, .5)) / n
            before = i
    return [p.sample(count, f)[0] for p, count, f in zip(profiles, sides, phases)]


def topology_strips(poles, rings):
    count = [len(p) for p in rings]
    breaks = np.r_[1, 1 + np.cumsum(count)]
    rows = [np.arange(a, b) for a, b in zip(breaks, breaks[1:])]
    points = np.vstack((poles[:1], *rings, poles[1:]))
    quad, tri = [], []
    for a, b in zip(rows, rows[1:]):
        if len(a) == len(b):
            quad.extend(np.column_stack((a, np.roll(a, -1), np.roll(b, -1), b)))
        else:
            stitch_rows(points, a, b, quad, tri)
    # A two-sector quadrilateral reaches the polar vertex while preserving
    # the radial tessellation diagonal from the pole to the middle vertex.
    end = len(points) - 1
    for upper, ids, pole in ((False, rows[0], 0), (True, rows[-1], end)):
        for i in range(0, len(ids) - 1, 2):
            a, b, c = ids[i], ids[i + 1], ids[(i + 2) % len(ids)]
            quad.append([pole, a, b, c] if upper else [pole, c, b, a])
        if len(ids) % 2:
            a, b = ids[-1], ids[0]
            tri.append([pole, a, b] if upper else [pole, b, a])
    array = lambda sequence, arity: np.asarray(sequence, dtype="<u4").reshape(-1, arity)
    return (points, array(quad, 4), array(tri, 3)), rows


def stitch_rows(points, left, right, quads, tris):
    """Monotone, seam-preserving minimum-distortion row transition."""
    m, n = len(left), len(right)
    cost = np.full((m + 1, n + 1), np.inf)
    cost[0, 0] = 0
    paths = {}
    for i in range(m + 1):
        middle = round(i * n / m)
        for j in range(max(0, middle - 3), min(n, middle + 3) + 1):
            if not np.isfinite(cost[i, j]):
                continue
            a, b = left[i % m], right[j % n]
            for da, db in ((1, 1), (1, 0), (0, 1)):
                ia, jb = i + da, j + db
                if ia > m or jb > n:
                    continue
                face = [a]
                if da:
                    face.append(left[ia % m])
                if db:
                    face.append(right[jb % n])
                face.append(b)
                vertices = points[face]
                lengths = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
                ratio = lengths.max() / max(lengths.min(), 1e-10)
                penalty = .32 * np.log(ratio) + 1.8 * abs(ia / m - jb / n) + .58 * (da != db)
                if cost[i, j] + penalty < cost[ia, jb]:
                    cost[ia, jb] = cost[i, j] + penalty
                    paths[ia, jb] = i, j, face
    end = m, n
    while end != (0, 0):
        i, j, face = paths[end]
        (quads if len(face) == 4 else tris).append(face)
        end = i, j


def grid(bands, longitudinal, transverse, variable=False, phase=0, bias=.015, zone_gain=0.):
    profiles = bands.stations(longitudinal, bias, zone_gain)
    perimeters = np.asarray([p.perimeter for p in profiles])
    sides = np.full(longitudinal, transverse)
    if variable:
        target = transverse * np.clip((perimeters / np.median(perimeters))**.45, .55, 1.6)
        sides = np.clip(np.round(target / 2).astype(int) * 2, 6, 48)
        for i in range(1, len(sides)):
            sides[i] = np.clip(sides[i], sides[i - 1] - 4, sides[i - 1] + 4)
    rings = phased_sections(bands.flow, profiles, sides, phase)
    return (*topology_strips(bands.flow.poles, rings), profiles)


def normal_agreement(source, points, faces):
    p = points[faces]
    center = p.mean(axis=1)
    _, _, ref = nearest(source, center)
    n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    return (n * source.face_normals[ref]).sum(axis=1)


def repair_diagonals(source, packed):
    p, q, t = packed
    before = np.column_stack([normal_agreement(source, p, q[:, order])
                             for order in ([0, 1, 2], [0, 2, 3])]).min(axis=1)
    ids = np.flatnonzero(before < -.1)
    if not len(ids):
        return packed, 0
    alternate = np.roll(q[ids], -1, axis=1)
    after = np.column_stack([normal_agreement(source, p, alternate[:, order])
                            for order in ([0, 1, 2], [0, 2, 3])]).min(axis=1)
    better = after > before[ids]
    q = q.copy()
    q[ids[better]] = alternate[better]
    return (p, q, t), int(np.count_nonzero(better))


def refine_local(anatomy, packed, feature_limit, maximum=18):
    p, q, t = packed
    polygons = [*q, *t]
    surface = mesh_at(*packed)
    target = np.vstack((anatomy.features, anatomy.samples))
    _, distance, face = nearest(surface, target)
    owner = np.where(face < 2 * len(q), face % max(len(q), 1), face - len(q))
    priority = np.argsort(-distance, kind="stable")
    marked = {}
    for i in priority:
        if distance[i] <= feature_limit:
            break
        polygon = owner[i]
        if polygon not in marked:
            marked[polygon] = target[i]
        if len(marked) == maximum:
            break
    if not marked:
        return packed, 0, len(t)
    boundaries = [[tuple(sorted((a, b))) for a, b in zip(face, np.roll(face, -1))] for face in polygons]
    edges = sorted({e for polygon in marked for e in boundaries[polygon]})
    a, b = np.asarray(edges).T
    midpoints = nearest(anatomy.source, (p[a] + p[b]) * .5)[0]
    mids = {edge: len(p) + i for i, edge in enumerate(edges)}
    resulting_points = list(midpoints)
    quads, tris = [], []
    kept_tris = 0
    for i, (face, perimeter) in enumerate(zip(polygons, boundaries)):
        if all(edge not in mids for edge in perimeter):
            (quads if len(face) == 4 else tris).append(face)
            kept_tris += len(face) == 3
            continue
        center = len(p) + len(resulting_points)
        axis = p[face].mean(axis=0)
        if i in marked:
            detail = marked[i]
            # Bias the center toward the failing anatomical sample while
            # retaining a well-centered fan. Geometry gates compare all faces.
            axis = .55 * axis + .45 * detail
        resulting_points.append(nearest(anatomy.source, axis[None])[0][0])
        ring = []
        for vertex, edge in zip(face, perimeter):
            ring.append(vertex)
            if edge in mids:
                ring.append(mids[edge])
        # A shifted pairing can put one marked corner into both radial sides.
        # Regular refined cells start on an edge midpoint.
        if i in marked:
            ring = ring[1:] + ring[:1]
        for j in range(0, len(ring) - 1, 2):
            quads.append([center, ring[j], ring[j + 1], ring[(j + 2) % len(ring)]])
        if len(ring) % 2:
            tris.append([center, ring[-1], ring[0]])
    return (np.vstack((p, resulting_points)), np.asarray(quads, dtype="<u4").reshape(-1, 4),
            np.asarray(tris, dtype="<u4").reshape(-1, 3)), len(marked), kept_tris


def quad_edges(packed):
    edges = [np.column_stack((face.ravel(), np.roll(face, -1, axis=1).ravel())) for face in packed[1:]]
    return np.unique(np.sort(np.vstack(edges), axis=1), axis=0)


def surface_zones(bands, packed):
    p, q, t = packed
    centers = np.vstack((p[q].mean(axis=1), p[t].mean(axis=1)))
    faces = nearest(bands.flow.anatomy.source, centers)[2]
    return bands.zones[faces]


def row_quality(flow, packed):
    p = packed[0]
    a, b = quad_edges(packed).T
    index = flow.field_index.query(p)[1]
    normals = flow.anatomy.source.face_normals[nearest(flow.anatomy.source, p)[2]]
    axes = flow.tangent[index], flow.transverse[index]
    adjacent = [[] for _ in p]
    for i, j in zip(a, b):
        adjacent[i].append(j)
        adjacent[j].append(i)
    sample = np.zeros((2, len(p)))
    hits = np.zeros((2, len(p)), dtype=bool)
    row_direction = np.zeros((2, len(p), 3))
    for i, neighbors in enumerate(adjacent):
        d = unit(p[neighbors] - p[i])
        planar = unit(d - (d @ normals[i])[:, None] * normals[i])
        for axis, ref in enumerate(axes):
            scores = planar @ ref[i]
            take = np.argmax(scores), np.argmin(scores)
            if scores[take[0]] > .60 and scores[take[1]] < -.60:
                # Plane-projected angles remove curvature forced by the atlas.
                value = np.degrees(np.arccos(np.clip(-planar[take[0]] @ planar[take[1]], -1, 1)))
                sample[axis, i] = value
                hits[axis, i] = True
                row_direction[axis, i] = unit(planar[take[0]] - planar[take[1]])
    agreement = []
    for axis in range(2):
        use = hits[axis, a] & hits[axis, b]
        if np.any(use):
            agreement.append(float(np.mean(np.abs(
                (row_direction[axis, a[use]] * row_direction[axis, b[use]]).sum(axis=1)))))
    lengths = np.linalg.norm(p[b] - p[a], axis=1)
    excess = sample[hits]
    return dict(longitudinal_p95_deg=float(np.quantile(sample[0, hits[0]], .95)),
                transverse_p95_deg=float(np.quantile(sample[1, hits[1]], .95)),
                excess_bend_deg2=float(np.mean(excess**2)),
                row_alignment=float(np.mean(agreement)),
                edge_cv=float(lengths.std() / lengths.mean()),
                row_samples_longitudinal=int(hits[0].sum()), row_samples_transverse=int(hits[1].sum())), (
                    np.divide(sample.sum(axis=0), hits.sum(axis=0), out=np.zeros(len(p)),
                              where=hits.sum(axis=0) > 0))


def report_metrics(bands, packed, seconds):
    flow = bands.flow
    record = diagnosis(flow.anatomy, packed, seconds)
    zones = surface_zones(bands, packed)
    qc = len(packed[1])
    record.update(edges=len(quad_edges(packed)), polygons=qc + len(packed[2]),
                  area_change=float(record["area_m2"] / flow.anatomy.source.area - 1),
                  endings=end_errors(flow, mesh_at(*packed)),
                  zones={name: dict(quads=int(np.count_nonzero(zones[:qc] == i)),
                                    triangles=int(np.count_nonzero(zones[qc:] == i)))
                         for i, name in enumerate(ZONE_NAMES)})
    for zone in record["zones"].values():
        count = zone["quads"] + zone["triangles"]
        zone["quad_fraction"] = zone["quads"] / count if count else None
    quality, smoothness = row_quality(flow, packed)
    ratios = polygon_ratios(*packed)
    record.update(ratio_max=float(ratios.max()), ratio_p99=float(np.quantile(ratios, .99)))
    record.update(flow_metrics(flow, packed), **quality)
    return record, zones, smoothness


def acceptable(anatomy, stats, base):
    return (all(stats[key] == value for key, value in anatomy.topology.items())
            and stats["self_intersections"] == 0 and stats["opposing_normals"] == 0
            and stats["p95_mm"] <= base["p95_mm"] + .025
            and stats["max_sample_mm"] <= base["max_sample_mm"] + .52
            and stats["feature_max_mm"] <= base["feature_max_mm"] + .35
            and abs(stats["volume_change"]) <= .045
            and stats["thickness_p90"] <= max(base["thickness_p90"] * 1.25, .026)
            and stats["thickness_missing"] <= base["thickness_missing"] + 2
            and stats["ratio_p95"] <= max(5.5, base["ratio_p95"])
            and stats["ratio_p99"] <= max(10., base["ratio_p99"])
            and stats["ratio_max"] <= max(31., base["ratio_max"])
            and all(a["p95_mm"] <= b["p95_mm"] + .19 for a, b in zip(stats["endings"], base["endings"])))


def lattice_neighbors(points, rows):
    around = []
    along = []
    for i, row in enumerate(rows):
        around.extend(np.column_stack((row, np.roll(row, -1))))
        if i:
            previous = rows[i - 1]
            if len(previous) == len(row):
                along.extend(np.column_stack((previous, row)))
            else:
                # Preserve the section seam and choose nearest angular slots.
                pos = (np.arange(len(row)) / len(row) * len(previous) + .5).astype(int) % len(previous)
                along.extend(np.column_stack((previous[pos], row)))
    return np.asarray(around), np.asarray(along)


def relax_rows(flow, packed, chains, poles, direction=None, mask=None, strength=.30):
    points, quads, tris = packed
    moved = points.copy()
    _, _, ref = nearest(flow.anatomy.source, points)
    normals = flow.anatomy.source.face_normals[ref]
    for weights in (strength * .65, strength):
        updates = np.zeros_like(moved)
        for axis, (scale, edges) in enumerate(zip((.35, .65), chains)):
            a, b = edges.T
            d = moved[b] - moved[a]
            if direction is not None and axis == 1:
                preferred = direction((moved[a] + moved[b]) / 2)
                d -= .7 * (d * preferred).sum(axis=1)[:, None] * preferred
            delta = np.zeros_like(moved)
            np.add.at(delta, a, d)
            np.add.at(delta, b, -d)
            degree = np.bincount(edges.ravel(), minlength=len(moved))
            updates += scale * delta / np.maximum(degree[:, None], 1)
        updates -= (updates * normals).sum(axis=1)[:, None] * normals
        if mask is not None:
            updates[~mask] = 0.
        proposed = moved + weights * updates
        on, distance, face = nearest(flow.anatomy.source, proposed)
        same = (normals * flow.anatomy.source.face_normals[face]).sum(axis=1) > .65
        take = same & (distance < .5 * flow.anatomy.tolerance)
        if mask is not None:
            take &= mask
        take[list(poles)] = False
        moved[take] = on[take]
    return moved, quads, tris


class SurfaceDirections:
    """Conflict detection and bounded axial diffusion on atlas edges."""

    def __init__(self, flow):
        self.source = flow.anatomy.source
        self.a, self.b = self.source.edges_unique.T
        p = self.source.vertices
        self.normals = self.source.vertex_normals
        axes = flow.direction(p)
        self.field = unit(axes - (axes * self.normals).sum(axis=1)[:, None] * self.normals)
        alignment = (self.normals[self.a] * self.normals[self.b]).sum(axis=1)
        # A true ridge reduces coupling. Resistance is measured before the
        # correction, so repeatedly smoothing cannot increase propagation.
        cost = flow.energy_map.ravel()[flow.field_index.query(p)[1]]
        self.weight = np.clip((alignment + .5) / 1.5, 0., 1.)**3
        self.weight /= (1 + 4 * (cost[self.a] + cost[self.b]))
        self.weight /= np.maximum(self.source.edges_unique_length, 1e-7)
        self.tested = alignment > .65

    @staticmethod
    def transport(u, normal, target):
        axis = np.cross(normal, target)
        cosine = (normal * target).sum(axis=1)
        moved = u + np.cross(axis, u) + np.cross(axis, np.cross(axis, u)) / np.maximum(
            1 + cosine[:, None], .04)
        return unit(moved - (moved * target).sum(axis=1)[:, None] * target)

    def neighbors(self, field):
        a, b = self.a, self.b
        na, nb = self.normals[a], self.normals[b]
        return self.transport(field[a], na, nb), self.transport(field[b], nb, na)

    def detect(self, field):
        a, b = self.a, self.b
        _, to_a = self.neighbors(field)
        # Opposite oriented vectors describe the same edge direction.
        agreement = np.abs((field[a] * to_a).sum(axis=1))
        flags = self.tested & (agreement < np.cos(np.radians(49.)))
        return flags

    def expand(self, mask):
        a, b = self.a, self.b
        expansion = mask.copy()
        expansion[b[mask[a]]] = True
        expansion[a[mask[b]]] = True
        return expansion

    def vertices(self, flags):
        mask = np.zeros(len(self.field), dtype=bool)
        mask[self.a[flags]] = True
        mask[self.b[flags]] = True
        return mask

    def smooth(self, field, domain, blend):
        a, b = self.a, self.b
        to_b, to_a = self.neighbors(field)
        for target, edge_field in ((a, to_a), (b, to_b)):
            edge_field *= np.where((edge_field * field[target]).sum(axis=1) < 0, -1., 1.)[:, None]
        summed = np.zeros_like(field)
        np.add.at(summed, a, to_a * self.weight[:, None])
        np.add.at(summed, b, to_b * self.weight[:, None])
        out = field.copy()
        out[domain] = unit((1 - blend) * field[domain] + blend * unit(summed[domain]))
        return out

    def resolve(self):
        field = self.field
        flags = self.detect(field)
        initial = self.vertices(flags)
        touched = np.zeros(len(initial), dtype=bool)
        baseline = int(flags.sum())
        record = dict(conflicts=baseline, local_remaining=baseline, remaining=baseline,
                      activations=0, iterations=0, expanded_to_pct=0., convergence=[], stop="resolved")
        if baseline == 0:
            return field, initial, touched, record
        local = self.smooth(field, self.expand(initial), .36)
        local_flags = self.detect(local)
        if local_flags.sum() <= flags.sum():
            field, flags = local, local_flags
        record["local_remaining"] = int(flags.sum())
        stalls = 0
        for radius in (1, 2, 4, 8, None):
            if not flags.any():
                break
            previous = int(flags.sum())
            region = self.vertices(flags)
            if radius is None:
                region[:] = True
            else:
                for _ in range(radius):
                    region = self.expand(region)
            record["activations"] += 1
            touched |= region
            current = field
            for _ in range(5):
                current = self.smooth(current, region, .47)
                candidate = self.detect(current)
                record["iterations"] += 1
                if candidate.sum() < flags.sum():
                    field, flags = current, candidate
                if not flags.any():
                    break
            record["convergence"].append(int(flags.sum()))
            stalls = stalls + 1 if flags.sum() == previous else 0
            if stalls >= 2:
                record["stop"] = "two expansions without further reduction"
                break
        if flags.any() and record["stop"] == "resolved":
            record["stop"] = "iteration budget"
        record.update(remaining=int(flags.sum()), expanded_to_pct=float(touched.mean() * 100))
        return field, initial, touched, record

    def sample(self, points, field):
        ids = nearest(self.source, points)[2]
        values = field[self.source.faces[ids]].copy()
        values *= np.where((values * values[:, :1]).sum(axis=2) < 0, -1., 1.)[:, :, None]
        return unit(values.mean(axis=1))


def load_case(assets, raw, case):
    index = json.loads((assets / "bone_lab_v2/source-index.json").read_text(encoding="utf-8-sig"))
    _, label = CASES[case]
    source = read_component(raw / (label + ".obj"), index["parts"][label]["sha256"])
    _, offset, _ = read_atlas_part(assets, case)
    origin, frame, _ = surface_frame(source)
    local = lambda p: np.round((p - origin) @ frame, 10)
    ans = Anatomy(trimesh.Trimesh(local(source.vertices), source.faces, process=False))
    compare = []
    for i, folder in [(4, "bone_lab_afr"), (5, "bone_lab_afr_v2")]:
        p, q, t = unpack(assets / folder / f"{case}-{i}.kafmesh")
        compare.append((local(p + offset), q, t))
    return source, ans, compare, offset, origin, frame


def choose_lattice(bands, base, quantize):
    a = bands.flow.anatomy
    plans = [(46, 22, .009), (55, 22, .009), (60, 24, .009), (66, 26, .006),
             (65, 28, .009), (70, 28, .006), (75, 30, .009), (85, 34, .010),
             (80, 38, .012), (90, 36, .009), (95, 40, .012), (110, 42, .014)]
    rejected = []
    for longitudinal, transverse, bias in plans:
        # Try geometry-sized transitions before adding a full new set of
        # longitudinal tracks. A fixed count can be the safer local solution.
        for varying, gain in ((True, .18), (False, .18), (False, .10), (False, .055)):
            packed, rows, profiles = grid(bands, longitudinal, transverse, varying, bias=bias,
                                          zone_gain=gain)
            packed = (quantize(packed[0]), *packed[1:])
            packed, flips = repair_diagonals(a.source, packed)
            result = report_metrics(bands, packed, None)[0]
            refined = 0
            retained = len(packed[2])
            if (not acceptable(a, result, base) and result["self_intersections"] == 0
                    and result["opposing_normals"] <= 1
                    and result["p95_mm"] <= base["p95_mm"] + .033):
                old = packed
                trial, changed, remaining = refine_local(a, old, (base["feature_max_mm"] + .20) / 1000)
                trial, local_flips = repair_diagonals(a.source, (quantize(trial[0]), *trial[1:]))
                updated = report_metrics(bands, trial, None)[0]
                if acceptable(a, updated, base):
                    packed, result = trial, updated
                    refined, retained = changed, remaining
                    flips += local_flips
            if acceptable(a, result, base):
                return packed, rows, dict(sections=longitudinal, nominal_sides=transverse,
                                          min_sides=min(map(len, rows)), max_sides=max(map(len, rows)),
                                          varying=varying, zone_gain=gain, diagonal_changes=flips,
                                          trials=len(rejected)+1, refined_cells=refined,
                                          row_transition_triangles=retained,
                                          refinement_transition_triangles=len(packed[2])-retained)
            rejected.append([longitudinal, transverse, varying, gain, {k: result[k] for k in (
                "p95_mm", "max_sample_mm", "feature_max_mm", "volume_change", "ratio_p95",
                "ratio_p99", "ratio_max", "self_intersections", "opposing_normals", "endings")}])
    raise ValueError(f"No valid direct-quad lattice. Final trials {rejected[-6:]}")


def try_relax(bands, original, original_stats, chains, poles, base, quantize, direction=None, mask=None):
    anatomy = bands.flow.anatomy
    for strength in (.28, .14, .065):
        trial = relax_rows(bands.flow, original, chains, poles, direction=direction, mask=mask, strength=strength)
        trial, flips = repair_diagonals(anatomy.source, (quantize(trial[0]), *trial[1:]))
        stats = report_metrics(bands, trial, None)[0]
        if (acceptable(anatomy, stats, base)
                and stats["p95_mm"] <= original_stats["p95_mm"] + .015
                and stats["excess_bend_deg2"] < original_stats["excess_bend_deg2"] * .999):
            return trial, True, strength, flips
    return original, False, 0., 0


def working_set_mib():
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        *[(f"counter{i}", ctypes.c_size_t) for i in range(8)]]
        counts = Counters()
        counts.cb = ctypes.sizeof(counts)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not get_memory(get_process(), ctypes.byref(counts), counts.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counts.counter0 / 2**20
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def mirror_transfer(points, source_normals, axes, target, tolerance):
    reflection = np.array([-1., 1., 1.])
    mirrored = points * reflection
    expected_normal = source_normals * reflection
    closest, distance, face = nearest(target, mirrored)
    normal = target.face_normals[face]
    compatible = (distance <= tolerance) & ((normal * expected_normal).sum(axis=1) > .65)
    field = axes * reflection
    # Project matched points and directions into the local target tangent.
    # Mismatched samples retain a mask for a separate, local field solve.
    projected = unit(field - (field * normal).sum(axis=1)[:, None] * normal)
    return closest, projected, compatible, distance


def mirror_check(flow, origin, frame):
    src = flow.anatomy.source
    reflection = [-1., 1., 1.]
    target = trimesh.Trimesh((src.vertices @ frame.T + origin) * reflection,
                             src.faces[:, ::-1], process=False)
    points = flow.profile_geometry.reshape(-1, 3)
    normal = src.face_normals[nearest(src, points)[2]]
    _, direction, compatible, distance = mirror_transfer(points @ frame.T + origin, normal @ frame.T,
                                                         flow.tangent @ frame.T, target,
                                                         flow.anatomy.tolerance)
    return dict(p95_mm=float(np.quantile(distance, .95) * 1000),
                compatible_samples=int(compatible.sum()), remaining_for_local_solve=int((~compatible).sum()),
                finite_field=bool(np.all(np.isfinite(direction[compatible]))))


def run_case(assets, raw, case, output, through):
    start = perf_counter()
    source, anatomy, controls, offset, origin, frame = load_case(assets, raw, case)
    flow = Flow(anatomy)
    if flow.conflicts or flow.guide_max_mm > .0005:
        raise ValueError("Reference closed field is invalid")
    bands = Bands(flow)
    analysis_seconds = perf_counter() - start
    control_records = [report_metrics(bands, p, None)[0] for p in controls]
    base = control_records[1]
    to_asset = lambda p: (p @ frame.T + origin - offset).astype("<f4")
    quantize = lambda p: (to_asset(p).astype(float) + offset - origin) @ frame
    stages = {}

    def save_stage(stage, candidate, seconds, **decision):
        points, quads, tris = candidate
        status, zones, smoothness = report_metrics(bands, candidate, seconds)
        stages[stage] = dict(stats=status, decision=decision, peak_working_set_mib=working_set_mib())
        filename = f"{case}-{stage}.kafmesh"
        pack(output, filename, to_asset(points), nearest(anatomy.source, points)[1],
             quads.astype("<u4"), tris.astype("<u4"))
        print(case, stage, status["polygons"], round(status["p95_mm"], 4),
              round(status["longitudinal_p95_deg"], 2), decision, flush=True)
        return status, zones, smoothness

    start = perf_counter()
    packed, rows, decision = choose_lattice(bands, base, quantize)
    stats, _, _ = save_stage("A", packed, analysis_seconds + perf_counter() - start, **decision)
    if through == "A":
        return dict(stages=stages)
    chains = lattice_neighbors(packed[0], rows)
    poles = (0, int(rows[-1][-1]) + 1)
    start = perf_counter()
    packed, accepted, strength, flips = try_relax(bands, packed, stats, chains, poles, base, quantize)
    stats, _, _ = save_stage("B", packed, perf_counter() - start,
                             accepted=accepted, strength=strength, diagonal_changes=flips)
    if through == "B":
        return dict(stages=stages)
    start = perf_counter()
    directions = SurfaceDirections(flow)
    field, conflict, diffused, diffusion = directions.resolve()
    active_faces = np.any(diffused[anatomy.source.faces], axis=1)
    active = active_faces[nearest(anatomy.source, packed[0])[2]]
    accepted = False
    if np.any(active):
        direction = lambda p: directions.sample(p, field)
        packed, accepted, strength, flips = try_relax(bands, packed, stats, chains, poles, base, quantize,
                                                      direction, active)
    fallback = None
    if diffusion["remaining"] or (diffusion["activations"] and not accepted):
        fallback = "validated local correction; preserve other bands" if accepted else "guarded B lattice"
    stats, _, _ = save_stage("C", packed, perf_counter() - start, **diffusion,
                             accepted_lattice_update=accepted, fallback=fallback)
    if through == "C":
        return dict(stages=stages)
    start = perf_counter()
    stats, zones, smoothness = save_stage("D", packed, 0., validation="same surface and topology gates")
    final_topology = {k: stats[k] for k in anatomy.topology}
    if not (acceptable(anatomy, stats, base) and anatomy.accepts(mesh_at(*packed), final_topology, stats)):
        raise ValueError("Final quad-first mesh failed the original safety gates")
    points, quads, tris = packed
    filename = f"{case}-6.kafmesh"
    local = to_asset(points)
    delta = nearest(source, local.astype(float) + offset)[1]
    pack(output, filename, local, delta, quads.astype("<u4"), tris.astype("<u4"))
    if not all(np.array_equal(a, b) for a, b in zip(unpack(output / filename), (local, quads, tris))):
        raise ValueError("Binary round-trip changed the lattice")
    p, q, t = packed
    centers = np.vstack((p[q].mean(axis=1), p[t].mean(axis=1)))
    faces = anatomy.source.faces[nearest(anatomy.source, centers)[2]]
    edges = {tuple(edge) for edge in quad_edges(packed)}
    along, around = [[edge.tolist() for edge in chain if tuple(sorted(edge)) in edges] for chain in chains[::-1]]
    diagnostics = dict(zones=zones.tolist(), conflicts=np.any(conflict[faces], axis=1).tolist(),
                       remaining=np.any(directions.vertices(directions.detect(field))[faces], axis=1).tolist(),
                       diffusion=np.any(diffused[faces], axis=1).tolist(),
                       smoothness=np.round(smoothness, 5).tolist(),
                       along=along[::max(1, len(along) // 420)],
                       around=around[::max(1, len(around) // 420)])
    guides = serialize_guides(flow, origin, frame, offset, points)
    stats["seconds"] = perf_counter() - start
    total = sum(v["stats"]["seconds"] for v in stages.values())
    final = dict(stats, seconds=total, source_components=1)
    archive = json.loads((assets / "bone_lab_afr_v2/experiment.json").read_text(encoding="utf-8"))[case]
    previous = archive["levels"]
    for i, record in zip((4, 5), control_records):
        record["seconds"] = previous[i]["seconds"]
    return dict(stages=stages, offset=offset.tolist(), levels=[*previous, final],
                guides=guides, diagnostics=diagnostics, analysis_seconds=analysis_seconds,
                comparison=[*control_records, final], mirror=mirror_check(flow, origin, frame),
                guide_intersections=flow.conflicts, triangle_reason_counts={
                    k: decision[k] for k in ("row_transition_triangles", "refinement_transition_triangles")
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--through", choices="ABCD", default="D")
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    args.output.mkdir()
    report = {}
    errors = []
    for case in args.case or CASES:
        try:
            report[case] = run_case(args.assets, args.source, case, args.output, args.through)
        except ValueError as error:
            print(case, str(error), flush=True)
            report[case] = dict(error=str(error))
            errors.append(case)
    (args.output / "experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8", newline="\n")
    if errors:
        raise SystemExit(f"No V3 asset for: {', '.join(errors)}")


if __name__ == "__main__":
    main()
