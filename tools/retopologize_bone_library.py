"""Build a guarded, editable fourth mesh variant from a prepared BodyParts3D atlas."""

import argparse
import json
import struct
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh
import fast_simplification as qem
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from prepare_bone_library import BONES, merge_quads, pack, read_component, simplify


EMPTY_QUADS = np.empty((0, 4), dtype="<u4")
EMPTY_TRIS = np.empty((0, 3), dtype="<u4")


def mesh_at(points, quads, triangles):
    # Keep the same diagonal used by KAF's renderer.
    faces = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], triangles))
    return trimesh.Trimesh(points, faces, process=False)


def unpack(path):
    data = path.read_bytes()
    magic, n, q, t = struct.unpack_from("<8sIII", data)
    if magic != b"KAFLOD2\0" or len(data) != 20 + 16 * n + 16 * q + 12 * t:
        raise ValueError(f"Invalid atlas mesh: {path}")
    p = np.frombuffer(data, "<f4", 3 * n, 20).reshape(-1, 3).astype(float)
    qf = np.frombuffer(data, "<u4", 4 * q, 20 + 16 * n).reshape(-1, 4)
    tf = np.frombuffer(data, "<u4", 3 * t, 20 + 16 * (n + q)).reshape(-1, 3)
    return p, qf, tf


def nearest(mesh, points):
    """Closest triangle without the normal tie-break from the previous LOD tool."""
    if "nearest_mm" not in mesh.metadata:
        mesh.metadata["nearest_mm"] = trimesh.Trimesh(mesh.vertices * 1000, mesh.faces, process=False)
    scaled = mesh.metadata["nearest_mm"]
    triangles = scaled.triangles
    locations, distances, faces = [], [], []
    for query in np.array_split(points * 1000, max(1, (len(points) + 399) // 400)):
        candidates = trimesh.proximity.nearby_faces(scaled, query)
        ids = np.concatenate(candidates)
        counts = [len(c) for c in candidates]
        repeated = np.repeat(query, counts, axis=0)
        closest = trimesh.triangles.closest_point(triangles[ids], repeated)
        distance = np.linalg.norm(closest - repeated, axis=1)
        offsets = np.r_[0, np.cumsum(counts)]
        best = [start + np.argmin(distance[start:end]) for start, end in zip(offsets, offsets[1:])]
        locations.append(closest[best])
        distances.append(distance[best])
        faces.append(ids[best])
    return np.concatenate(locations) / 1000, np.concatenate(distances) / 1000, np.concatenate(faces)


def edge_data(mesh):
    edges = mesh.edges_unique
    counts = np.bincount(mesh.edges_unique_inverse, minlength=len(edges))
    return edges, counts


def topology(mesh):
    edges, counts = edge_data(mesh)
    size = len(mesh.vertices)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(size, size))
    shells = connected_components(graph, directed=False, return_labels=False)
    return dict(shells=int(shells), euler=int(mesh.euler_number),
                boundary=int(np.count_nonzero(counts == 1)),
                nonmanifold=int(np.count_nonzero(counts > 2)),
                winding=bool(mesh.is_winding_consistent),
                degenerate=int(np.count_nonzero(mesh.area_faces <= 1e-14)))


def intersections(mesh):
    """Count intersecting non-incident triangle pairs, including coplanar overlap."""
    triangles = mesh.triangles
    vertices = mesh.faces
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    tree = mesh.triangles_tree
    count = 0
    affected = set()
    for start in range(0, len(lo), 256):
        ids = np.arange(start, min(start + 256, len(lo)))
        other, sizes = tree.intersection_v(lo[ids], hi[ids])
        first = np.repeat(ids, sizes.astype(int))
        keep = first < other
        first, other = first[keep], other[keep]
        keep = ~(vertices[first, :, None] == vertices[other, None, :]).any(axis=(1, 2))
        first, other = first[keep], other[keep]
        a = triangles[first]
        b = triangles[other] - a[:, :1]
        a = a - a[:, :1]
        ea = np.roll(a, -1, axis=1) - a
        eb = np.roll(b, -1, axis=1) - b
        na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
        axes = np.concatenate((na[:, None], nb[:, None],
                               np.cross(ea[:, :, None], eb[:, None]).reshape(-1, 9, 3),
                               np.cross(na[:, None], ea), np.cross(nb[:, None], eb)), axis=1)
        p = a @ axes.transpose(0, 2, 1)
        q = b @ axes.transpose(0, 2, 1)
        epsilon = 1e-9 * np.linalg.norm(axes, axis=2)
        hit = ~((p.max(axis=1) < q.min(axis=1) - epsilon) |
                (q.max(axis=1) < p.min(axis=1) - epsilon)).any(axis=1)
        count += int(np.count_nonzero(hit))
        affected.update(first[hit].tolist())
        affected.update(other[hit].tolist())
    return count, sorted(affected)


class Anatomy:
    """Per atlas element. All geometry and distances are in metres."""

    def __init__(self, source):
        self.source = source
        self.topology = topology(source)
        centered = source.vertices - source.center_mass
        _, axes = np.linalg.eigh(centered.T @ centered)
        self.axis = axes[:, -1]
        self.length = float(np.ptp(centered @ self.axis))
        self.span = float(np.sqrt(source.area))
        adj = source.face_adjacency
        bend = np.zeros(len(source.faces))
        np.maximum.at(bend, adj.ravel(), np.repeat(source.face_adjacency_angles, 2))
        self.bend = bend
        # Curved ridges, depressions and the transitions around the extrema
        # of the long axis receive extra sample coverage.
        axial = (source.triangles_center - source.center_mass) @ self.axis
        end = np.abs((axial - (axial.max() + axial.min()) / 2) / self.length)
        important = np.flatnonzero((bend >= max(.12, np.quantile(bend, .8))) | (end > .41))
        rng = np.random.default_rng(1162)
        self.features = source.triangles_center[rng.choice(
            important, min(160, len(important)), replace=False)]
        count = int(np.clip(np.sqrt(len(source.faces)) * 9, 280, 1300))
        self.samples, self.sample_faces = trimesh.sample.sample_surface(source, count, seed=207)
        self.thickness_points = self.samples[::max(1, count // 80)]
        self.thickness_normals = source.face_normals[self.sample_faces[::max(1, count // 80)]]
        self.thickness = self.depth(source)
        depths = self.thickness[np.isfinite(self.thickness)]
        self.thin = float(np.quantile(depths, .20)) if len(depths) else self.span
        self.tolerance = float(np.clip(min(.022 * self.span, .24 * self.thin), .00018, .00115))

    def depth(self, mesh):
        # Rays start outside the source and end at the first outward-facing
        # crossing on the opposite wall. Pair analysis never crosses atlas parts.
        outside = .003
        normals = self.thickness_normals
        start = self.thickness_points + outside * normals
        points, rays, faces = mesh.ray.intersects_location(start, -normals, multiple_hits=True)
        depth = np.full(len(start), np.inf)
        valid = np.einsum("ij,ij->i", mesh.face_normals[faces], normals[rays]) < -.15
        d = np.einsum("ij,ij->i", start[rays] - points, normals[rays])
        np.minimum.at(depth, rays[valid], d[valid])
        return depth - outside

    def geometric(self, mesh):
        reverse, _ = trimesh.sample.sample_surface(mesh, len(self.samples), seed=208)
        a = nearest(mesh, self.samples)[1]
        b = nearest(self.source, reverse)[1]
        error = np.r_[a, b]
        feature = nearest(mesh, self.features)[1]
        positive = np.isfinite(self.thickness) & (self.thickness > 5e-5)
        thickness = self.depth(mesh)[positive]
        reference = self.thickness[positive]
        paired = np.isfinite(thickness) & (thickness > 0)
        relative = np.abs(thickness[paired] / reference[paired] - 1)
        volume = (float(mesh.volume / self.source.volume - 1)
                  if self.source.is_watertight and mesh.is_watertight else None)
        return dict(mean_mm=float(error.mean() * 1000), p95_mm=float(np.quantile(error, .95) * 1000),
                    max_sample_mm=float(error.max() * 1000), feature_max_mm=float(feature.max() * 1000),
                    thickness_p90=float(np.quantile(relative, .90)) if len(relative) else None,
                    thickness_missing=int(np.count_nonzero(~paired)), thickness_rays=len(reference),
                    volume_change=volume), error

    def accepts(self, mesh, topo, error):
        limit = self.tolerance * 1000
        return (topo == self.topology
                and error["p95_mm"] <= limit and error["max_sample_mm"] <= 2.5 * limit
                and error["feature_max_mm"] <= 1.7 * limit
                and (error["volume_change"] is None or
                     (mesh.volume > 0 and abs(error["volume_change"]) <= .045))
                and error["thickness_missing"] <= .06 * error["thickness_rays"]
                and (error["thickness_p90"] is None or error["thickness_p90"] <= .30))


def field_quads(mesh, anatomy, direction_field=None):
    """Pair triangles with weights from tangent curvature, axis and quad shape."""
    adj = mesh.face_adjacency
    normals = mesh.face_normals
    first, second = mesh.faces[adj[:, 0]], mesh.faces[adj[:, 1]]
    a, b = mesh.face_adjacency_edges.T.copy()
    u = first[(first != a[:, None]) & (first != b[:, None])]
    v = second[(second != a[:, None]) & (second != b[:, None])]
    forward = ((first == a[:, None]) & (np.roll(first, -1, axis=1) == b[:, None])).any(axis=1)
    a[forward], b[forward] = b[forward].copy(), a[forward].copy()
    quads = np.column_stack((a, u, b, v))
    points = mesh.vertices[quads]
    segments = np.roll(points, -1, axis=1) - points
    lengths = np.linalg.norm(segments, axis=2)
    dirs = segments / np.maximum(lengths[:, :, None], 1e-15)
    n1, n2 = normals[adj[:, 0]], normals[adj[:, 1]]
    normal = n1 + n2
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
    turn = np.cross(dirs, np.roll(dirs, -1, axis=1))
    convex = np.einsum("ijk,ik->ij", turn, normal).min(axis=1)
    dot = (n1 * n2).sum(axis=1)
    ratio = lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1e-15)
    skew = np.abs((dirs * np.roll(dirs, -1, axis=1)).sum(axis=2)).max(axis=1)
    # Normal gradient is transverse to a ridge. Fall back to the projected
    # long axis where the gradient is weak, with fourfold directional symmetry.
    gradient = n1 - n2
    axis = anatomy.axis - (normal @ anatomy.axis)[:, None] * normal
    tangent = np.where((dot < .993)[:, None], gradient, axis)
    if direction_field is not None:
        tangent = direction_field(points.mean(axis=1))
        tangent -= (tangent * normal).sum(axis=1)[:, None] * normal
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-15)
    alignment = np.abs(np.einsum("ijk,ik->ij", dirs, tangent))
    cross = np.abs(np.einsum("ijk,ik->ij", dirs, np.cross(normal, tangent)))
    misalignment = 1 - np.maximum(alignment, cross).mean(axis=1)
    valid = np.flatnonzero((dot > .74) & (convex > .13) & (ratio < 5))
    flow_weight = .55 if direction_field is None else 2.4
    cost = skew + .38 * np.log(ratio) + 2.5 * (1 - dot) + flow_weight * misalignment
    # Cardinality dominates locally, with stable quality tie-breaking.
    order = valid[np.argsort(cost[valid], kind="stable")]
    mates = {}
    graph = {}
    for i in order:
        f, g = map(int, adj[i])
        graph.setdefault(f, {})[g] = i
        graph.setdefault(g, {})[f] = i
        if f not in mates and g not in mates:
            mates[f], mates[g] = g, f
    # An augmenting path repairs a greedy choice by moving only one pair.
    for a in graph:
        if a in mates:
            continue
        for b in graph[a]:
            c = mates.get(b)
            if c is None:
                mates[a], mates[b] = b, a
                break
            d = next((d for d in graph[c] if d != a and d not in mates), None)
            if d is not None:
                mates[a], mates[b], mates[c], mates[d] = b, a, d, c
                break
    kept = [graph[f][g] for f, g in mates.items() if f < g]
    remaining = np.ones(len(mesh.faces), dtype=bool)
    remaining[list(mates)] = False
    return quads[sorted(kept)], mesh.faces[remaining]


def quad_split(points, quads, triangles):
    """Subdivide just enough residual triangles and sew their shared edges."""
    faces = [*quads, *triangles]
    sizes = np.asarray([len(face) for face in faces])
    boundaries = []
    incident = {}
    for i, face in enumerate(faces):
        keys = [tuple(sorted((a, b))) for a, b in zip(face, np.roll(face, -1))]
        for key in keys:
            incident.setdefault(key, []).append(i)
        boundaries.append(keys)
    counts = sizes.copy()
    marked = set()

    def totals(n, sides):
        if n == sides:
            return (int(n == 4), int(n == 3))
        return (n // 2, n % 2)

    quad_count, tri_count = len(quads), len(triangles)
    lengths = polygon_ratios(points, EMPTY_QUADS, triangles)
    for i in np.argsort(lengths, kind="stable") + len(quads):
        for key in boundaries[i]:
            if key in marked:
                continue
            marked.add(key)
            for f in incident[key]:
                q, t = totals(counts[f], sizes[f])
                counts[f] += 1
                p, s = totals(counts[f], sizes[f])
                quad_count, tri_count = quad_count + p - q, tri_count + s - t
        if quad_count >= 1.35 * tri_count:
            break
    added = [(points[a] + points[b]) / 2 for a, b in sorted(marked)]
    mids = {edge: len(points) + i for i, edge in enumerate(sorted(marked))}
    result_quads, result_tris = [], []
    for i, face in enumerate(faces):
        if counts[i] == sizes[i]:
            (result_quads if sizes[i] == 4 else result_tris).append(face)
            continue
        center = len(points) + len(added)
        added.append(points[face].mean(axis=0))
        ring = []
        for vertex, key in zip(face, boundaries[i]):
            ring.append(vertex)
            if key in mids:
                ring.append(mids[key])
        # Use the center-to-middle diagonal so collinear boundary midpoints
        # never form degenerate renderer triangles.
        ring = ring[1:] + ring[:1]
        n = len(ring)
        for j in range(0, n - 1, 2):
            result_quads.append((center, ring[j], ring[j + 1], ring[(j + 2) % n]))
        if n % 2:
            result_tris.append((center, ring[-1], ring[0]))
    return (np.vstack((points, added)), np.asarray(result_quads).reshape(-1, 4),
            np.asarray(result_tris).reshape(-1, 3))


def project(points, quads, triangles, anatomy):
    mesh = mesh_at(points, quads, triangles)
    edges, _ = edge_data(mesh)
    a, b = edges.T
    sums = np.zeros_like(points)
    np.add.at(sums, a, points[b])
    np.add.at(sums, b, points[a])
    degree = np.bincount(edges.ravel(), minlength=len(points))
    shift = sums / degree[:, None] - points
    normals = mesh.vertex_normals
    shift -= (normals * shift).sum(axis=1)[:, None] * normals
    proposed = points + .22 * shift
    closest, dist, faces = nearest(anatomy.source, proposed)
    agreement = (anatomy.source.face_normals[faces] * normals).sum(axis=1)
    # Limit displacement in thin areas and keep the original side of the bone.
    allowed = (dist < min(anatomy.tolerance * 1.5, .28 * anatomy.thin)) & (agreement > .55)
    result = np.where(allowed[:, None], closest, points)
    old = mesh.face_normals
    for _ in range(3):
        candidate = mesh_at(result, quads, triangles)
        bad = ((old * candidate.face_normals).sum(axis=1) < .35) | (candidate.area_faces <= 1e-14)
        if not np.any(bad):
            break
        local = np.unique(mesh.faces[bad])
        result[local] = (result[local] + points[local]) / 2
    return result


def build(anatomy, source_intersections, reference_budget):
    source = anatomy.source
    count = len(source.faces)
    curvature = np.average(anatomy.bend, weights=source.area_faces)
    # More edges per unit area on thin plates and in highly curved shapes.
    # The reference LOD provides a starting scale; the error gates can raise it.
    complexity = np.clip(.55 + 1.6 * curvature + .28 * np.log1p(anatomy.span / anatomy.thin),
                         .65, 2.3)
    start = max(24, int(reference_budget * .32 * complexity))
    budgets = sorted({min(count, int(start * f)) for f in (1, 1.55, 2.45, 3.8, 6, 9.5)} | {count})
    best = None
    best_count = count + 1
    for budget in budgets:
        # Pair merging can at most halve the scaffold face count. Local patches
        # increase it, so a later budget can only win while this bound holds.
        if budget // 2 >= best_count:
            break
        if budget == count:
            mesh = source
        else:
            p, t = qem.simplify(source.vertices.copy(), source.faces.astype(np.int32),
                                target_count=budget, agg=5, preserve_border=True)
            mesh = trimesh.Trimesh(p, t, process=False)
            if topology(mesh) != anatomy.topology:
                continue
        quads, tris = field_quads(mesh, anatomy)
        p = mesh.vertices
        method = "paired"
        if len(quads) <= len(tris):
            p, quads, tris = quad_split(p, quads, tris)
            method = "quad-patches"

        polygons = len(quads) + len(tris)
        if polygons >= best_count:
            continue
        base = p
        # A dense input already lies on the atlas and does not need relaxation.
        p = project(p, quads, tris, anatomy) if budget != count or method != "paired" else p
        for correction in range(3):
            candidate = mesh_at(p, quads, tris)
            topo = topology(candidate)
            if topo != anatomy.topology:
                p = base
                continue
            errors, _ = anatomy.geometric(candidate)
            if not anatomy.accepts(candidate, topo, errors):
                if correction == 0:
                    p = base
                    continue
                break
            hits, affected = intersections(candidate)
            if hits <= source_intersections:
                best = p, quads.astype("<u4"), tris.astype("<u4"), method
                best_count = polygons
                break
            if correction == 0:
                # Restore the scaffold positions around the detected crossings.
                local = np.unique(candidate.faces[affected])
                p = p.copy()
                p[local] = base[local]
            else:
                p = base

    # Exact original render triangles are a final guard against destroying anatomy.
    return best or (source.vertices, EMPTY_QUADS, source.faces.astype("<u4"), "source-fallback")


def polygon_ratios(points, quads, triangles):
    ratios = []
    for faces in (quads, triangles):
        polygon = points[faces]
        lengths = np.linalg.norm(np.roll(polygon, -1, axis=1) - polygon, axis=2)
        ratios.append(lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1e-15))
    return np.concatenate(ratios)


def metrics(anatomy, packed, seconds):
    points, quads, tris = packed
    mesh = mesh_at(points, quads, tris)
    record, deviations = anatomy.geometric(mesh)
    ratios = polygon_ratios(points, quads, tris)
    hits, _ = intersections(mesh)
    record.update(topology(mesh), vertices=len(points), quads=len(quads), triangle_faces=len(tris),
                  triangles=len(mesh.faces), quad_fraction=len(quads) / (len(quads) + len(tris)),
                  ratio_p95=float(np.quantile(ratios, .95)), ratio_median=float(np.median(ratios)),
                  self_intersections=hits, area_m2=float(mesh.area),
                  closed_components=int(mesh.is_watertight),
                  sum_closed_volume_m3=float(mesh.volume) if mesh.is_watertight else 0.0,
                  seconds=seconds)
    return record, deviations, ratios


def summarize(results):
    records, deviations, ratios = zip(*results)
    d = np.concatenate(deviations) * 1000
    r = np.concatenate(ratios)
    total = {key: sum(record[key] for record in records) for key in
             ("vertices", "quads", "triangle_faces", "triangles", "shells", "boundary", "nonmanifold",
              "degenerate", "self_intersections", "area_m2", "closed_components", "sum_closed_volume_m3")}
    timings = [record["seconds"] for record in records]
    return dict(total, source_components=len(records), winding=all(r["winding"] for r in records),
                quad_fraction=total["quads"] / (total["quads"] + total["triangle_faces"]),
                mean_mm=float(d.mean()), p95_mm=float(np.quantile(d, .95)), max_sample_mm=float(d.max()),
                ratio_p95=float(np.quantile(r, .95)), ratio_median=float(np.median(r)),
                seconds=sum(timings) if timings[0] is not None else None)


def verify_baseline(atlas, filename, parts, origin):
    offset = 0
    p, q, t = [], [], []
    for points, quads, tris in parts:
        p.append(points - origin)
        q.append(quads + offset)
        t.append(tris + offset)
        offset += len(points)
    expected = (np.concatenate(p).astype("<f4"), np.concatenate(q), np.concatenate(t))
    actual = unpack(atlas / filename)
    if not all(np.array_equal(a, b) for a, b in zip(expected, actual)):
        raise ValueError(f"Comparison baseline did not reproduce bundled geometry: {filename}")


def write_obj(output, group, parts):
    with output.open("w", encoding="utf-8") as file:
        file.write("# BodyParts3D, DBCLS, CC BY 4.0. Coordinates in metres.\n")
        offset = 1
        for label, (points, quads, tris) in zip(group, parts, strict=True):
            file.write(f"o {label}\n")
            np.savetxt(file, points, fmt="v %.9g %.9g %.9g")
            for faces in (quads, tris):
                for face in faces:
                    file.write("f " + " ".join(str(int(v) + offset) for v in face) + "\n")
            offset += len(points)


def export_obj(adaptive, atlas, output):
    report = json.loads((adaptive / "comparison.json").read_text(encoding="utf-8"))
    manifest = json.loads((atlas / "manifest.json").read_text(encoding="utf-8"))
    output.mkdir()
    for name, group in report["groups"].items():
        original = manifest["groups"][name]
        labels = original["source_parts"]
        points, quads, tris = unpack(adaptive / group["file"])
        points += original["offset"]
        parts = []
        p = q = t = 0
        for label in labels:
            row = group["elements"][label]["versions"][3]
            nv, nq, nt = row["vertices"], row["quads"], row["triangle_faces"]
            parts.append((points[p:p + nv], quads[q:q + nq] - p, tris[t:t + nt] - p))
            p, q, t = p + nv, q + nq, t + nt
        if (p, q, t) != (len(points), len(quads), len(tris)):
            raise ValueError(f"Inconsistent element counts: {name}")
        write_obj(output / (name + ".obj"), labels, parts)


def run(args):
    index = json.loads((args.atlas / "source-index.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((args.atlas / "manifest.json").read_text(encoding="utf-8"))
    report = {"groups": {}, "software": {"numpy": np.__version__, "trimesh": trimesh.__version__,
                                        "fast_simplification": qem.__version__}}
    for name, (_, ratios, floors) in BONES.items():
        group = manifest["groups"][name]
        origin = np.asarray(group["offset"])
        labels = group["source_parts"]
        rows = {}
        versions = [[], [], [], []]
        results = [[], [], [], []]
        deviations = []
        for label in labels:
            info = index["parts"][label]
            source = read_component(args.source / (label + ".obj"), info["sha256"])
            start = perf_counter()
            anatomy = Anatomy(source)
            analysis_seconds = perf_counter() - start
            versions[0].append((source.vertices, EMPTY_QUADS, source.faces.astype("<u4")))
            results[0].append(metrics(anatomy, versions[0][-1], None))
            for level in (1, 2):
                start = perf_counter()
                previous = simplify(source, ratios[level - 1], floors[level - 1], level)
                quads, tris = merge_quads(previous)
                time = perf_counter() - start
                versions[level].append((previous.vertices, quads, tris))
                results[level].append(metrics(anatomy, versions[level][-1], time))
            start = perf_counter()
            points, quads, tris, method = build(anatomy, results[0][-1][0]["self_intersections"],
                                                len(versions[1][-1][1]) * 2 + len(versions[1][-1][2]))
            # Validate the actual f32 coordinates that KAF will read.
            points = (points - origin).astype("<f4").astype(float) + origin
            versions[3].append((points, quads, tris))
            results[3].append(metrics(anatomy, versions[3][-1], analysis_seconds + perf_counter() - start))
            new = results[3][-1][0]
            old = results[0][-1][0]
            packed_mesh = mesh_at(points, quads, tris)
            if not anatomy.accepts(packed_mesh, topology(packed_mesh), new):
                raise ValueError(f"{label}: packed mesh failed anatomy gates")
            if new["self_intersections"] > old["self_intersections"]:
                raise ValueError(f"{label}: packed mesh introduces intersections")
            deviations.append(nearest(source, points)[1])
            rows[label] = dict(name=info["name"], method=method,
                               tolerance_mm=anatomy.tolerance * 1000,
                               versions=[level[-1][0] for level in results])
        for level in range(3):
            verify_baseline(args.atlas, group["levels"][level]["file"], versions[level], origin)
        filename = f"{name}-adaptive.kafmesh"
        points, quads, tris = [], [], []
        offset = 0
        for p, q, t in versions[3]:
            points.append(p - origin)
            quads.append(q + offset)
            tris.append(t + offset)
            offset += len(p)
        pack(args.output, filename, np.concatenate(points), np.concatenate(deviations),
             np.concatenate(quads), np.concatenate(tris))
        if args.obj:
            write_obj(args.obj / (name + ".obj"), labels, versions[3])
        summaries = [summarize(level) for level in results]
        source_volume = summaries[0]["sum_closed_volume_m3"]
        for summary in summaries:
            summary["volume_change"] = summary["sum_closed_volume_m3"] / source_volume - 1
        report["groups"][name] = dict(file=filename, levels=summaries, elements=rows)
        print(f"{name}: {len(labels)} elements, {summaries[3]['quad_fraction']:.1%} quads", flush=True)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("source", type=Path, help="Local FMA-labelled OBJ directory")
    build.add_argument("atlas", type=Path, help="Previously prepared KAF library")
    build.add_argument("output", type=Path, help="New directory for adaptive meshes and statistics")
    build.add_argument("--obj", type=Path, help="New directory for editable OBJ files")
    export = commands.add_parser("export")
    export.add_argument("adaptive", type=Path, help="Built adaptive KAF library")
    export.add_argument("atlas", type=Path, help="Previously prepared KAF library")
    export.add_argument("output", type=Path, help="New directory for editable OBJ files")
    args = parser.parse_args()
    if args.command == "export":
        export_obj(args.adaptive, args.atlas, args.output)
        return
    args.output.mkdir()
    if args.obj:
        args.obj.mkdir()
    run(args)


if __name__ == "__main__":
    main()
