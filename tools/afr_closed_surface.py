"""AFR V2. Trace a full contour system on a sphere-topology atlas surface."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh
import fast_simplification as qem
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from axial_flow_retopology import (
    CASES, center_guide, diagnosis, join_rings, polyline_distance, read_atlas_part,
    surface_frame,
)
from prepare_bone_library import pack, read_component
from retopologize_bone_library import (
    Anatomy, field_quads, mesh_at, nearest, project, topology, unpack,
)

AZIMUTH = 64


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def latitude(mesh):
    """Positive cotan harmonic function with two longitudinal poles."""
    i, j = mesh.edges_unique.T
    shape = (len(mesh.vertices),) * 2
    lengths = coo_matrix((mesh.edges_unique_length, (i, j)), shape=shape).tocsr()
    start = int(np.argmin(mesh.vertices[:, 0]))
    end = int(np.argmax(dijkstra(lengths, directed=False, indices=start)))
    start = int(np.argmax(dijkstra(lengths, directed=False, indices=end)))
    tri = mesh.triangles
    # Each directed face edge receives the cotangent at its opposing corner.
    opposite = np.roll(tri, -2, axis=1)
    a, b = tri - opposite, np.roll(tri, -1, axis=1) - opposite
    cot = np.einsum("fki,fki->fk", a, b) / (2 * mesh.area_faces[:, None])
    w = np.bincount(mesh.edges_unique_inverse, weights=cot.ravel())
    # Positive weights enforce the discrete maximum principle without adding
    # stationary poles at non-Delaunay edges.
    w = np.maximum(w, .02)
    graph = coo_matrix((w, (i, j)), shape=shape).tocsr()
    graph += graph.T
    lap = diags(np.asarray(graph.sum(axis=1)).ravel()) - graph
    free = np.delete(np.arange(shape[0]), [start, end])
    t = np.zeros(shape[0])
    t[end] = 1.
    t[free] = spsolve(lap[free][:, free], -lap[free, end].toarray().ravel())
    if not np.all((t[free] > 0) & (t[free] < 1)):
        raise ValueError("Harmonic latitude has non-pole extrema")
    return t, (start, end), w


class Profile:
    def __init__(self, mesh, t, level):
        edges = mesh.edges_unique
        a, b = edges.T
        hit = (t[a] < level) != (t[b] < level)
        edge_ids = mesh.edges_unique_inverse.reshape(-1, 3)
        crossed = hit[edge_ids]
        faces = crossed.sum(axis=1) == 2
        pairs = edge_ids[faces][crossed[faces]].reshape(-1, 2)
        adj = {}
        for i, j in pairs:
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)
        if not adj or any(len(n) != 2 for n in adj.values()):
            raise ValueError(f"Open or branching latitude at {level:.6f}")
        start = min(adj)
        order = [start]
        here = adj[start][0]
        while here != start and len(order) < len(adj):
            previous = order[-1]
            order.append(here)
            here = next(x for x in adj[here] if x != previous)
        if len(order) != len(adj) or here != start:
            raise ValueError(f"Latitude splits into multiple loops at {level:.6f}")
        a, b = edges[order].T
        f = (level - t[a]) / (t[b] - t[a])
        points = mesh.vertices[a] * (1 - f[:, None]) + mesh.vertices[b] * f[:, None]
        normals = unit(mesh.vertex_normals[a] * (1 - f[:, None]) + mesh.vertex_normals[b] * f[:, None])
        # A contour tangent crossed with the latitude gradient points outward.
        side = mesh.vertices[b] - mesh.vertices[a]
        score = np.einsum("ij,ij->i", np.cross(np.roll(points, -1, axis=0) - points,
                          side * np.sign(t[b] - t[a])[:, None]), normals).sum()
        if score < 0:
            points, normals = points[::-1], normals[::-1]
        self.level = level
        self.points = np.vstack((points, points[0]))
        self.normals = np.vstack((normals, normals[0]))
        self.d = polyline_distance(self.points)
        self.perimeter = self.d[-1]

    def sample(self, count, phase):
        query = ((phase + np.arange(count) / count) % 1.) * self.perimeter
        coordinates = lambda p: np.column_stack([np.interp(query, self.d, x) for x in p.T])
        return coordinates(self.points), unit(coordinates(self.normals))


def energy(points, normals, anatomy_axis, scale, closed=True, axial_weight=None):
    """Dimensionless discrete resistance and its actual per-station samples."""
    if closed:
        before, after = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
    else:
        before, after = np.vstack((points[:1], points[:-1])), np.vstack((points[1:], points[-1:]))
    edge_in, edge_out = points - before, after - points
    incoming, outgoing = unit(edge_in), unit(edge_out)
    ds = (np.linalg.norm(edge_in, axis=1) + np.linalg.norm(edge_out, axis=1)) / (2 * scale)
    a = unit(incoming - (incoming * normals).sum(axis=1)[:, None] * normals)
    b = unit(outgoing - (outgoing * normals).sum(axis=1)[:, None] * normals)
    direction = unit(a + b)
    turn = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1))
    if not closed:
        turn[[0, -1]] = 0.
    bend = turn**2 / np.maximum(ds, .012)
    # Tangential change and normal curvature are distinct. Prefer aligned
    # curves even on curved surfaces and penalize only modest extrinsic bend.
    normal_bend = ((outgoing - incoming) * normals).sum(axis=1)**2 / np.maximum(ds, .012)
    natural = unit(anatomy_axis - (anatomy_axis * normals).sum(axis=1)[:, None] * normals)
    alignment = ds * (1 - (direction * natural).sum(axis=1)**2)
    if axial_weight is not None:
        alignment *= axial_weight
    transverse = unit(np.cross(normals, direction))
    next_side = np.roll(transverse, -1, axis=0)
    tangent_twist = ((next_side - transverse) * normals).sum(axis=1)**2 / np.maximum(ds, .012)
    if not closed:
        normal_bend[[0, -1]] = 0.
        tangent_twist[-1] = 0.
    total = .055 * bend + .004 * normal_bend + 1.6 * alignment + .004 * tangent_twist + .55 * ds
    return total, bend, turn


def guide_conflicts(paths, poles, tolerance=2e-7):
    a = np.vstack([p[:-1] for p in paths])
    b = np.vstack([p[1:] for p in paths])
    mid = (a + b) * .5
    half_length = np.linalg.norm(a - b, axis=1) * .5
    i, j = cKDTree(mid).query_pairs(half_length.max() * 2 + tolerance, output_type="ndarray").T
    path_id = np.repeat(np.arange(len(paths)), [len(p) - 1 for p in paths])
    same = path_id[i] == path_id[j]
    adjacent = same & (j - i == 1)
    if np.array_equal(paths[0][0], paths[0][-1]):
        adjacent |= (i == 0) & (j == len(paths[0]) - 2)
    common_pole = np.zeros(len(i), dtype=bool)
    for pole in poles:
        touches = (a == pole).all(axis=1) | (b == pole).all(axis=1)
        common_pole |= touches[i] & touches[j]
    keep = ~adjacent & ~common_pole
    i, j = i[keep], j[keep]
    p, q, r, s = a[i], b[i], a[j], b[j]

    def dot(u, v):
        return (u * v).sum(axis=1)

    def endpoint_distance(x, y, z):
        v = z - y
        k = np.clip(dot(x - y, v) / np.maximum(dot(v, v), 1e-28), 0, 1)
        return np.linalg.norm(x - y - v * k[:, None], axis=1)

    u, v, w = q - p, s - r, p - r
    aa, ab, bb, aw, bw = dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w)
    determinant = aa * bb - ab * ab
    enough = determinant > 1e-25
    safe = np.where(enough, determinant, 1)
    x, y = (ab * bw - bb * aw) / safe, (aa * bw - ab * aw) / safe
    interior = enough & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
    distance = np.linalg.norm(w + x[:, None] * u - y[:, None] * v, axis=1)
    hit = (interior & (distance < tolerance)) | (
        np.minimum.reduce([endpoint_distance(p, r, s), endpoint_distance(q, r, s),
                           endpoint_distance(r, p, q), endpoint_distance(s, p, q)]) < tolerance)
    return int(np.count_nonzero(hit))


class SurfaceChart:
    """Convex disk chart, cut along a monotone mesh path from pole to pole."""

    def __init__(self, source, t, poles, weights):
        i, j = source.edges_unique.T
        increasing = t[i] < t[j]
        a, b = np.where(increasing, i, j), np.where(increasing, j, i)
        cost = source.edges_unique_length * (1 + .13 / np.sqrt(weights))
        graph = coo_matrix((cost, (a, b)), shape=(len(t),) * 2).tocsr()
        _, before = dijkstra(graph, indices=poles[0], return_predecessors=True)
        seam = [poles[1]]
        while seam[-1] != poles[0]:
            step = int(before[seam[-1]])
            if step < 0:
                raise ValueError("No monotone cut between the poles")
            seam.append(step)
        seam = np.asarray(seam[::-1])
        faces = source.faces.copy()
        original_ids = np.r_[np.arange(len(t)), seam[1:-1]]
        cut = {tuple(sorted((u, v))) for u, v in zip(seam, seam[1:])}
        # Split the incident fan of each interior seam vertex. Adjacent seam
        # edges do not connect the two sides of the cut.
        for k, vertex in enumerate(seam[1:-1], 1):
            incident = source.vertex_faces[vertex]
            incident = incident[incident >= 0]
            start = next(int(i) for i in incident if any(
                u == vertex and v == seam[k + 1]
                for u, v in zip(source.faces[i], np.roll(source.faces[i], -1))))
            neighboring = {}
            for idx in incident:
                for w in source.faces[idx]:
                    if w != vertex and tuple(sorted((vertex, w))) not in cut:
                        neighboring.setdefault(w, []).append(idx)
            graph = {i: [] for i in incident}
            for group in neighboring.values():
                if len(group) == 2:
                    u, v = group
                    graph[u].append(v)
                    graph[v].append(u)
            selected = {start}
            stack = [start]
            while stack:
                for nxt in graph[stack.pop()]:
                    if nxt not in selected:
                        selected.add(nxt)
                        stack.append(nxt)
            for idx in selected:
                faces[idx, source.faces[idx] == vertex] = len(t) + k - 1
        self.tri = source.vertices[original_ids][faces]
        self.ntri = source.vertex_normals[original_ids][faces]
        directed = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
        edges, use = np.unique(np.sort(directed, axis=1), return_inverse=True, axis=0)
        source_weights = weights[source.edges_unique_inverse]
        # A newly cut boundary edge keeps its original positive weight.
        edge_weight = np.zeros(len(edges))
        np.maximum.at(edge_weight, use, source_weights)
        a, b = edges.T
        size = len(original_ids)
        graph = coo_matrix((edge_weight, (a, b)), shape=(size, size)).tocsr()
        graph += graph.T
        lap = diags(np.asarray(graph.sum(axis=1)).ravel()) - graph
        y = t[original_ids]
        x = np.zeros(size)
        self.seam_t = y[seam]
        self.width = np.sqrt(np.maximum(0., 4 * self.seam_t * (1 - self.seam_t)))
        x[seam] = -self.width
        x[len(t):] = self.width[1:-1]
        fixed = np.r_[seam, np.arange(len(t), size)]
        free = np.setdiff1d(np.arange(size), fixed)
        x[free] = spsolve(lap[free][:, free], -(lap[free][:, fixed] @ x[fixed]))
        uv = np.column_stack((x, y))
        self.uv = uv[faces]
        self.edge_uv = uv[edges]
        self.edge_xyz = source.vertices[original_ids][edges]
        self.u = self.uv[:, 1] - self.uv[:, 0]
        self.v = self.uv[:, 2] - self.uv[:, 0]
        self.orientation = cross2(self.u, self.v)
        if np.any(np.abs(self.orientation) < 1e-14) or np.any(self.orientation * self.orientation[0] <= 0):
            raise ValueError("Folded or degenerate harmonic disk chart")
        # At a level contour x increases to the right in UV. The outward
        # orientation follows the sign of the surface-to-disk map.
        self.sign = np.sign(self.orientation[0])

    def coordinates(self, level, azimuth):
        left_to_right = (azimuth % 1.) if self.sign > 0 else (1 - azimuth % 1.)
        x = (2 * left_to_right - 1) * np.interp(level, self.seam_t, self.width)
        return np.column_stack((x, np.broadcast_to(level, np.shape(x))))

    def map(self, points):
        first = self.uv[:, 0]
        loc, normals = [], []
        for piece in np.array_split(points, max(1, (len(points) + 99) // 100)):
            r = piece[:, None, :] - first
            u = cross2(r, self.v) / self.orientation
            v = cross2(self.u, r) / self.orientation
            weight = np.stack((1 - u - v, u, v), axis=2)
            best = np.argmax(weight.min(axis=2), axis=1)
            w = weight[np.arange(len(piece)), best]
            if w.min() < -1e-7:
                raise ValueError("Guide point escaped chart")
            loc.append(np.einsum("ni,nij->nj", w, self.tri[best]))
            normals.append(unit(np.einsum("ni,nij->nj", w, self.ntri[best])))
        return np.vstack(loc), np.vstack(normals)

    def path(self, offset, poles):
        uv = self.coordinates(self.seam_t, np.full(len(self.seam_t), offset))
        edge = self.edge_uv
        d = edge[:, 1] - edge[:, 0]
        points = [poles[0]]
        for start, end in zip(uv, uv[1:]):
            segment = end - start
            determinant = cross2(segment, d)
            x = edge[:, 0] - start
            safe = np.maximum(np.abs(determinant), 1e-15) * np.where(determinant < 0, -1., 1.)
            along = cross2(x, d) / safe
            edge_position = cross2(x, segment) / safe
            keep = ((np.abs(determinant) > 1e-15) & (along > 1e-9) & (along < 1 - 1e-9) &
                    (edge_position >= -1e-9) & (edge_position <= 1 + 1e-9))
            ids = np.flatnonzero(keep)
            order = ids[np.argsort(along[ids], kind="stable")]
            if len(order):
                w = np.clip(edge_position[order, None], 0, 1)
                edge_xyz = self.edge_xyz[order]
                points.extend(edge_xyz[:, 0] * (1 - w) + edge_xyz[:, 1] * w)
            points.append(self.map(end[None])[0][0])
        points = np.asarray(points)
        points[-1] = poles[1]
        return points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]]


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Flow:
    def __init__(self, anatomy):
        source = anatomy.source
        if not source.is_watertight or source.euler_number != 2 or anatomy.topology["shells"] != 1:
            raise ValueError("AFR V2 requires one closed genus-zero surface")
        self.anatomy = anatomy
        self.scale = np.sqrt(source.area)
        self.guide = center_guide(anatomy)
        self.t, ids, weights = latitude(source)
        self.poles = source.vertices[list(ids)]
        pole_normals = source.vertex_normals[list(ids)]
        self.chart = SurfaceChart(source, self.t, ids, weights)
        levels = .5 - .5 * np.cos(np.linspace(.02, np.pi - .02, 151))
        bank = [Profile(source, self.t, value) for value in levels]
        centers = np.asarray([pr.sample(32, 0.)[0].mean(axis=0) for pr in bank])
        travel = polyline_distance(np.vstack((self.poles[:1], centers, self.poles[1:])))
        picked = np.unique(np.clip(np.searchsorted(travel[1:-1], np.linspace(0, travel[-1], 72)),
                                   0, len(bank) - 1))
        self.profiles = [bank[i] for i in picked]
        self.travel = travel[1:-1][picked]
        self.total_travel = travel[-1]
        lat = np.asarray([p.level for p in self.profiles])
        azimuth = (np.arange(AZIMUTH) + .5) / AZIMUTH
        xy = self.chart.coordinates(np.repeat(lat, AZIMUTH), np.tile(azimuth, len(lat)))
        grid, normals = [v.reshape(len(lat), AZIMUTH, 3) for v in self.chart.map(xy)]
        latitude_weight = np.sin(np.linspace(0, np.pi, len(lat) + 2))**.45
        weights = np.r_[latitude_weight, latitude_weight[1:-1][::-1]]
        axis_tree = cKDTree(self.guide[1])

        endpoint_direction = []
        for pole, t in zip(range(2), (self.chart.seam_t[1] * .01,
                                      1 - (1 - self.chart.seam_t[-2]) * .01)):
            near = self.chart.map(self.chart.coordinates(t, azimuth))[0]
            d = near - self.poles[pole]
            n = pole_normals[pole]
            endpoint_direction.append(unit(d - (d @ n)[:, None] * n))

        def score(offset, opposite):
            p = np.vstack((self.poles[:1], grid[:, offset], self.poles[1:], grid[::-1, opposite]))
            n = np.vstack((pole_normals[:1], normals[:, offset], pole_normals[1:], normals[::-1, opposite]))
            tangent = self.guide[2][axis_tree.query(p)[1]]
            e, bend, turn = energy(p, n, tangent, self.scale, axial_weight=weights)
            angles = np.degrees(turn[[0, len(lat) + 1]])
            pole_angles = np.degrees(np.arccos(np.clip([
                -np.dot(d[offset], d[opposite]) for d in endpoint_direction], -1, 1)))
            cost = e.sum() + .020 * np.square(angles / 15).sum() + .110 * np.square(pole_angles / 15).sum()
            return cost, e.sum(), bend.sum(), angles, pole_angles

        # Permit the two branches to redistribute circumference near their
        # poles. Their separation stays between 3/8 and 5/8 of the chart.
        choices = [(score(a, b), a, b) for a in range(AZIMUTH - 24)
                   for b in range(a + 24, min(a + 41, AZIMUTH))]
        base = score(0, AZIMUTH // 2)
        for best, offset, opposite in sorted(choices, key=lambda x: x[0][0])[:16]:
            if max(best[4]) >= 35:
                continue
            phase = azimuth[offset]
            paths = np.r_[np.linspace(phase, azimuth[opposite], 4, endpoint=False),
                          np.linspace(azimuth[opposite], phase + 1, 4, endpoint=False)]
            curves = [self.chart.path(f, self.poles) for f in paths]
            main = np.vstack((curves[0], curves[4][-2::-1]))
            longitudinal = [line for k, line in enumerate(curves) if k not in (0, 4)]
            if guide_conflicts([main, *longitudinal], self.poles) == 0:
                break
        else:
            raise ValueError("No compatible pair of low-resistance meridians at both poles")
        self.phase = phase
        self.initial_energy, self.initial_bend = base[1:3]
        self.energy, self.bend = best[1:3]
        self.pole_turns = best[3].tolist()
        self.endpoint_turns = best[4].tolist()
        self.main, self.longitudinal = main, longitudinal
        paths = [self.main, *self.longitudinal]
        self.conflicts = 0
        midpoints = np.vstack([(p[:-1] + p[1:]) * .5 for p in paths])
        self.guide_max_mm = float(nearest(source, midpoints)[1].max() * 1000)
        self.profile_geometry = np.roll(grid, -offset, axis=1)
        normals = np.roll(normals, -offset, axis=1)
        grid = self.profile_geometry
        self.field_index = cKDTree(grid.reshape(-1, 3))
        pad = np.concatenate((self.poles[:1, None].repeat(AZIMUTH, axis=1),
                              grid, self.poles[1:, None].repeat(AZIMUTH, axis=1)))
        self.tangent = unit(np.gradient(pad, axis=0)[1:-1]).reshape(-1, 3)
        self.transverse = unit(np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)).reshape(-1, 3)
        path = np.vstack((self.poles[:1], grid[:, 0], self.poles[1:]))
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        self.regularity = float(lengths.std() / lengths.mean())
        resistance = []
        for j in range(AZIMUTH):
            p = np.vstack((self.poles[:1], grid[:, j], self.poles[1:]))
            n = np.vstack((pole_normals[:1], normals[:, j], pole_normals[1:]))
            tangent = self.guide[2][axis_tree.query(p)[1]]
            resistance.append(energy(p, n, tangent, self.scale, closed=False)[0][1:-1])
        self.energy_map = np.asarray(resistance).T

    def direction(self, points):
        return self.tangent[self.field_index.query(points)[1]]

    def level_ring(self, level, count):
        azimuth = self.phase + np.arange(count) / count
        return self.chart.map(self.chart.coordinates(level, azimuth))[0]

def grid_plan(flow, size):
    p = flow.profile_geometry
    centers = p.mean(axis=1)
    normal = flow.anatomy.source
    index = cKDTree(centers).query(normal.triangles_center)[1]
    area = np.bincount(index, weights=normal.area_faces, minlength=len(p))
    curvature = np.bincount(index, weights=normal.area_faces * flow.anatomy.bend, minlength=len(p))
    kernel = [1., 2., 1.]
    bend = np.convolve(curvature, kernel, "same") / np.maximum(np.convolve(area, kernel, "same"), 1e-14)
    width = np.linalg.svd(p - centers[:, None], compute_uv=False)[:, 1] / np.sqrt(AZIMUTH)
    perimeter = np.asarray([pr.perimeter for pr in flow.profiles])
    travel = np.r_[0., flow.travel, flow.total_travel]
    # Near very small rings the poles carry the geometry. Sampling is controlled
    # by surface curvature, thickness proxy and change in the transverse shape.
    r = 1 + .60 * np.clip(bend, 0, 1.)
    r += .24 * np.clip(np.median(width) / np.maximum(width, size * .5) - 1, 0, 1)
    r += .32 * np.clip(np.abs(np.gradient(perimeter, flow.travel)), 0, 1.8)
    rate = np.r_[r[0], r, r[-1]]
    cumulative = np.r_[0., np.cumsum(np.diff(travel) * (rate[:-1] + rate[1:]) / 2)]
    return travel, cumulative, perimeter


def sweep(flow, rings, sides, travel, cumulative, variable, bias=.8):
    distance = np.linspace(cumulative[-1] / (rings + bias),
                           cumulative[-1] * (1 - 1 / (rings + bias)), rings)
    at = np.interp(distance, cumulative, travel)
    levels = np.interp(at, np.r_[0., flow.travel, flow.total_travel],
                       np.r_[0., [p.level for p in flow.profiles], 1.])
    profiles = [Profile(flow.anatomy.source, flow.t, level) for level in levels]
    counts = np.full(rings, sides)
    if variable:
        relative = np.asarray([p.perimeter for p in profiles])
        target = sides * np.clip((relative / np.median(relative))**.55, .50, 1.65)
        # Restrict adjacent counts so the transition triangulation stays local.
        counts = np.maximum(5, np.round(target / 2).astype(int) * 2)
        for i in range(1, len(counts)):
            counts[i] = np.clip(counts[i], counts[i - 1] - 4, counts[i - 1] + 4)
    samples = [flow.level_ring(profile.level, n) for profile, n in zip(profiles, counts)]
    breaks = np.r_[1, 1 + np.cumsum(counts)]
    rows = [np.arange(a, b) for a, b in zip(breaks, breaks[1:])]
    points = np.vstack((flow.poles[:1], *samples, flow.poles[1:]))
    points = nearest(flow.anatomy.source, points)[0]
    quads, tris = [], []
    for a, b in zip(rows, rows[1:]):
        if len(a) == len(b):
            quads.extend(np.column_stack((a, np.roll(a, -1), np.roll(b, -1), b)))
        else:
            join_rings(points, a, b, quads, tris)
    tris.extend(np.column_stack((np.zeros(len(rows[0]), dtype=int), np.roll(rows[0], -1), rows[0])))
    tris.extend(np.column_stack((rows[-1], np.roll(rows[-1], -1),
                                 np.full(len(rows[-1]), len(points) - 1))))
    return points, np.asarray(quads, dtype="<u4").reshape(-1, 4), np.asarray(tris, dtype="<u4").reshape(-1, 3)


def flow_metrics(flow, packed):
    p, q, t = packed
    edges = np.vstack([np.column_stack((face.ravel(), np.roll(face, -1, axis=1).ravel()))
                       for face in (q, t)])
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    d = p[b] - p[a]
    length = np.linalg.norm(d, axis=1)
    ref = flow.field_index.query((p[a] + p[b]) * .5)[1]
    edge = unit(d)
    dot = np.maximum(np.abs((edge * flow.tangent[ref]).sum(axis=1)),
                     np.abs((edge * flow.transverse[ref]).sum(axis=1)))
    angle = np.degrees(np.arccos(np.clip(dot, 0, 1)))
    area = mesh_at(*packed).area_faces
    return dict(angle_mean=float(np.average(angle, weights=length)),
                aligned_15=float(length[angle <= 15].sum() / length.sum()),
                edge_cv=float(length.std() / length.mean()),
                triangle_area_cv=float(area.std() / area.mean()))


def end_errors(flow, mesh):
    source = flow.anatomy.source
    faces = flow.t[source.faces].mean(axis=1)
    # A surface-area weighted end sample avoids bias from source tessellation.
    ends = []
    for tail in (faces <= np.quantile(flow.t, .17), faces >= np.quantile(flow.t, .83)):
        ids = np.flatnonzero(tail)
        count = min(320, len(ids))
        rng = np.random.default_rng(945)
        sample = rng.choice(ids, count, replace=False, p=source.area_faces[ids] / source.area_faces[ids].sum())
        distance = nearest(mesh, source.triangles_center[sample])[1] * 1000
        ends.append(dict(p95_mm=float(np.quantile(distance, .95)), max_mm=float(distance.max())))
    return ends


def accepted(flow, candidate, record, reference):
    anatomy = flow.anatomy
    mesh = mesh_at(*candidate)
    topo = {k: record[k] for k in anatomy.topology}
    return (anatomy.accepts(mesh, topo, record) and record["self_intersections"] == 0
            and record["opposing_normals"] <= reference["opposing_normals"]
            and record["ratio_p95"] <= max(reference["ratio_p95"] * 1.22, 6.)
            and record["p95_mm"] <= reference["p95_mm"] + .095
            and record["max_sample_mm"] <= reference["max_sample_mm"] + .36
            and record["thickness_p90"] <= max(.075, reference["thickness_p90"] * 1.55)
            and record["thickness_missing"] <= reference["thickness_missing"] + 3)


def choose_mesh(flow, baseline, v1, quantize):
    anatomy = flow.anatomy
    spacing = np.sqrt(anatomy.source.area / len(baseline[0]))
    travel, density, perimeter = grid_plan(flow, spacing)
    adaptive = diagnosis(anatomy, baseline, None)
    reference = diagnosis(anatomy, v1, None)
    before_ends = end_errors(flow, mesh_at(*v1))
    grid = set()
    around = max(8, np.median(perimeter) / spacing)
    along = max(14, flow.total_travel / spacing)
    for x in (.65, .82, 1., 1.18, 1.4, 1.65):
        for y in (.9, 1.15, 1.4, 1.7, 2.):
            grid.add((round(along * x), round(around * y)))
    last = []
    v1_polys = len(v1[1]) + len(v1[2])
    max_swept = min(v1_polys * 1.15, len(baseline[0]) * 2.3)
    feasible = sorted((g for g in grid if g[0] * g[1] <= max_swept),
                      key=lambda count: (count[0] * count[1], count))
    picks = np.unique(np.linspace(0, len(feasible) - 1, min(12, len(feasible)), dtype=int))
    for rings, sides in [feasible[i] for i in picks]:
        for varying in (False, True):
            mesh = sweep(flow, rings, sides, travel, density, varying)
            mesh = (quantize(mesh[0]), *mesh[1:])
            record = diagnosis(anatomy, mesh, None)
            last.append((rings, sides, varying, {k: record[k] for k in
                         ("p95_mm", "max_sample_mm", "volume_change", "ratio_p95",
                          "self_intersections", "opposing_normals")}))
            if not accepted(flow, mesh, record, reference):
                continue
            after_ends = end_errors(flow, mesh_at(*mesh))
            if any(after["p95_mm"] > max(before["p95_mm"] + .32, anatomy.tolerance * 1000)
                   for after, before in zip(after_ends, before_ends)):
                continue
            if varying and len(mesh[0]) > rings * sides * 1.3:
                continue
            # The localized relaxation reuses adaptive projection. Preserve
            # the two poles and accept the move only by the same surface gates.
            p, q, t = mesh
            relaxed = project(p, q, t, anatomy)
            relaxed[[0, -1]] = p[[0, -1]]
            moved = (quantize(relaxed), q, t)
            moved_stats = diagnosis(anatomy, moved, None)
            if (accepted(flow, moved, moved_stats, reference)
                    and moved_stats["p95_mm"] < record["p95_mm"]
                    and moved_stats["ratio_p95"] <= record["ratio_p95"] * 1.03):
                mesh, record = moved, moved_stats
            return mesh, dict(method="sweep", rings=rings, sides=sides, varying=varying,
                              sweep_trials=len(last), swept_rejections={}), adaptive, reference, record
    # KTF-DESIGN. Chord interpolation is unsafe where a latitude folds around
    # a joint. Rebuild the whole model from the original triangles, with the
    # completed flow field guiding edge directions and polygon pairing.
    # This never splices or reuses faces from either comparison variant.
    failures = dict(trials=len(last),
                    best_surface_p95_mm=min((row[-1]["p95_mm"] for row in last), default=None),
                    maximum_self_intersections=max((row[-1]["self_intersections"] for row in last), default=0))
    result, info, record = field_scaffold(flow, baseline, v1, reference, quantize)
    return result, dict(info, swept_rejections=failures), adaptive, reference, record


def align_vertices(flow, mesh, strength, projection_limit):
    p = mesh.vertices
    a, b = mesh.edges_unique.T
    d = p[b] - p[a]
    index = flow.field_index.query((p[a] + p[b]) * .5)[1]
    long, cross = flow.tangent[index], flow.transverse[index]
    length = np.linalg.norm(d, axis=1)
    along = np.einsum("ni,ni->n", d, long)
    across = np.einsum("ni,ni->n", d, cross)
    # Leave ambiguous diagonals and edges on landforms with sharply
    # diverging normals to the geometry-preserving simplification.
    pick = np.abs(along) >= np.abs(across)
    direction = np.where(pick[:, None], long, cross)
    projection = np.where(pick, along, across)
    normal = mesh.vertex_normals
    similar = (normal[a] * normal[b]).sum(axis=1) > .75
    weight = (np.abs(projection) / np.maximum(length, 1e-12) > .77) & similar
    correction = (d - direction * projection[:, None]) * weight[:, None]
    shift = np.zeros_like(p)
    np.add.at(shift, a, correction)
    np.add.at(shift, b, -correction)
    degree = np.bincount(mesh.edges_unique.ravel(), minlength=len(p))
    shift *= strength / np.maximum(degree[:, None], 1)
    shift -= (shift * normal).sum(axis=1)[:, None] * normal
    proposed = p + shift
    moved, distance, face = nearest(flow.anatomy.source, proposed)
    same_side = (flow.anatomy.source.face_normals[face] * normal).sum(axis=1) > .70
    keep = (distance < flow.anatomy.tolerance * projection_limit) & same_side
    return np.where(keep[:, None], moved, p)


def field_scaffold(flow, baseline, v1, reference, quantize):
    source = flow.anatomy.source
    top = flow.anatomy.topology
    tri_budget = len(baseline[1]) * 2 + len(baseline[2])
    target_faces = len(v1[1]) + len(v1[2])
    old_alignment = flow_metrics(flow, v1)
    old_ends = end_errors(flow, mesh_at(*v1))
    best = None
    for multiplier in (.82, 1., 1.16, 1.32, 1.50, 1.68):
        for aggression in (5, 6):
            budget = round(tri_budget * multiplier)
            p, faces = qem.simplify(source.vertices.copy(), source.faces.astype(np.int32),
                                    target_count=budget, agg=aggression, preserve_border=True)
            scaffold = trimesh.Trimesh(p, faces, process=False)
            if topology(scaffold) != top:
                continue
            for strength, limit in ((.38, 1.), (.20, 1.), (0., .08), (0., .22)):
                # Full projection can erase shape preserved by the quadric
                # minimizer. Also try restricting the projection radius.
                points = align_vertices(flow, scaffold, strength, limit)
                mesh = trimesh.Trimesh(points, faces, process=False)
                q, t = field_quads(mesh, flow.anatomy, flow.direction)
                candidate = quantize(points), q, t
                if len(q) + len(t) >= target_faces:
                    continue
                record = diagnosis(flow.anatomy, candidate, None)
                if not accepted(flow, candidate, record, reference):
                    continue
                ends = end_errors(flow, mesh_at(*candidate))
                if any(a["p95_mm"] > max(b["p95_mm"] + .26, flow.anatomy.tolerance * 1000)
                       for a, b in zip(ends, old_ends)):
                    continue
                align = flow_metrics(flow, candidate)
                # Rank whole-surface alignment together with shape fidelity.
                score = (align["angle_mean"] + 1.8 * (len(q) + len(t)) / target_faces +
                         9 * max(0., record["p95_mm"] - reference["p95_mm"]) +
                         55 * abs(record["volume_change"]))
                if best is None or score < best[0]:
                    best = score, candidate, dict(method="field-qem", budget=budget, relaxation=strength,
                                                  projection_radius_fraction=limit,
                                                  angle_delta_vs_v1=align["angle_mean"] - old_alignment["angle_mean"]), record
    if best is None:
        raise ValueError("Both strip sweep and fresh direction-guided simplification failed quality gates")
    return best[1:]


def serialize_guides(flow, origin, frame, offset, points):
    to_local = lambda p: np.round(p @ frame.T + origin - offset, 8).tolist()
    line = np.zeros((2, 3))
    line[:, 0] = [flow.anatomy.source.vertices[:, 0].min(), flow.anatomy.source.vertices[:, 0].max()]
    transverse = []
    spacing = np.linspace(0, flow.total_travel, 20, endpoint=True)
    sample_rows = np.unique(np.clip(np.searchsorted(flow.travel, spacing), 0, len(flow.profiles) - 1))
    for i in sample_rows:
        transverse.append(to_local(flow.profiles[i].points))
    sample = flow.field_index.query(points)[1]
    resistance = flow.energy_map.ravel()[sample]
    return dict(axis=to_local(line), main=to_local(flow.main), poles=to_local(flow.poles),
                longitudinal=[to_local(p) for p in flow.longitudinal], transverse=transverse,
                resistance=np.round(resistance, 8).tolist(),
                resistance_limit=float(np.quantile(flow.energy_map, .95)))


def insert_pole(candidate, pole):
    p, q, t = candidate
    _, _, face = nearest(mesh_at(*candidate), pole[None])
    face = int(face[0])
    if face < 2 * len(q):
        i = face % len(q)
        a, b, c, d = q[i]
        cut, other = ([a, b, c], [a, c, d]) if face < len(q) else ([a, c, d], [a, b, c])
        q = np.delete(q, i, axis=0)
        t = np.vstack((t, other))
    else:
        i = face - 2 * len(q)
        cut = t[i]
        t = np.delete(t, i, axis=0)
    a, b, c = cut
    i = len(p)
    triangles = np.asarray([[a, b, i], [b, c, i], [c, a, i]], dtype="<u4")
    return np.vstack((p, pole)), q, np.vstack((t, triangles))


def anchor_poles(flow, candidate, record, reference, quantize):
    anchored = 0
    for pole in flow.poles:
        if np.linalg.norm(candidate[0] - pole, axis=1).min() < 1e-7:
            anchored += 1
            continue
        p, q, t = insert_pole(candidate, pole)
        proposed = quantize(p), q, t
        measured = diagnosis(flow.anatomy, proposed, None)
        if (accepted(flow, proposed, measured, reference)
                and measured["p95_mm"] <= record["p95_mm"] + .04):
            candidate, record = proposed, measured
            anchored += 1
    return candidate, record, anchored


def calculate(source, control, v1, offset):
    start = perf_counter()
    origin, frame, _ = surface_frame(source)
    canonical = lambda obj: np.round((obj - origin) @ frame, 10)
    as_local = lambda packed: (canonical(packed[0]), packed[1], packed[2])
    anatomy = Anatomy(trimesh.Trimesh(canonical(source.vertices), source.faces, process=False))
    flow = Flow(anatomy)
    if flow.conflicts or flow.guide_max_mm > .0005 or max(flow.endpoint_turns) >= 35:
        raise ValueError(f"Closed guides failed: {flow.conflicts} conflicts, "
                         f"{flow.guide_max_mm:.4f} mm chord error, pole turns {flow.endpoint_turns}")
    guide_time = perf_counter() - start

    def quantize(points):
        stored = (points @ frame.T + origin - offset).astype("<f4")
        return (stored.astype(float) + offset - origin) @ frame

    before, prior = as_local(control), as_local(v1)
    result, info, a, b, after = choose_mesh(flow, before, prior, quantize)
    result, after, anchors = anchor_poles(flow, result, after, b, quantize)
    info["mesh_poles"] = anchors
    elapsed = perf_counter() - start
    for geom, stat in zip((before, prior, result), (a, b, after)):
        stat.update(flow_metrics(flow, geom), source_components=1, polygons=len(geom[1]) + len(geom[2]),
                    endings=end_errors(flow, mesh_at(*geom)))
    after["seconds"] = elapsed
    after["guide_seconds"] = guide_time
    curve_quality = dict(initial_resistance=flow.initial_energy, resistance=flow.energy,
                         initial_bend=flow.initial_bend, bend=flow.bend,
                         pole_turn_deg=flow.endpoint_turns, pole_station_turn_deg=flow.pole_turns,
                         chord_max_mm=flow.guide_max_mm,
                         conflicts=flow.conflicts, station_spacing_cv=flow.regularity)
    guides = serialize_guides(flow, origin, frame, offset, result[0])
    p, q, t = result
    return (p @ frame.T + origin - offset).astype("<f4"), q, t, [a, b, after], guides, info, curve_quality


def run(args):
    index = json.loads((args.assets / "bone_lab_v2/source-index.json").read_text(encoding="utf-8-sig"))
    prior = json.loads((args.assets / "bone_lab_afr/experiment.json").read_text(encoding="utf-8"))
    report = {}
    failures = []
    for case in args.cases:
        _, label = CASES[case]
        source = read_component(args.source / (label + ".obj"), index["parts"][label]["sha256"])
        variants, offset, _ = read_atlas_part(args.assets, case)
        p, q, t = unpack(args.assets / "bone_lab_afr" / f"{case}-4.kafmesh")
        try:
            p, q, t, comparison, guides, method, geometry = calculate(
                source, variants[3], (p + offset, q, t), offset)
        except ValueError as error:
            report[case] = dict(status="failed", label=label, reason=str(error))
            failures.append(case)
            print(case, report[case]["reason"], flush=True)
            continue
        comparison[0]["seconds"] = prior[case]["levels"][3]["seconds"]
        comparison[1]["seconds"] = prior[case]["levels"][4]["seconds"]
        filename = f"{case}-5.kafmesh"
        pack(args.output, filename, p, nearest(source, p.astype(float) + offset)[1],
             q.astype("<u4"), t.astype("<u4"))
        if not all(np.array_equal(a, b) for a, b in zip(unpack(args.output / filename), (p, q, t))):
            raise ValueError(f"{filename}: binary round-trip changed mesh")
        report[case] = dict(status="complete", label=label, offset=offset.tolist(),
                            levels=[*prior[case]["levels"], comparison[2]], guides=guides,
                            comparison=comparison, method=method, guide_quality=geometry)
        print(case, method, geometry, flush=True)
    (args.output / "experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8", newline="\n")
    if failures:
        raise SystemExit(f"No V2 mesh was published for: {', '.join(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    args.output.mkdir()
    run(args)


if __name__ == "__main__":
    main()
