"""Rebuild regular sections of two atlas elements and retain adaptive end patches."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from prepare_bone_library import pack, read_component
from retopologize_bone_library import Anatomy, mesh_at, metrics, nearest, unpack

CASES = {"humerus": ("humerus", "FMA23131"), "rib": ("rib_cage", "FMA8229")}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def surface_frame(mesh):
    """Integrate the first and second moments of each triangle exactly."""
    origin = np.average(mesh.triangles_center, weights=mesh.area_faces, axis=0)
    tri = mesh.triangles - origin
    sums = tri.sum(axis=1)
    covariance = (np.einsum("f,fki,fkj->ij", mesh.area_faces, tri, tri) +
                  np.einsum("f,fi,fj->ij", mesh.area_faces, sums, sums)) / (12 * mesh.area)
    values, axes = np.linalg.eigh(covariance)
    axes = axes[:, ::-1].copy()
    if np.min(-np.diff(values[::-1])) < values[-1] * 1e-5:
        raise ValueError("Ambiguous principal frame")
    for i in range(2):
        x = (mesh.vertices - origin) @ axes[:, i]
        # Select a signed extreme using the original index to break numerical ties.
        index = np.argmax(np.round(np.abs(x), 10))
        axes[:, i] *= np.sign(x[index])
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    return origin, axes, values[::-1] / values.sum()


def polyline_distance(points):
    return np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def transport(tangent):
    """Transport a transverse vector by the minimal rotation between tangents."""
    # Work in the surface PCA frame, so this choice follows input rotations.
    initial = np.eye(3)[np.argmin(np.round(np.abs(tangent[0]), 10))]
    u = [unit(initial - initial @ tangent[0] * tangent[0])]
    for a, b in zip(tangent, tangent[1:]):
        v = np.cross(a, b)
        c = a @ b
        if c < -.95:
            raise ValueError("Guide reverses direction")
        n = u[-1] + np.cross(v, u[-1]) + np.cross(v, np.cross(v, u[-1])) / (1 + c)
        u.append(unit(n - (n @ b) * b))
    u = np.asarray(u)
    return u, np.cross(tangent, u)


def center_guide(anatomy):
    """Estimate a centerline with area centroids in surface-geodesic bins."""
    mesh = anatomy.source
    a, b = mesh.edges_unique.T
    graph = coo_matrix((mesh.edges_unique_length, (a, b)), shape=(len(mesh.vertices),) * 2).tocsr()
    extreme = np.argmin(np.round(mesh.vertices[:, 0], 10))
    first = dijkstra(graph, directed=False, indices=extreme)
    other = np.argmax(np.round(first, 10))
    second = dijkstra(graph, directed=False, indices=other)
    length = first[other]
    coord = ((first - second + length) * .5)[mesh.faces].mean(axis=1)
    stations = np.linspace(.035 * length, .965 * length, 23)
    points = []
    for s in stations:
        weight = mesh.area_faces * np.exp(-.5 * ((coord - s) / (.033 * length))**2)
        points.append(np.average(mesh.triangles_center, weights=weight, axis=0))
    points = np.asarray(points)
    distance = polyline_distance(points)
    smooth = CubicSpline(distance, points, bc_type="natural")
    dense = smooth(np.linspace(0, distance[-1], 241))
    arclength = polyline_distance(dense)
    curve = PchipInterpolator(arclength, dense, axis=0)
    s = np.linspace(0, arclength[-1], 241)
    points = curve(s)
    tangent = unit(curve.derivative()(s))
    # A crossing centerline makes station ownership ambiguous.
    separation = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    distant = np.abs(s[:, None] - s[None, :]) > max(arclength[-1] * .10, anatomy.thin * 2)
    if np.any(separation[distant] < .6 * anatomy.thin):
        raise ValueError("Guide doubles back onto itself")
    u, v = transport(tangent)
    return s, points, tangent, u, v


def cycle(arcs):
    if len(arcs) < 3 or len(set(arcs.values())) != len(arcs) or arcs.keys() != set(arcs.values()):
        raise ValueError("Section does not have one simple boundary")
    start = min(arcs)
    order = [start]
    nxt = arcs[start]
    while nxt != start and len(order) < len(arcs):
        order.append(nxt)
        nxt = arcs[nxt]
    if len(order) != len(arcs) or nxt != start:
        raise ValueError("Section has multiple loops")
    return np.asarray(order)


def cross_section(mesh, center, tangent, u, v):
    center = center + 1e-9 * tangent
    d = (mesh.vertices - center) @ tangent
    edges = mesh.edges_unique
    a, b = edges.T
    crossings = (d[a] > 0) != (d[b] > 0)
    by_face = mesh.edges_unique_inverse.reshape(-1, 3)
    cut = crossings[by_face]
    pairs = by_face[cut.sum(axis=1) == 2][cut[cut.sum(axis=1) == 2]].reshape(-1, 2)
    adj = {}
    for i, j in pairs:
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    # KTF-INVARIANT. A single-guide sweep is only valid on single-loop sections.
    if not adj or any(len(n) != 2 for n in adj.values()):
        raise ValueError("Section is open or branches")
    start = min(adj)
    here = adj[start][0]
    order = [start]
    while here != start and len(order) < len(adj):
        previous = order[-1]
        order.append(here)
        here = next(x for x in adj[here] if x != previous)
    if len(order) != len(adj) or here != start:
        raise ValueError("Section has multiple loops")
    a, b = edges[order].T
    points = mesh.vertices[a] + (mesh.vertices[b] - mesh.vertices[a]) * (d[a] / (d[a] - d[b]))[:, None]
    planar = (points - center) @ np.column_stack((u, v))
    winding = np.cross(np.c_[planar, np.zeros(len(planar))],
                       np.c_[np.roll(planar, -1, axis=0), np.zeros(len(planar))])[:, 2].sum()
    return points if winding > 0 else points[::-1]


def ring(contour, count, phase):
    # The starting point follows the previous transported frame. Resampling by
    # perimeter retains thin or flattened cross sections without polar shrinkage.
    ordered = np.roll(contour, -phase, axis=0)
    loop = np.vstack((ordered, ordered[0]))
    d = polyline_distance(loop)
    measures = np.linspace(0, d[-1], count, endpoint=False)
    return np.column_stack([np.interp(measures, d, x) for x in loop.T])


def end_patch(adaptive, center, normal):
    """Clip the original adaptive polygons, splitting only touched quads."""
    points, quads, tris = adaptive
    d = (points - center) @ normal
    added, next_id = {}, len(points)
    out = [[], []]

    def clip(face):
        nonlocal next_id
        result = []
        for a, b in zip(face, np.roll(face, -1)):
            if d[a] >= 0:
                result.append(a)
            if (d[a] >= 0) == (d[b] >= 0):
                continue
            key = (min(a, b), max(a, b))
            if key not in added:
                p = points[a] + (points[b] - points[a]) * (d[a] / (d[a] - d[b]))
                added[key] = (next_id, p)
                next_id += 1
            result.append(added[key][0])
        if len(result) >= 3:
            out[4 - len(result)].append(result)

    for face in quads:
        if np.all(d[face] >= 0):
            out[0].append(face)
        elif np.any(d[face] >= 0):
            clip(face[[0, 1, 2]])
            clip(face[[0, 2, 3]])
    for face in tris:
        clip(face)
    directed = set()
    for face in out[0] + out[1]:
        for a, b in zip(face, np.roll(face, -1)):
            if (b, a) in directed:
                directed.remove((b, a))
            else:
                directed.add((a, b))
    outline = cycle(dict(directed))
    if len(outline) != len(directed) or np.any(outline < len(points)):
        raise ValueError("Adaptive transition does not have one current boundary")
    points = np.vstack((points, [p for _, p in added.values()]))
    quads, tris = np.asarray(out[0]).reshape(-1, 4), np.asarray(out[1]).reshape(-1, 3)
    used = np.unique(np.r_[quads.ravel(), tris.ravel()])
    return points[used], np.searchsorted(used, quads), np.searchsorted(used, tris), np.searchsorted(used, outline)


def join_rings(points, left, right, quads, tris):
    """Zip ordered rings using normalized perimeter with consistent winding."""
    left = np.roll(left, -np.argmin(np.linalg.norm(points[left] - points[right[0]], axis=1)))
    dl = polyline_distance(points[np.r_[left, left[0]]])
    dr = polyline_distance(points[np.r_[right, right[0]]])
    dl, dr = dl / dl[-1], dr / dr[-1]
    a, b = 0, 0
    while a < len(left) or b < len(right):
        i, j = left[a % len(left)], right[b % len(right)]
        if a < len(left) and b < len(right) and abs(dl[a + 1] - dr[b + 1]) < .02:
            quads.append([i, left[(a + 1) % len(left)], right[(b + 1) % len(right)], j])
            a, b = a + 1, b + 1
        elif b == len(right) or (a < len(left) and dl[a + 1] < dr[b + 1]):
            tris.append([i, left[(a + 1) % len(left)], j])
            a += 1
        else:
            tris.append([i, right[(b + 1) % len(right)], j])
            b += 1


def strip(anatomy, guide, stations, sides, caps):
    _, xyz, tangent, u, v = guide
    lp, lq, lt, le = caps[0]
    rp, rq, rt, re = caps[1]
    rings = []
    for i in stations[1:-1]:
        contour = cross_section(anatomy.source, xyz[i], tangent[i], u[i], v[i])
        if not rings:
            phase = np.argmin(np.linalg.norm(contour - xyz[i] - u[i] * anatomy.thin, axis=1))
            samples = ring(contour, sides, phase)
        else:
            # Compare the whole perimeter after transporting the previous
            # section into the new plane. This optimizes the seam without any
            # cross-section shrinkage or independent angle sorting.
            previous_frame = np.column_stack((u[previous], v[previous]))
            frame = np.column_stack((u[i], v[i]))
            target = ((rings[-1] - xyz[previous]) @ previous_frame) @ frame.T + xyz[i]
            close = np.argsort(np.linalg.norm(contour - target[0], axis=1), kind="stable")[:6]
            samples = min((ring(contour, sides, phase) for phase in close),
                          key=lambda points: np.square(points - target).sum())
        rings.append(samples)
        previous = i
    # Reproject interpolated ring vertices on the original mesh. The points
    # already lie on its section, so the displacement is at numerical scale.
    swept = nearest(anatomy.source, np.concatenate(rings))[0]
    points = np.vstack((lp, rp, swept))
    ids = np.arange(len(lp) + len(rp), len(points)).reshape(-1, sides)
    quads = [*lq, *(rq + len(lp))]
    tris = [*lt, *(rt + len(lp))]
    for a, b in zip(ids, ids[1:]):
        quads.extend(np.column_stack((a, np.roll(a, -1), np.roll(b, -1), b)))
    join_rings(points, le[::-1], ids[0], quads, tris)
    join_rings(points, ids[-1], re + len(lp), quads, tris)
    return points, np.asarray(quads, dtype="<u4"), np.asarray(tris, dtype="<u4"), len(swept)


def agreement(packed, guide, cuts=None):
    p, q, t = packed
    edges = np.vstack([np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel())) for f in (q, t)])
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    _, xyz, tangent, _, _ = guide
    mid = (p[a] + p[b]) * .5
    station = np.argmin(np.sum((mid[:, None] - xyz[None])**2, axis=2), axis=1)
    keep = np.ones(len(a), dtype=bool) if cuts is None else (
        (station >= cuts[0]) & (station <= cuts[1]))
    direction = p[b[keep]] - p[a[keep]]
    weights = np.linalg.norm(direction, axis=1)
    alignment = np.clip(np.abs(np.einsum("ij,ij->i", unit(direction), tangent[station[keep]])), 0, 1)
    angle = np.degrees(np.minimum(np.arccos(alignment), np.arcsin(alignment)))
    return dict(angle_mean=float(np.average(angle, weights=weights)),
                aligned_15=float(weights[angle <= 15].sum() / weights.sum()))


def diagnosis(anatomy, packed, seconds):
    record = metrics(anatomy, packed, seconds)[0]
    mesh = mesh_at(*packed)
    _, _, ref = nearest(anatomy.source, mesh.triangles_center)
    normal_dot = np.einsum("ij,ij->i", mesh.face_normals, anatomy.source.face_normals[ref])
    record["opposing_normals"] = int(np.count_nonzero(normal_dot < -.20))
    return record


def preserves(anatomy, candidate, record, baseline):
    return (anatomy.accepts(mesh_at(*candidate), dict((k, record[k]) for k in anatomy.topology), record)
            and record["self_intersections"] <= baseline["self_intersections"]
            and record["opposing_normals"] <= baseline["opposing_normals"]
            and record["ratio_p95"] <= max(1.15 * baseline["ratio_p95"], baseline["ratio_p95"] + .5)
            and record["p95_mm"] <= baseline["p95_mm"] + .15
            and record["max_sample_mm"] <= baseline["max_sample_mm"] + .30
            and record["thickness_p90"] <= max(.10, 1.4 * baseline["thickness_p90"])
            and record["thickness_missing"] <= baseline["thickness_missing"] + 3)


def design(source, adaptive, adaptive_seconds):
    start = perf_counter()
    origin, frame, spectrum = surface_frame(source)
    local = lambda p: np.round((p - origin) @ frame, decimals=10)
    anatomy = Anatomy(trimesh.Trimesh(local(source.vertices), source.faces, process=False))
    packed = (local(adaptive[0]), *adaptive[1:])
    guide = center_guide(anatomy)
    analysis_seconds = perf_counter() - start
    baseline = diagnosis(anatomy, packed, adaptive_seconds)
    start = perf_counter()
    s, xyz, tangent, u, v = guide
    sections = {}
    for i in range(12, 229):
        try:
            sections[i] = cross_section(anatomy.source, xyz[i], tangent[i], u[i], v[i])
        except ValueError:
            continue
    runs = np.split(np.asarray(list(sections)), np.flatnonzero(np.diff(list(sections)) != 1) + 1)
    windows = []
    for run in sorted(runs, key=len, reverse=True):
        if len(run) < 40:
            continue
        # Try the longest regular interval first, inset when transition geometry
        # or an abrupt change of cross section breaks the anatomical gates.
        for inset in (.08, .16, .24):
            margin = max(3, round(len(run) * inset))
            for shift in (0, 2, -2):
                windows.append((run[margin + shift], run[-1 - margin + shift]))
    failures = {}
    mesh = anatomy.source
    centers = mesh.triangles_center
    nearby = cKDTree(xyz).query(centers)[1]
    area_by_station = np.bincount(nearby, weights=mesh.area_faces, minlength=len(s))
    bend_by_station = np.bincount(nearby, weights=mesh.area_faces * anatomy.bend, minlength=len(s))
    kernel = np.array([1., 2., 3., 2., 1.])
    detail = np.convolve(bend_by_station, kernel, "same") / np.maximum(
        np.convolve(area_by_station, kernel, "same"), 1e-14)
    for left, right in windows:
        try:
            caps = (end_patch(packed, xyz[left], -tangent[left]),
                    end_patch(packed, xyz[right], tangent[right]))
        except ValueError as error:
            failures[str(error)] = failures.get(str(error), 0) + 1
            continue
        ids = np.arange(left, right + 1)
        perimeters = np.asarray([polyline_distance(np.r_[sections[i], sections[i][:1]])[-1] for i in ids])
        bend = np.linalg.norm(np.gradient(tangent[ids], s[ids], axis=0), axis=1)
        area = float(np.trapezoid(perimeters, s[ids]))
        fraction = min(1., area / source.area)
        # Existing adaptive density supplies a grid spacing in metres. Locally
        # redistribute arc-length stations using bend and contour size change.
        spacing = np.sqrt(area / max(30, fraction * len(packed[0])))
        rate = 1 + np.clip(bend * spacing * 2, 0, .8)
        rate += np.clip(np.abs(np.gradient(np.log(perimeters), s[ids])) * spacing, 0, .65)
        rate += np.clip(detail[ids] - np.median(detail[ids]), 0, .45)
        weighted = np.r_[0., np.cumsum(np.diff(s[ids]) * (rate[:-1] + rate[1:]) / 2)]
        grids = set()
        for longitudinal, transverse in ((.8, 1.), (1., 1.), (.85, 1.25), (1.0, 1.45),
                                          (1.25, 1.25), (1.15, 1.65), (1.55, 1.65), (1.65, 1.8)):
            count = int(np.clip(round(weighted[-1] * longitudinal / spacing), 6, 95))
            sides = int(np.clip(round(np.median(perimeters) * transverse / spacing), 8, 40))
            grids.add((count, sides))
        for count, sides in sorted(grids, key=lambda g: (g[0] * g[1], g)):
            stations = np.unique(np.round(np.interp(np.linspace(0, weighted[-1], count), weighted, ids)).astype(int))
            try:
                p, q, t, swept = strip(anatomy, guide, stations, sides, caps)
            except ValueError as error:
                failures[str(error)] = failures.get(str(error), 0) + 1
                continue
            candidate = (p, q, t)
            record = diagnosis(anatomy, candidate, None)
            if not preserves(anatomy, candidate, record, baseline):
                for key in ("boundary", "nonmanifold", "winding", "degenerate", "self_intersections",
                            "p95_mm", "max_sample_mm", "thickness_p90", "volume_change", "ratio_p95",
                            "opposing_normals"):
                    failures[key] = record[key]
                continue
            angular = [agreement(geom, guide, (left, right)) for geom in (packed, candidate)]
            if angular[1]["angle_mean"] >= angular[0]["angle_mean"]:
                failures["alignment"] = angular
                continue
            elapsed = analysis_seconds + perf_counter() - start
            return dict(mesh=(p @ frame.T + origin, q, t), guide=guide, cuts=[int(left), int(right)],
                        stations=stations, sides=sides, swept=swept, seconds=elapsed,
                        origin=origin, frame=frame, spectrum=spectrum, alignment=angular,
                        rejected=failures, status="hybrid")
    return dict(mesh=adaptive, guide=guide, cuts=None, stations=[], sides=0, swept=0,
                seconds=analysis_seconds + perf_counter() - start, origin=origin, frame=frame,
                spectrum=spectrum, alignment=[agreement(packed, guide)] * 2,
                rejected=failures, status="adaptive-fallback")


def read_atlas_part(root, case):
    atlas = root / "bone_lab_v2"
    adaptive = root / "bone_lab_adaptive"
    group, label = CASES[case]
    manifest = json.loads((atlas / "manifest.json").read_text(encoding="utf-8"))["groups"][group]
    report = json.loads((adaptive / "comparison.json").read_text(encoding="utf-8"))["groups"][group]
    versions = []
    for i in range(4):
        path = (atlas / manifest["levels"][i]["file"]) if i < 3 else adaptive / report["file"]
        counts = np.asarray([[report["elements"][name]["versions"][i][key]
                             for key in ("vertices", "quads", "triangle_faces")]
                            for name in manifest["source_parts"]])
        index = manifest["source_parts"].index(label)
        p, q, t = counts[:index].sum(axis=0)
        pn, qn, tn = counts[index]
        xyz, quad, tri = unpack(path)
        quad, tri = quad[q:q + qn], tri[t:t + tn]
        if any(np.any((faces < p) | (faces >= p + pn)) for faces in (quad, tri)):
            raise ValueError(f"{label}: stored component has out-of-range face indices")
        first_vertex = np.uint32(p)
        versions.append((xyz[p:p + pn] + manifest["offset"], quad - first_vertex, tri - first_vertex))
    center = (versions[0][0].min(axis=0) + versions[0][0].max(axis=0)) / 2
    if case == "humerus":
        center = np.asarray(manifest["offset"])
    return versions, center, report["elements"][label]["versions"][3]["seconds"]


def guides_data(result, center, source):
    s, xyz, tangent, u, v = result["guide"]
    frame = result["frame"]
    origin = result["origin"]
    to_local = lambda p: np.round(p @ frame.T + origin - center, 8).tolist()
    principal = (source.vertices - origin) @ frame[:, 0]
    local_xyz = (source.vertices - origin) @ frame
    sections = []
    # Keep visual diagnostics legible even when the mesh uses many stations.
    stations = list(result["stations"])
    step = max(1, len(stations) // 20)
    local = trimesh.Trimesh(np.round(local_xyz, 10), source.faces, process=False)
    for i in stations[::step]:
        contour = cross_section(local, xyz[i], tangent[i], u[i], v[i])
        points = ring(contour, 36, 0)
        sections.append(to_local(np.vstack((points, points[0]))))
    return dict(axis=to_local(np.array([[principal.min(), 0, 0], [principal.max(), 0, 0]])),
                secondary_directions=frame[:, 1:].T.tolist(), curve=to_local(xyz[::3]),
                sections=sections, curve_length_mm=float(s[-1] * 1000))


def rotate_check(source, adaptive, expected, adaptive_seconds):
    outcomes = []
    for angles in ([37, 22, -61], [-103, 78, 123]):
        rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        translation = np.array([.25, -.1, .07])
        transform = lambda p: p @ rotation.T + translation
        changed = trimesh.Trimesh(transform(source.vertices), source.faces, process=False)
        result = design(changed, (transform(adaptive[0]), *adaptive[1:]), adaptive_seconds)
        p, q, t = result["mesh"]
        p0, q0, t0 = expected["mesh"]
        same = np.array_equal(q, q0) and np.array_equal(t, t0)
        error = float(np.linalg.norm((p - translation) @ rotation - p0, axis=1).max() * 1000) if same else None
        if not same or error > .002:
            raise ValueError(f"Rotation changed AFR geometry: {angles}, {error}")
        outcomes.append(dict(euler_degrees=angles, exact_connectivity=same, max_vertex_delta_mm=error))
    return outcomes


def run(args):
    index = json.loads((args.assets / "bone_lab_v2/source-index.json").read_text(encoding="utf-8-sig"))
    report = {}
    for case in args.cases:
        _, label = CASES[case]
        source = read_component(args.source / (label + ".obj"), index["parts"][label]["sha256"])
        variants, center, seconds = read_atlas_part(args.assets, case)
        result = design(source, variants[3], seconds)
        print(case, result["status"], result["cuts"], result["alignment"], result["rejected"], flush=True)
        checked = rotate_check(source, variants[3], result, seconds) if not args.quick else []
        anatomy = Anatomy(source)
        versions = []
        for i, (p, q, t) in enumerate([*variants, result["mesh"]]):
            local = (p - center).astype("<f4")
            model = (local.astype(float) + center, q, t)
            stat = diagnosis(anatomy, model, [None, None, None, seconds, result["seconds"]][i])
            versions.append(dict(stat, source_components=1, polygons=len(q) + len(t)))
            if case == "rib" or i == 4:
                delta = nearest(source, model[0])[1]
                filename = f"{case}-{i}.kafmesh"
                pack(args.output, filename, local, delta, q.astype("<u4"), t.astype("<u4"))
                stored = unpack(args.output / filename)
                if not all(np.array_equal(a, b) for a, b in zip(stored, (local, q, t))):
                    raise ValueError(f"{filename}: binary round-trip changed mesh")
        baseline, new = versions[3:]
        if not preserves(anatomy, result["mesh"], new, baseline):
            raise ValueError(f"{case}: packed mesh failed AFR checks")
        report[case] = dict(label=label, offset=center.tolist(), levels=versions,
                            guides=guides_data(result, center, source), status=result["status"],
                            swept_vertices=result["swept"], sides=result["sides"],
                            stations=len(result["stations"]), pca_fraction=result["spectrum"].tolist(),
                            cut_arclength_mm=None if result["cuts"] is None else
                            (result["guide"][0][result["cuts"]] * 1000).tolist(),
                            angular_core=result["alignment"], rotations=checked)
    (args.output / "experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--quick", action="store_true", help="Skip the two rigid transformations")
    args = parser.parse_args()
    args.output.mkdir()
    run(args)


if __name__ == "__main__":
    main()
