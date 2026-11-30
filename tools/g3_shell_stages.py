"""Trace whole-shell edge/face intersections across captured KTF geometry stages."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import ipctk as ipc
import numpy as np


def topology(faces):
    incidences = defaultdict(set)
    for i, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            incidences[tuple(sorted((int(a), int(b))))].add(i)
    edges = np.asfortranarray(sorted(incidences), dtype=np.int32)
    return edges, [incidences[tuple(pair)] for pair in edges]


def intersections(points, faces, edges):
    vertices = np.asfortranarray(points, dtype=np.float64)
    phase = ipc.LBVH()
    phase.build(vertices, edges, faces, 0.0)
    found = {}
    tol = 1e-7  # dimensionless barycentric tolerance, independent of model scale
    for pair in phase.detect_edge_face_candidates():
        edge, face = pair.edge_id, pair.face_id
        a, b = vertices[edges[edge]]
        c, d, e = vertices[faces[face]]
        hit, u, v, t = ipc.edge_triangle_intersection(a, b, c, d, e)
        if not hit:
            continue
        area = np.linalg.norm(np.cross(d-c, e-c))
        max_sq = max(float(np.dot(d-c, d-c)), float(np.dot(e-c, e-c)))
        proper = np.isfinite([u, v, t]).all() and min(u, v, 1-u-v, t, 1-t) > tol
        if (np.dot(b-a, b-a) == 0 or area <= max_sq * 1e-12):
            kind, point = "degenerate", None
        elif proper:
            kind, point = "proper", (a+t*(b-a)).tolist()
        elif not np.isfinite(t):
            kind, point = "coplanar_or_undefined", None
        else:
            kind, point = "boundary_or_near_endpoint", (a+t*(b-a)).tolist()
        found[(edge, face)] = (kind, point)
    return found


def fixture():
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [.5, .5, -1],
                       [.5, .5, 1], [1, 1, 1]], dtype=float)
    faces = np.asfortranarray([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    edges, _ = topology(faces)
    both = intersections(points, faces, edges)
    assert any(kind == "proper" for kind, _ in both.values())
    assert all(not set(edges[e]) & set(faces[f]) for e, f in both)
    points[3:] += [0, 0, 3]
    assert not intersections(points, faces, edges)
    print("Whole-shell fixture: proper crossing, shared-index adjacency and separated shell checked")


def analyze(capture, report, selected):
    rest = np.fromfile(capture / "rest.f32", dtype="<f4").reshape(-1, 3)
    faces = np.asfortranarray(np.fromfile(capture / "faces.u32", dtype="<u4").reshape(-1, 3),
                              dtype=np.int32)
    edges, incident = topology(faces)
    meta = json.loads((capture / "shell-regions.json").read_text(encoding="utf-8"))
    patch = {tuple(sorted(ids)): key for key in ("chest_faces", "limb_faces") for ids in meta[key]}
    face_patch = [patch.get(tuple(sorted(ids))) for ids in faces]
    labels = meta["joint"]
    assert len(labels) == len(rest)
    stages = {stage: np.memmap(capture / filename, mode="r", dtype="<f4").reshape(-1, len(rest), 3)
              for stage, filename in (("skinning", "skinning.f32"), ("support", "support.f32"),
                                      ("accepted", "positions.f32"), ("visible", "visible.f32"))}
    rest_pairs = intersections(rest, faces, edges)
    rows, history = [], defaultdict(list)
    with (report / "shell-pairs.jsonl").open("x", encoding="utf-8") as output:
        for frame in (None, *selected):
            prior = {}
            earliest = {}
            for stage, points in ([("rest", rest)] if frame is None else
                                  [(name, state[frame]) for name, state in stages.items()]):
                current = rest_pairs if frame is None else intersections(points, faces, edges)
                counts = Counter()
                origins = Counter()
                for (edge, face), (kind, point) in current.items():
                    counts[kind] += 1
                    if kind == "proper":
                        if rest_pairs.get((edge, face), (None,))[0] == kind:
                            earliest.setdefault((edge, face), "rest")
                        origin = earliest.setdefault((edge, face), stage)
                        origins[origin] += 1
                        if stage == "accepted":
                            history[edge, face].append(frame)
                    else:
                        origin = None
                    vertex_ids = [*map(int, edges[edge]), *map(int, faces[face])]
                    edge_patches = sorted({face_patch[i] for i in incident[edge] if face_patch[i]})
                    output.write(json.dumps({
                        "frame": frame, "stage": stage, "edge": edge, "face": face,
                        "vertices": vertex_ids, "corner_positions": points[vertex_ids].tolist(),
                        "joint_labels": [labels[i] for i in vertex_ids],
                        "edge_patches": edge_patches, "face_patch": face_patch[face],
                        "type": kind, "point": point, "first_stage": origin,
                        "previous_stage_overlap": (edge, face) in prior,
                        "penetration_depth": None,
                    }, ensure_ascii=False) + "\n")
                rows.append({"frame": frame, "stage": stage, "counts": counts, "origin": origins})
                prior = current
    intervals = [{"edge": e, "face": f, "first_sample": hits[0], "last_sample": hits[-1],
                  "count": len(hits), "samples": hits} for (e, f), hits in sorted(history.items())]
    with (report / "shell-stages.json").open("x", encoding="utf-8") as output:
        json.dump({"frames": rows, "observed_history": intervals}, output, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path, nargs="?")
    parser.add_argument("report", type=Path, nargs="?")
    parser.add_argument("--frames", nargs="+", type=int, default=(0, 25, 36, 129, 143))
    args = parser.parse_args()
    fixture()
    if args.capture and args.report:
        analyze(args.capture, args.report, args.frames)
