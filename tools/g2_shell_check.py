"""Sample whole-shell self-intersections without KTF collision masks."""
import argparse
import json
from pathlib import Path

import ipctk as ipc
import numpy as np


def count_crossings(points, faces, edges):
    phase = ipc.LBVH()
    vertices = np.asfortranarray(points, dtype=np.float64)
    phase.build(vertices, edges, faces, 0.0)
    proper, boundary = 0, 0
    for candidate in phase.detect_edge_face_candidates():
        a, b = vertices[edges[candidate.edge_id]]
        c, d, e = vertices[faces[candidate.face_id]]
        hit, u, v, t = ipc.edge_triangle_intersection(a, b, c, d, e)
        if hit:
            if np.isfinite([u, v, t]).all() and min(u, v, 1 - u - v, t, 1 - t) > 1e-7:
                proper += 1
            else:
                boundary += 1
    return {"proper_edge_face": proper, "boundary_or_degenerate": boundary}


def inspect(source, baseline, destination, topology=None):
    topology = topology or source
    rest = np.fromfile(topology / "rest.f32", dtype="<f4").reshape(-1, 3)
    faces = np.fromfile(topology / "faces.u32", dtype="<u4").reshape(-1, 3)
    faces = np.asfortranarray(faces, dtype=np.int32)
    if not len(faces) or faces.max() >= len(rest):
        raise ValueError("Captured topology unavailable or invalid")
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.asfortranarray(np.unique(np.sort(edges, axis=1), axis=0), dtype=np.int32)
    records = {"rest": count_crossings(rest, faces, edges), "frames": []}
    states = {
        name: np.memmap(folder / "positions.f32", mode="r", dtype="<f4").reshape(-1, len(rest), 3)
        for name, folder in (("baseline", baseline), ("experiment", source))
    }
    for frame in (0, 25, 36, 129, 143):
        records["frames"].append({
            "frame": frame,
            **{name: count_crossings(data[frame], faces, edges)
               for name, data in states.items() if frame < len(data)},
        })
    with destination.open("x", encoding="utf-8") as target:
        json.dump(records, target, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--topology", type=Path)
    args = parser.parse_args()
    inspect(args.capture, args.baseline, args.output, args.topology)
