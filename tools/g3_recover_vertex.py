"""Make a separate rest-position copy for one verified vertex/triangle tangle."""
import argparse
import json
from pathlib import Path

import numpy as np

from g3_shell_stages import intersections, topology


def recover(capture, output):
    rest = np.fromfile(capture / "rest.f32", dtype="<f4").reshape(-1, 3)
    faces = np.asfortranarray(np.fromfile(capture / "faces.u32", dtype="<u4").reshape(-1, 3),
                              dtype=np.int32)
    edges, _ = topology(faces)
    hits = intersections(rest, faces, edges)
    if not hits or any(kind != "proper" for kind, _ in hits.values()):
        raise ValueError("Expected a set of isolated proper intersections")
    targets = {f for _, f in hits}
    shared = set.intersection(*(set(edges[e]) for e, _ in hits))
    if len(targets) != 1 or len(shared) != 1:
        raise ValueError("The intersections have no single common vertex and opposing face")
    vertex = int(next(iter(shared)))
    face = next(iter(targets))
    a, b, c = rest[faces[face]].astype(float)
    normal = np.cross(b-a, c-a)
    normal /= np.linalg.norm(normal)
    endpoints = sorted({int(i) for e, _ in hits for i in edges[e]} - {vertex})
    signed = (rest[endpoints]-a) @ normal
    side = np.sign(signed[0])
    if side == 0 or np.any(signed * side <= 0) or (rest[vertex]-a) @ normal * side >= 0:
        raise ValueError("The incident edges do not cross the plane in a common direction")

    # Overcome rounding only; this clearance is not a contact offset.
    padding = 8 * np.spacing(np.max(np.abs(rest[faces[face]])))
    updated = rest.copy()
    updated[vertex] = rest[vertex] + (side * padding - (rest[vertex]-a) @ normal) * normal
    fan = faces[np.any(faces == vertex, axis=1)]
    before, after = rest[fan].astype(float), updated[fan].astype(float)
    old_normals = np.cross(before[:, 1]-before[:, 0], before[:, 2]-before[:, 0])
    new_normals = np.cross(after[:, 1]-after[:, 0], after[:, 2]-after[:, 0])
    if np.any(np.sum(old_normals * new_normals, axis=1) <= 0):
        raise ValueError("The change would flip an incident face")
    incident = edges[np.any(edges == vertex, axis=1)]
    lengths = lambda points: np.linalg.norm(points[incident[:, 0]]-points[incident[:, 1]], axis=1)
    error = float(np.max(np.abs(lengths(updated) / lengths(rest) - 1)))
    if not np.isfinite(error) or error > .05 or intersections(updated, faces, edges):
        raise ValueError("The repaired copy did not pass full topology and geometry checks")

    output.mkdir()
    (output / "rest-before.f32").write_bytes(rest.tobytes())
    (output / "rest-after.f32").write_bytes(updated.tobytes())
    (output / "repair.json").write_text(json.dumps({
        "vertex": vertex, "opposing_face": face, "before_hits": len(hits), "after_hits": 0,
        "displacement": float(np.linalg.norm(updated[vertex]-rest[vertex])),
        "maximum_relative_change_incident_edges": error, "preserved_faces": len(faces),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    recover(args.capture, args.output)
