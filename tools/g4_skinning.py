"""Measure raw skinning captured by the KTF viewer, without contacting the solver."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from g3_shell_stages import intersections, topology


def matrices(rows, columns):
    return np.asarray(rows, dtype=np.float64).reshape(-1, columns, columns).transpose(0, 2, 1)


def bind_metrics(rig, edges, shoulder):
    nodes = {joint["node"]: matrices(joint["bind_world"], 4)[0] for joint in rig["joints"]}
    singular = nonrigid = unweighted = 0
    bind_error = weight_error = 0.
    weights = []
    for mesh in rig["meshes"]:
        slot = None
        if mesh["skin"] is not None:
            skin = rig["skins"][mesh["skin"]]
            inv = matrices(skin["inverse_bind"], 4)
            palette = np.asarray([nodes[j] for j in skin["joints"]]) @ inv
            bases = palette[:, :3, :3]
            determinant = np.linalg.det(bases)
            singular += np.count_nonzero(np.abs(determinant) < 1e-10)
            scale2 = np.einsum("ni,ni->n", bases[:, :, 0], bases[:, :, 0])
            with np.errstate(invalid="ignore", divide="ignore"):
                gram = (bases.transpose(0, 2, 1) @ bases) / scale2[:, None, None]
            nonrigid += np.count_nonzero((determinant <= 0.) |
                                         (np.max(np.abs(gram - np.eye(3)), axis=(1, 2)) >= 2e-4))
            reference = matrices(mesh["bind_world"], 4)[0]
            used = sorted({slot for row in mesh["weights"] for slot, _ in row})
            if used:
                bind_error = max(bind_error, np.max(np.abs(palette[used] - reference)))
            if shoulder in skin["joints"]:
                slot = skin["joints"].index(shoulder)
        for row in mesh["weights"]:
            if row:
                weight_error = max(weight_error, abs(sum(w for _, w in row) - 1.))
            else:
                unweighted += 1
            weights.append(next((w for joint, w in row if joint == slot), 0.))
    weights = np.asarray(weights)
    return {"maximum_bind_residual": float(bind_error), "singular_palette_entries": int(singular),
            "nonrigid_palette_entries": int(nonrigid), "unweighted_vertices": int(unweighted),
            "maximum_normalization_error": weight_error, "maximum_shoulder_weight_jump":
                float(np.max(np.abs(weights[edges[:, 0]] - weights[edges[:, 1]])))}


def load_capture(path):
    rig = json.loads((path / "rig.json").read_text(encoding="utf-8"))
    rest = np.fromfile(path / "rest.f32", dtype="<f4").reshape(-1, 3).astype(float)
    faces = np.asfortranarray(np.fromfile(path / "faces.u32", dtype="<u4").reshape(-1, 3), dtype=np.int32)
    points = np.memmap(path / "positions.f32", dtype="<f4", mode="r").reshape(-1, len(rest), 3)
    frames = [json.loads(line) for line in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(frames) != len(points):
        raise ValueError("Frame count mismatch")
    return rig, rest, faces, points, frames


def analyze(path):
    rig, rest, faces, frames, records = load_capture(path)
    edges, _ = topology(faces)
    i, j = edges.T
    length = np.linalg.norm(rest[i] - rest[j], axis=1)
    use_edges = length > 1e-7 * np.linalg.norm(np.ptp(rest, axis=0))
    a, b, c = faces.T
    rb, rc = rest[b] - rest[a], rest[c] - rest[a]
    basis_x = np.linalg.norm(rb, axis=1)
    rest_twice_area = np.linalg.norm(np.cross(rb, rc), axis=1)
    valid = (basis_x > 1e-9) & (rest_twice_area > 1e-12)
    rb, rc, area = rb[valid], rc[valid], rest_twice_area[valid]
    x = basis_x[valid]
    uv = np.einsum("ij,ij->i", rb, rc) / x
    rows = []
    for frame, record in zip(frames, records):
        frame = frame.astype(float)
        ratios = np.linalg.norm(frame[i] - frame[j], axis=1)[use_edges] / length[use_edges]
        e1, e2 = (frame[b] - frame[a])[valid], (frame[c] - frame[a])[valid]
        area_ratio = np.linalg.norm(np.cross(e1, e2), axis=1) / area
        dx = e1 / x[:, None]
        dy = (e2 - uv[:, None] * dx) / (area / x)[:, None]
        trace = np.sum(dx**2 + dy**2, axis=1)
        discriminant = np.sqrt(np.maximum(0., trace**2 - 4 * area_ratio**2))
        maximum = np.sqrt((trace + discriminant) * .5)
        minimum = np.divide(area_ratio, maximum, out=np.zeros_like(maximum), where=maximum > 0.)
        kinds = Counter(kind for kind, _ in intersections(frame, faces, edges).values())
        rows.append({"frame": record["frame"], "stage": record["stage"], "pose": record["pose"],
                     "skinning_ms": record["ms"], "proper": kinds["proper"],
                     "boundary": kinds["boundary_or_near_endpoint"], "edge_max": float(ratios.max()),
                     "edge_mean": float(ratios.mean()), "edge_min": float(ratios.min()),
                     "triangle_area_p05": float(np.percentile(area_ratio, 5)),
                     "triangle_area_p95": float(np.percentile(area_ratio, 95)),
                     "triangle_stretch_p95": float(np.percentile(maximum, 95)),
                     "triangle_compression_p05": float(np.percentile(minimum, 5)),
                     "near_degenerate": int(np.count_nonzero(minimum < 1e-4)),
                     "posed_vs_rest_rms": float(np.sqrt(np.mean(np.sum((frame - rest)**2, axis=1))))})
    return {"capture": path.name, "vertices": len(rest), "triangles": len(faces),
            "rest_crossings": sum(k == "proper" for k, _ in intersections(rest, faces, edges).values()),
            "unusable_rest_triangles": int(np.count_nonzero(~valid)),
            "bind": bind_metrics(rig, edges, rig.get("audit_shoulder",
                next((j["node"] for j in rig["joints"] if j["name"] == "upper_arm.L"), None))),
            "wrapped_pose_rms": float(np.sqrt(np.mean(np.sum((frames[0]-frames[12])**2, axis=1))))
                if records[12]["pose"] == [360., 0., 0.] else None,
            "frames": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    result = [analyze(path) for path in args.captures]
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    with args.output.with_suffix(".csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["capture", *result[0]["frames"][0].keys()])
        writer.writeheader()
        for run in result:
            writer.writerows({"capture": run["capture"], **row} for row in run["frames"])
