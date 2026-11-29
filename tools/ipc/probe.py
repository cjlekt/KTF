"""KTF-025. Exercise the upstream IPC CPU kernels independently of the KTF solver."""
import json
from importlib.metadata import version
from time import perf_counter

import ipctk as ipc
import numpy as np


def mesh(vertices, faces):
    edges = sorted({tuple(sorted((a, b))) for f in faces
                    for a, b in zip(f, (*f[1:], f[0]))})
    return ipc.CollisionMesh(vertices, np.asarray(edges, dtype=np.int32).reshape(-1, 2),
                             np.asarray(faces, dtype=np.int32).reshape(-1, 3))


def audit_snapshot(path):
    """Audit KTF's anatomical patches, including an invalid starting pose."""
    data = json.loads(path.read_text(encoding="utf-8"))
    faces = data["chest"] + data["limb"]
    used = sorted({i for face in faces for i in face})
    remap = {old: new for new, old in enumerate(used)}
    start = np.asarray(data["start"])[used]
    goal = np.asarray(data["goal"])[used]
    collision_mesh = mesh(np.asarray(data["rest"])[used],
                          [tuple(remap[i] for i in f) for f in faces])
    groups = {i for f in data["chest"] for i in f}
    is_chest = np.asarray([i in groups for i in used])
    adjacent = {(min(remap[a], remap[b]), max(remap[a], remap[b])): False
                for a, b in data["adjacent"] if a in remap and b in remap and a != b}
    collision_mesh.can_collide = (
        ipc.make_vertex_patches_filter(is_chest.astype(np.int32))
        & ipc.make_sparse_filter(adjacent, True)
    )
    start_bad = ipc.has_intersections(collision_mesh, start, ipc.LBVH())
    goal_bad = ipc.has_intersections(collision_mesh, goal, ipc.LBVH())
    report = {"scenario": path.stem, "vertices": len(used), "faces": len(faces),
              "start_intersects": start_bad, "goal_intersects": goal_bad}
    step = None
    if not start_bad:
        contacts = ipc.NormalCollisions()
        contacts.build(collision_mesh, start, 0.005, broad_phase=ipc.LBVH())
        report["nearby_constraints"] = len(contacts)
        report["sampled_start_gap"] = float(np.sqrt(contacts.compute_minimum_distance(collision_mesh, start))) if len(contacts) else None
        candidates = ipc.Candidates()
        start_time = perf_counter()
        candidates.build(collision_mesh, start, goal, broad_phase=ipc.LBVH())
        narrow_start = perf_counter()
        step = candidates.compute_collision_free_stepsize(collision_mesh, start, goal)
        report.update(broad_ms=1000 * (narrow_start - start_time),
                      narrow_ms=1000 * (perf_counter() - narrow_start),
                      vf_candidates=len(candidates.fv_candidates),
                      ee_candidates=len(candidates.ee_candidates))
    report["step"] = step
    print(json.dumps(report, allow_nan=False))
    if step is not None:
        assert 0 <= step <= 1
        assert not ipc.has_intersections(collision_mesh, start + step * (goal - start), ipc.LBVH())


def probe():
    assert version("ipctk") == "1.6.1"
    ccd = ipc.TightInclusionCCD()
    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    point = np.array([0.25, 0.25, 0.125])
    hit, time = ccd.point_triangle_ccd(point, *triangle, point * [1, 1, -1], *triangle)
    assert hit and 0 < time <= 0.5
    assert not ccd.point_triangle_ccd(point, *triangle, point * [1, 1, 0.9], *triangle)[0]
    edge_start = np.array([[-1., 0., 0.], [1., 0., 0.], [0., -1., .25], [0., 1., .25]])
    edge_end = edge_start.copy()
    edge_end[2:, 2] *= -1
    hit_edge, edge_time = ccd.edge_edge_ccd(*edge_start, *edge_end)
    assert hit_edge and 0 < edge_time <= 0.5
    print(f"ipctk {version('ipctk')}, vertex-face TOI {time:.9f}, edge-edge TOI {edge_time:.9f}")

    # Three patches exercise simultaneous contacts and deforming-face CCD.
    start = np.vstack((triangle, triangle + [0.10, 0.10, 0.08],
                       triangle + [0.05, 0.10, -0.12]))
    faces = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    collision_mesh = mesh(start, faces)
    goal = start.copy()
    goal[3:, 0] += 0.04
    goal[3:6, 2] += [-0.20, -0.24, -0.28]
    goal[6:, 2] += [0.28, 0.33, 0.37]
    assert not ipc.has_intersections(collision_mesh, start, ipc.LBVH())
    assert not ipc.is_step_collision_free(collision_mesh, start, goal, broad_phase=ipc.LBVH())
    step = ipc.compute_collision_free_stepsize(collision_mesh, start, goal, broad_phase=ipc.LBVH())
    assert 0 < step < 0.5
    accepted = start + step * (goal - start)
    assert not ipc.has_intersections(collision_mesh, accepted, ipc.LBVH())
    # Parallel displacement tests unrestricted sliding with positive distance.
    slide = start.copy()
    slide[3:6, 0] += 0.2
    assert ipc.compute_collision_free_stepsize(
        collision_mesh, start, slide, broad_phase=ipc.LBVH()) == 1.0

    collisions = ipc.NormalCollisions()
    barrier = ipc.BarrierPotential(0.18, 1.0)
    collisions.build(collision_mesh, start, 0.18, broad_phase=ipc.LBVH())
    energy = barrier(collisions, collision_mesh, start)
    gradient = barrier.gradient(collisions, collision_mesh, start)
    hessian = barrier.hessian(collisions, collision_mesh, start)
    assert len(collisions) > 1 and energy > 0 and np.linalg.norm(gradient) > 0
    assert np.isfinite(gradient).all() and np.isfinite(hessian.data).all()
    closer = start.copy()
    closer[3:6, 2] -= 0.02
    close_collisions = ipc.NormalCollisions()
    close_collisions.build(collision_mesh, closer, 0.18, broad_phase=ipc.LBVH())
    assert barrier(close_collisions, collision_mesh, closer) > energy

    tangential = ipc.TangentialCollisions()
    tangential.build(collision_mesh, start, collisions, barrier, 0.3)
    friction = ipc.FrictionPotential(1e-3)
    velocity = slide - start
    dissipative = friction(tangential, collision_mesh, velocity)
    assert dissipative > friction(tangential, collision_mesh, np.zeros_like(start))
    print(f"deforming patches step {step:.9f}; slide 1.0; contacts {len(collisions)}; "
          f"barrier {energy:.9g}; friction potential {dissipative:.9g}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="*", type=Path)
    args = parser.parse_args()
    probe()
    for snapshot in args.snapshots:
        audit_snapshot(snapshot)
