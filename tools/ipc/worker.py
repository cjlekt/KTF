"""Native IPC through the official Windows wheel, hosted by a persistent worker."""
import json
import sys
from time import perf_counter

import ipctk as ipc
import numpy as np
from scipy.sparse import coo_matrix, diags, eye, kron
from scipy.sparse.linalg import cg


class Tissue:
    def __init__(self, data):
        self.rest = np.asarray(data["rest"], dtype=float)
        faces = data["chest"] + data["limb"]
        edges = sorted({tuple(sorted((a, b))) for face in faces
                        for a, b in zip(face, (*face[1:], face[0]))})
        self.used = np.asarray(sorted({i for face in faces for i in face}), dtype=int)
        remap = {i: j for j, i in enumerate(self.used)}
        self.dofs = (3 * self.used[:, None] + np.arange(3)).ravel()
        self.mesh = ipc.CollisionMesh(
            self.rest[self.used],
            np.asarray([[remap[i] for i in edge] for edge in edges], dtype=np.int32),
            np.asarray([[remap[i] for i in face] for face in faces], dtype=np.int32),
        )
        group = np.zeros(len(self.rest), dtype=np.int32)
        group[np.asarray(data["chest"]).ravel()] = 1
        group[np.asarray(data["limb"]).ravel()] = 2
        # KTF-DESIGN: reuse the two anatomical patches and seam exclusions.
        excluded = {(remap[a], remap[b]): False for a, b in data["links"]
                    if a in remap and b in remap}
        self.mesh.can_collide = (
            ipc.make_vertex_patches_filter(group[self.used])
            & ipc.make_sparse_filter(excluded, True)
        )
        self.positions = np.asarray(data["start"], dtype=float)
        self.previous = self.positions.copy()
        self.broad = ipc.LBVH()
        if ipc.has_intersections(self.mesh, self.positions[self.used], self.broad):
            raise ValueError("IPC starting patches intersect")
        mobility = np.asarray(data["mobility"], dtype=float)
        self.anchor = 0.8 / mobility
        self.inertia = 0.20 / mobility
        self.dimension = 3 * len(self.rest)
        links = np.asarray(data["links"], dtype=int)
        a, b = links.T
        # Local differential coordinates linearize stretch, shear and anatomical support
        # around the requested skinned shape. KTF mobility sets the anchor stiffness.
        axis = self.rest[b] - self.rest[a]
        length = np.linalg.norm(axis, axis=1)
        measured = length > 0.008
        self.strain_a, self.strain_b = a[measured], b[measured]
        self.strain_limit = 2.5 * length[measured]
        stiffness = 2.0 * (1.0 + 0.35 * np.abs(axis[:, 1]) / np.maximum(length, 1e-6))
        self.material = coo_matrix(
            (np.tile(stiffness, 4) * np.repeat([1., 1., -1., -1.], len(a)),
             (np.r_[a, b, a, b], np.r_[a, b, b, a])),
            shape=(len(self.rest), len(self.rest)),
        ).tocsr()
        self.hessian = kron(self.material + diags(self.anchor + self.inertia),
                            eye(3), format="csr")
        self.barrier = ipc.BarrierPotential(0.012, 3500.0)

    def strain(self, x):
        edge = x[self.strain_b] - x[self.strain_a]
        length = np.linalg.norm(edge, axis=1)
        active = length > self.strain_limit
        excess = length[active] - self.strain_limit[active]
        return self.strain_a[active], self.strain_b[active], edge[active] / length[active, None], excess

    def terms(self, x, support, prediction):
        delta = x - support
        elastic_gradient = self.material @ delta + self.anchor[:, None] * delta
        momentum = x - prediction
        normal = ipc.NormalCollisions()
        normal.build(self.mesh, x[self.used], 0.012, broad_phase=self.broad)
        energy = 0.5 * (np.sum(delta * elastic_gradient)
                        + np.sum(self.inertia[:, None] * momentum**2))
        strain = self.strain(x)
        energy += 60.0 * (strain[3] @ strain[3])
        return energy + self.barrier(normal, self.mesh, x[self.used]), elastic_gradient, momentum, normal, strain

    def advance(self, target):
        started = perf_counter()
        support = np.asarray(target, dtype=float)
        if support.shape != self.positions.shape or not np.isfinite(support).all():
            raise ValueError("Invalid support")
        last = self.positions
        prediction = last + (last - self.previous) * 0.5
        x = last.copy()
        accepted = 0
        for _ in range(16):
            energy, elastic, momentum, normal, strain = self.terms(x, support, prediction)
            a, b, axis, excess = strain
            gradient = elastic + self.inertia[:, None] * momentum
            force = 120.0 * excess[:, None] * axis
            np.add.at(gradient, a, -force)
            np.add.at(gradient, b, force)
            gradient = gradient.ravel()
            gradient[self.dofs] += self.barrier.gradient(normal, self.mesh, x[self.used]).ravel()
            if np.max(np.abs(gradient)) < 1e-5:
                break
            contact_hessian = self.barrier.hessian(
                normal, self.mesh, x[self.used], ipc.PSDProjectionMethod.CLAMP).tocoo()
            hessian = self.hessian + coo_matrix(
                (contact_hessian.data, (self.dofs[contact_hessian.row], self.dofs[contact_hessian.col])),
                shape=self.hessian.shape)
            # Gauss–Newton stiffness for the rest-length stretch penalty.
            dofs = (3 * np.column_stack((a, b))[:, :, None] + np.arange(3)).reshape(-1, 6)
            jacobian = coo_matrix(
                (np.column_stack((-axis, axis)).ravel(),
                 (np.repeat(np.arange(len(a)), 6), dofs.ravel())),
                shape=(len(a), self.dimension)).tocsr()
            hessian += 120.0 * (jacobian.T @ jacobian)
            diagonal = hessian.diagonal()
            direction, _ = cg(hessian, -gradient, rtol=0.02, maxiter=35,
                              M=diags(1.0 / diagonal))
            slope = gradient @ direction
            if not np.isfinite(slope) or slope >= 0.0:
                break
            direction = direction.reshape(-1, 3)
            alpha = ipc.compute_collision_free_stepsize(
                self.mesh, x[self.used], (x + direction)[self.used], broad_phase=self.broad)
            for _ in range(12):
                if alpha < 1e-10:
                    break
                trial = x + alpha * direction
                candidate, *_ = self.terms(trial, support, prediction)
                if candidate <= energy + 1e-4 * alpha * slope:
                    x = trial
                    accepted += 1
                    break
                alpha *= 0.5
            else:
                break
            if alpha < 1e-10:
                break
        # Validate the representation consumed by the f32 rendering and skin paths.
        x = x.astype(np.float32).astype(float)
        if not np.isfinite(x).all() or ipc.has_intersections(self.mesh, x[self.used], self.broad):
            raise ValueError("IPC result rejected; checkpoint retained")
        normal = ipc.NormalCollisions()
        normal.build(self.mesh, x[self.used], 0.012, broad_phase=self.broad)
        gap = float(np.sqrt(normal.compute_minimum_distance(self.mesh, x[self.used]))) if len(normal) else None
        self.previous, self.positions = last, x
        return {"positions": x.tolist(), "iterations": accepted, "contacts": len(normal), "gap": gap,
                "target_rms": float(np.sqrt(np.mean(np.sum((x-support)**2, axis=1)))),
                "ms": (perf_counter() - started) * 1000}


def serve():
    solver = None
    for line in sys.stdin:
        try:
            data = json.loads(line)
            if "rest" in data:
                solver = Tissue(data)
                reply = {"ready": True}
            elif solver is not None:
                reply = solver.advance(data["target"])
            else:
                raise ValueError("Initialize IPC topology first")
        except (ValueError, KeyError, RuntimeError, FloatingPointError) as error:
            reply = {"error": str(error)}
        print("KTF_IPC " + json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    serve()
