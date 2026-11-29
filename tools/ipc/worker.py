"""Native IPC through the official Windows wheel, hosted by a persistent worker."""
import json
import os
import sys
from time import perf_counter

import ipctk as ipc
import numpy as np
from scipy.sparse import coo_matrix, diags, eye, kron
from scipy.sparse.linalg import cg

if "__file__" in globals():
    from local_volume import LocalVolume
    from memory_probe import memory_marks


class Tissue:
    def __init__(self, data):
        self.rest = np.asarray(data["rest"], dtype=float)
        self.experimental = data.get("tissue", os.environ.get("KTF_IPC_TISSUE") == "1")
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
        self.strain_limit = (1.65 if self.experimental else 2.5) * length[measured]
        self.strain_min = 0.70 * length[measured]
        self.volume = LocalVolume(self.rest, data["chest"], mobility) if self.experimental else None
        self.friction = ipc.FrictionPotential(0.001) if self.experimental else None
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
        excess = np.maximum(length - self.strain_limit, 0.)
        if self.experimental:
            excess += np.minimum(length - self.strain_min, 0.)
        active = (excess != 0.) & (length > 1e-9)
        return self.strain_a[active], self.strain_b[active], edge[active] / length[active, None], excess[active]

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
        mark, memory, memory_peaks = memory_marks()
        if mark:
            mark("start")
        support = np.asarray(target, dtype=float)
        if support.shape != self.positions.shape or not np.isfinite(support).all():
            raise ValueError("Invalid support")
        last = self.positions
        prediction = last + (last - self.previous) * 0.5
        x = last.copy()
        anchors = self.volume.anchors(support) if self.volume is not None else None
        tangential = None
        if self.friction is not None:
            previous_contact = ipc.NormalCollisions()
            previous_contact.build(self.mesh, last[self.used], 0.012, broad_phase=self.broad)
            tangential = ipc.TangentialCollisions()
            tangential.build(self.mesh, last[self.used], previous_contact, self.barrier, 0.08)
        profile = dict.fromkeys(("contact_energy", "derivatives", "linear_solve", "ccd", "line_search"), 0.)
        trials = 0
        residual = None
        accepted = 0
        terms = None
        for _ in range(16):
            # KTF-PERF KTF-027: the accepted line-search trial already holds its
            # exact contact set and energy. Reuse them at the next iterate.
            if terms is None:
                clock = perf_counter()
                terms = self.terms(x, support, prediction)
                profile["contact_energy"] += perf_counter() - clock
            energy, elastic, momentum, normal, strain = terms
            clock = perf_counter()
            a, b, axis, excess = strain
            gradient = elastic + self.inertia[:, None] * momentum
            force = 120.0 * excess[:, None] * axis
            np.add.at(gradient, a, -force)
            np.add.at(gradient, b, force)
            volume_hessian = None
            if self.volume is not None:
                local = self.volume.terms(x, anchors)
                energy += self.volume.energy(local)
                volume_hessian = self.volume.derivatives(local, gradient)
            gradient = gradient.ravel()
            gradient[self.dofs] += self.barrier.gradient(normal, self.mesh, x[self.used]).ravel()
            motion = x[self.used] - last[self.used]
            if tangential is not None:
                energy += self.friction(tangential, self.mesh, motion)
                gradient[self.dofs] += self.friction.gradient(tangential, self.mesh, motion).ravel()
            residual = float(np.max(np.abs(gradient)))
            if residual < 1e-5:
                break
            if mark:
                mark("before_hessian")
            contact_hessian = self.barrier.hessian(
                normal, self.mesh, x[self.used], ipc.PSDProjectionMethod.CLAMP)
            if tangential is not None:
                contact_hessian += self.friction.hessian(tangential, self.mesh, motion, ipc.PSDProjectionMethod.CLAMP)
            if mark:
                mark("toolkit_hessians")
            contact_hessian = contact_hessian.tocoo()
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
            if volume_hessian is not None:
                hessian += volume_hessian
            if mark:
                mark("assembled_matrix")
            profile["derivatives"] += perf_counter() - clock
            clock = perf_counter()
            diagonal = hessian.diagonal()
            direction, _ = cg(hessian, -gradient, rtol=0.02, maxiter=35,
                              M=diags(1.0 / diagonal))
            slope = gradient @ direction
            if mark:
                mark("after_cg")
            profile["linear_solve"] += perf_counter() - clock
            if not np.isfinite(slope) or slope >= 0.0:
                break
            direction = direction.reshape(-1, 3)
            clock = perf_counter()
            alpha = ipc.compute_collision_free_stepsize(
                self.mesh, x[self.used], (x + direction)[self.used], broad_phase=self.broad)
            profile["ccd"] += perf_counter() - clock
            if mark:
                mark("after_ccd")
            clock = perf_counter()
            for _ in range(12):
                if alpha < 1e-10:
                    break
                trial = x + alpha * direction
                trial_terms = self.terms(trial, support, prediction)
                candidate = trial_terms[0]
                if self.volume is not None:
                    candidate += self.volume.energy(self.volume.terms(trial, anchors))
                if tangential is not None:
                    candidate += self.friction(tangential, self.mesh, trial[self.used] - last[self.used])
                trials += 1
                if candidate <= energy + 1e-4 * alpha * slope:
                    x = trial
                    terms = trial_terms if self.experimental else None
                    accepted += 1
                    break
                alpha *= 0.5
            else:
                break
            if mark:
                mark("line_search")
            profile["line_search"] += perf_counter() - clock
            if alpha < 1e-10:
                break
        # Validate the representation consumed by the f32 rendering and skin paths.
        x = x.astype(np.float32).astype(float)
        if not np.isfinite(x).all() or ipc.has_intersections(self.mesh, x[self.used], self.broad):
            raise ValueError("IPC result rejected; checkpoint retained")
        normal = ipc.NormalCollisions()
        normal.build(self.mesh, x[self.used], 0.012, broad_phase=self.broad)
        gap = float(np.sqrt(normal.compute_minimum_distance(self.mesh, x[self.used]))) if len(normal) else None
        if mark:
            mark("validation")
        self.previous, self.positions = last, x
        return {"positions": x.tolist(), "iterations": accepted, "contacts": len(normal), "gap": gap,
                "tissue": self.experimental, "gradient_before_last_step": residual, "trials": trials,
                "contact_types": {name: len(getattr(normal, name + "_collisions"))
                                  for name in ("vv", "ev", "fv", "ee")},
                "lagged_friction_constraints": len(tangential) if tangential is not None else 0,
                "profile_ms": {name: 1000 * value for name, value in profile.items()},
                "volume_input": self.volume.measure(support, anchors) if self.volume is not None else None,
                "volume_output": self.volume.measure(x, anchors) if self.volume is not None else None,
                "target_rms": float(np.sqrt(np.mean(np.sum((x-support)**2, axis=1)))),
                "memory_probe": memory,
                "memory_peaks": memory_peaks,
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
