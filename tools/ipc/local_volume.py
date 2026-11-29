"""Local material terms for the KTF IPC objective."""
import numpy as np
from scipy.sparse import coo_matrix


class LocalVolume:
    """A surface triangle and one virtual point attached to its anatomical support.

    This is a local signed-volume proxy, not a conforming solid FEM mesh.
    The signed determinant and gradients follow KTF tissue_solver::volume.
    """

    def __init__(self, rest, faces, mobility):
        tri = np.asarray(faces, dtype=int).reshape(-1, 3)
        p = rest[tri]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area2 = np.linalg.norm(normal, axis=1)
        mask = area2 > 2e-5
        self.tri = tri[mask]
        self.normal = normal[mask] / area2[mask, None]
        softness = np.mean(mobility[self.tri], axis=1)
        # The virtual anchor approximates the inner tissue attachment. A short
        # offset follows surface detail too closely to represent the soft mass.
        self.thickness = 0.10 + 0.27 * softness
        self.rest_volume = area2[mask] * self.thickness / 6
        self.weight = self.rest_volume * (8. + 12. * (1. - softness))
        self.dofs = (3 * self.tri[:, :, None] + np.arange(3)).reshape(-1, 9)
        self.rows = np.repeat(np.arange(len(self.tri)), 9)
        self.dimension = 3 * len(rest)

    def anchors(self, support):
        p = support[self.tri]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        magnitude = np.linalg.norm(normal, axis=1)
        good = magnitude > 1e-9
        normal[good] /= magnitude[good, None]
        normal[~good] = self.normal[~good]
        return p.mean(axis=1) - normal * self.thickness[:, None]

    def terms(self, x, anchors):
        a, b, c = (x[self.tri] - anchors[:, None]).transpose(1, 0, 2)
        d = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=1)
        scale = 6 * self.rest_volume
        ratio = np.einsum("ij,ij->i", a, d[:, 0]) / scale
        return ratio - 1, d / scale[:, None, None]

    def energy(self, terms):
        error, _ = terms
        collapse = np.minimum(error + 0.35, 0.)
        return 0.5 * np.sum(self.weight * (error**2 + 8. * collapse**2))

    def derivatives(self, terms, gradient):
        error, derivative = terms
        collapse = np.minimum(error + 0.35, 0.)
        forces = (self.weight * (error + 8. * collapse))[:, None, None] * derivative
        np.add.at(gradient, self.tri.ravel(), forces.reshape(-1, 3))
        jacobian = coo_matrix(
            ((np.sqrt(self.weight * (1. + 8. * (collapse < 0)))[:, None, None] * derivative).ravel(),
             (self.rows, self.dofs.ravel())), shape=(len(self.tri), self.dimension)).tocsr()
        return jacobian.T @ jacobian

    def measure(self, x, anchors):
        error, _ = self.terms(x, anchors)
        if not len(error):
            return None
        return {"median_abs": float(np.median(np.abs(error))),
                "p95_abs": float(np.quantile(np.abs(error), .95)),
                "min_ratio": float(1 + error.min()),
                "inverted": int(np.count_nonzero(error <= -1))}
