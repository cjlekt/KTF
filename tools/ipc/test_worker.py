"""KTF-TEST KTF-026. Verify coupled IPC iterations on a deforming two-patch mesh."""
import unittest

import ipctk as ipc
import numpy as np

from worker import Tissue
from local_volume import LocalVolume


class TissueTest(unittest.TestCase):
    def setUp(self):
        base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        self.start = np.vstack((base, base + [.15, .10, .02]))
        self.solver = Tissue({"rest": self.start, "start": self.start,
                              "chest": [[0, 1, 2]], "limb": [[3, 4, 5]],
                              "links": [[0, 1], [0, 2], [1, 2],
                                        [3, 4], [3, 5], [4, 5]],
                              "mobility": [.04, .04, .04, 1., 1., 1.]})

    def test_crossing_request_remains_separated_and_slides(self):
        requested = self.start.copy()
        requested[3:, 0] += .10
        requested[3:, 2] -= [.04, .05, .06]
        result = self.solver.advance(requested)
        actual = np.asarray(result["positions"])
        self.assertGreater(result["iterations"], 0)
        self.assertGreater(result["contacts"], 0)
        self.assertFalse(ipc.has_intersections(self.solver.mesh, actual[self.solver.used]))
        self.assertTrue((actual[3:, 0] - self.start[3:, 0] > .05).all())
        self.assertGreater(np.linalg.norm(actual - self.start), .05)

    def test_invalid_target_retains_accepted_state(self):
        requested = self.start.copy()
        requested[3, 0] = np.nan
        with self.assertRaises(ValueError):
            self.solver.advance(requested)
        np.testing.assert_array_equal(self.solver.positions, self.start)

    def test_local_volume_reference_and_derivatives(self):
        volume = LocalVolume(self.start, [[0, 1, 2]], np.ones(6))
        anchors = volume.anchors(self.start)
        at_rest, _ = volume.terms(self.start, anchors)
        np.testing.assert_allclose(at_rest, 0., atol=1e-12)
        x = self.start.copy()
        x[:3, 2] -= .02
        terms = volume.terms(x, anchors)
        self.assertLess(terms[0][0], 0.)
        gradient = np.zeros_like(x)
        hessian = volume.derivatives(terms, gradient)
        self.assertGreaterEqual(np.linalg.eigvalsh(hessian.toarray()).min(), -1e-12)
        direction = np.arange(x.size).reshape(x.shape) * .01
        delta = 1e-6
        plus = volume.energy(volume.terms(x + delta * direction, anchors))
        minus = volume.energy(volume.terms(x - delta * direction, anchors))
        self.assertAlmostEqual((plus-minus)/(2*delta), np.sum(gradient*direction), places=7)


if __name__ == "__main__":
    unittest.main()
