"""Compare IPC Toolkit 1.6.1 primitives and the KTF history across its two backends."""
import ctypes as c
import os
from pathlib import Path
import unittest

import ipctk as ipc
import numpy as np

from worker import Tissue

F32 = c.POINTER(c.c_float)
F64 = c.POINTER(c.c_double)
U32 = c.POINTER(c.c_uint32)


class Geometry(c.Structure):
    _fields_ = [
        ("rest", F32), ("mobility", F32), ("vertices", c.c_size_t),
        ("links", U32), ("link_count", c.c_size_t), ("chest", U32),
        ("chest_count", c.c_size_t), ("limb", U32), ("limb_count", c.c_size_t),
        ("threads", c.c_uint32), ("tissue", c.c_uint32),
    ]


class Volume(c.Structure):
    _fields_ = [(name, c.c_double) for name in ("median_abs", "p95_abs", "min_ratio")] + [
        ("inverted", c.c_uint64), ("present", c.c_uint32),
    ]


class Stats(c.Structure):
    _fields_ = [(name, c.c_double) for name in (
        "math_ms", "contact_ms", "derivative_ms", "linear_ms", "ccd_ms", "search_ms",
        "boundary_ms", "wait_ms", "rms", "gap", "residual",
    )] + [(name, c.c_uint64) for name in (
        "contacts", "vv", "ev", "fv", "ee", "friction", "steps", "trials",
        "boundary_copy_bytes", "tracked_buffer_growths",
    )] + [("threads", c.c_uint32), ("peak_tasks", c.c_uint32),
          ("volume_input", Volume), ("volume_output", Volume)]


class Native:
    def __init__(self, path, data, threads):
        self.dll = c.CDLL(str(Path(path).resolve()))
        self.dll.ktf_ipc_version.restype = c.c_uint32
        if self.dll.ktf_ipc_version() != 1:
            raise ValueError("Unsupported ABI version")
        self.dll.ktf_ipc_create.argtypes = [c.POINTER(Geometry), c.POINTER(c.c_void_p), c.c_char_p, c.c_size_t]
        self.dll.ktf_ipc_destroy.argtypes = [c.c_void_p]
        self.dll.ktf_ipc_destroy.restype = None
        self.dll.ktf_ipc_advance.argtypes = [c.c_void_p, F32, F32, c.c_size_t, c.POINTER(Stats), c.c_char_p, c.c_size_t]
        self.dll.ktf_ipc_probe.argtypes = [c.c_void_p, F32, F32, F64, c.c_size_t, F64, F64, c.c_char_p, c.c_size_t]
        self.handle = c.c_void_p()
        rest, mobility = (np.asarray(data[key], dtype=np.float32, order="C")
                          for key in ("rest", "mobility"))
        links, chest, limb = (np.asarray(data[key], dtype=np.uint32, order="C")
                              for key in ("links", "chest", "limb"))
        self.n = len(rest)
        init = Geometry(rest.ctypes.data_as(F32), mobility.ctypes.data_as(F32), self.n,
                        links.ctypes.data_as(U32), len(links), chest.ctypes.data_as(U32), len(chest),
                        limb.ctypes.data_as(U32), len(limb), threads, int(data["tissue"]))
        self.error = c.create_string_buffer(512)
        self.check(self.dll.ktf_ipc_create(c.byref(init), c.byref(self.handle), self.error, len(self.error)))
        self.output = np.empty((self.n, 3), dtype=np.float32)

    def close(self):
        if self.handle:
            self.dll.ktf_ipc_destroy(self.handle)
            self.handle = c.c_void_p()

    def check(self, result):
        if result:
            raise ValueError(self.error.value.decode("utf-8", errors="replace"))

    def step(self, target):
        target = np.asarray(target, dtype=np.float32, order="C")
        stats = Stats()
        self.check(self.dll.ktf_ipc_advance(self.handle, target.ctypes.data_as(F32),
                   self.output.ctypes.data_as(F32), self.n, c.byref(stats), self.error, len(self.error)))
        return self.output.copy(), stats

    def probe(self, start, end, direction):
        start, end = (np.asarray(x, dtype=np.float32, order="C") for x in (start, end))
        direction = np.ascontiguousarray(direction, dtype=np.float64)
        scalars = np.empty(4)
        vectors = np.empty((4, 3 * self.n))
        self.check(self.dll.ktf_ipc_probe(self.handle, start.ctypes.data_as(F32), end.ctypes.data_as(F32),
                   direction.ctypes.data_as(F64), self.n, scalars.ctypes.data_as(F64),
                   vectors.ctypes.data_as(F64), self.error, len(self.error)))
        return scalars, vectors


def scene(tissue=True):
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
    rest = np.vstack((base, base + np.array([.15, .10, .008], dtype=np.float32)))
    return {"rest": rest.tolist(), "start": rest.tolist(), "chest": [[0, 1, 2]], "limb": [[3, 4, 5]],
            "links": [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]],
            "mobility": np.array([.04, .04, .04, 1., 1., 1.], dtype=np.float32).tolist(), "tissue": tissue}


class NativeParity(unittest.TestCase):
    def setUp(self):
        self.path = os.environ["KTF_IPC_NATIVE"]
        if ipc.__version__ != "1.6.1":
            self.fail(f"Expected Python IPC 1.6.1, got {ipc.__version__}")

    def backend(self, data, threads=1):
        native = Native(self.path, data, threads)
        self.addCleanup(native.close)
        return native

    def test_whole_shell_prevents_unmasked_tunneling_and_refuses_intersecting_start(self):
        data = scene()
        data["rest"] += [[.2, .2, .055], [1.2, .2, .055], [.2, 1.2, .055]]
        data["mobility"] += [1.] * 3
        faces = np.asarray(data["chest"] + data["limb"] + [[6, 7, 8]], dtype=np.uint32)
        control, full = self.backend(data), self.backend(data)
        attach = getattr(full.dll, "ktf_ipc_use_whole_shell", None)
        if attach is None:
            self.skipTest("requires whole-shell IPC")
        attach.argtypes = [c.c_void_p, U32, c.c_size_t, c.c_char_p, c.c_size_t]
        def enable(session):
            return attach(session.handle, faces.ctypes.data_as(U32), len(faces),
                          session.error, len(session.error))
        full.check(enable(full))
        target = np.asarray(data["rest"], dtype=np.float32)
        target[6:, 2] = -.08
        for _ in range(3):
            base, _ = control.step(target)
            candidate, _ = full.step(target)
        self.assertLess(base[6:, 2].mean(), base[:3, 2].mean())
        self.assertGreater(candidate[6:, 2].mean(), candidate[3:6, 2].mean())

        dirty = dict(data, rest=[row[:] for row in data["rest"]])
        dirty["rest"][6][2] = -.02
        self.assertNotEqual(enable(self.backend(dirty)), 0)

    def test_barrier_friction_derivatives_and_ccd(self):
        data = scene()
        native, python = self.backend(data), Tissue(data)
        start = python.rest.copy()
        end = start.astype(np.float32)
        end[3:] += [.01, -.02, -.018]
        end = end.astype(float)
        drive = np.linspace(-0.5, .75, start.size)
        scalars, vectors = native.probe(start, end, drive)
        normal, tangent = ipc.NormalCollisions(), ipc.TangentialCollisions()
        normal.build(python.mesh, start, .012, broad_phase=python.broad)
        tangent.build(python.mesh, start, normal, python.barrier, .08)
        motion = end - start
        ccd = ipc.compute_collision_free_stepsize(python.mesh, start, end, broad_phase=python.broad)
        self.assertGreater(len(normal), 0)
        self.assertLess(ccd, 1.0)
        np.testing.assert_allclose(scalars, [python.barrier(normal, python.mesh, start),
                                   python.friction(tangent, python.mesh, motion), ccd, len(normal)],
                                   rtol=1e-9, atol=1e-13)
        projection = ipc.PSDProjectionMethod.CLAMP
        np.testing.assert_allclose(vectors, [
            python.barrier.gradient(normal, python.mesh, start).ravel(),
            python.friction.gradient(tangent, python.mesh, motion).ravel(),
            python.barrier.hessian(normal, python.mesh, start, projection) @ drive,
            python.friction.hessian(tangent, python.mesh, motion, projection) @ drive,
        ], rtol=1e-8, atol=1e-11)

    def test_history_line_search_and_rejected_command(self):
        for tissue in (False, True):
            for threads in (1, 2, 4, 6, 8, 12):
                with self.subTest(tissue=tissue, threads=threads):
                    data = scene(tissue)
                    native, python = self.backend(data, threads), Tissue(data)
                    for pressure in (.1, .5, 1., 1., .65, .2, 0., 0.):
                        target = python.rest.astype(np.float32)
                        target[3:] += np.array([.04, -.02, -.04], dtype=np.float32) * pressure
                        invalid = target.copy()
                        invalid[0, 1] = np.nan
                        with self.assertRaises(ValueError):
                            native.step(invalid)
                        expected = python.advance(target)
                        actual, stats = native.step(target)
                        np.testing.assert_allclose(actual, expected["positions"], rtol=2e-6, atol=2e-7)
                        self.assertEqual(stats.steps, expected["iterations"])
                        self.assertEqual(stats.trials, expected["trials"])
                        self.assertEqual(stats.contacts, expected["contacts"])
                        self.assertLessEqual(stats.peak_tasks, threads)
                        self.assertFalse(ipc.has_intersections(python.mesh, actual.astype(float)))

    def test_cooperative_cancel_retains_history_and_sparse_sum(self):
        data = scene()
        optimized = self.backend(data)
        control = self.backend(data)
        advance = getattr(optimized.dll, "ktf_ipc_advance_profiled", None)
        if advance is None:
            self.skipTest("requires the Stage F ABI extension")
        callback_type = c.CFUNCTYPE(c.c_int32, c.c_void_p)
        advance.argtypes = [c.c_void_p, F32, F32, c.c_size_t, c.POINTER(Stats), c.c_void_p,
                            c.c_uint32, callback_type, c.c_void_p, c.c_char_p, c.c_size_t]
        target = np.asarray(data["rest"], dtype=np.float32)
        target[3:] += [.06, -.01, -.04]
        actual = np.full(target.shape, 123, dtype=np.float32)
        expected = actual.copy()
        count = 0

        @callback_type
        def cancel(_):
            nonlocal count
            count += 1
            return int(count == 5)  # after preparation and a stage of the first iteration

        @callback_type
        def allow(_):
            return 0

        def step(backend, output, flags, flag):
            return advance(backend.handle, target.ctypes.data_as(F32), output.ctypes.data_as(F32),
                           len(output), c.byref(Stats()), None, flags, flag, None,
                           backend.error, len(backend.error))

        self.assertEqual(step(optimized, actual, 0, cancel), 2)
        np.testing.assert_array_equal(actual, expected)
        for depth in (.0, -.02, .01):
            target[3:, 2] += depth
            self.assertEqual(step(optimized, actual, 0, allow), 0)
            self.assertEqual(step(control, expected, 1, allow), 0)
            np.testing.assert_array_equal(actual, expected)

    def test_row_parallel_pcg_matches_serial_matvec(self):
        data = scene()
        # The non-contact vertices exercise the large-matrix path while the
        # two patches continue to supply off-diagonal friction and PSD terms.
        extra = [[float(i), 10., 10.] for i in range(3_000)]
        data["rest"] += extra
        data["mobility"] += [1.] * len(extra)
        control, candidate = self.backend(data), self.backend(data)
        advance = getattr(candidate.dll, "ktf_ipc_advance_profiled", None)
        if advance is None:
            self.skipTest("requires the Stage F ABI extension")
        advance.argtypes = [c.c_void_p, F32, F32, c.c_size_t, c.POINTER(Stats), c.c_void_p,
                            c.c_uint32, c.c_void_p, c.c_void_p, c.c_char_p, c.c_size_t]
        target = np.asarray(data["rest"], dtype=np.float32)
        target[3:6] += [.04, .02, -.03]
        expected, _ = control.step(target)
        actual = np.empty_like(target)
        candidate.check(advance(candidate.handle, target.ctypes.data_as(F32), actual.ctypes.data_as(F32),
                                len(target), c.byref(Stats()), None, 2, None, None,
                                candidate.error, len(candidate.error)))
        np.testing.assert_array_equal(actual, expected)

    def test_adaptive_search_preserves_contact_history(self):
        data = scene()
        control = self.backend(data)
        extensions = getattr(control.dll, "ktf_ipc_stage_g", None)
        if extensions is None:
            self.skipTest("requires the Stage G ABI extension")
        extensions.restype = c.c_uint32
        extensions.argtypes = []
        supported = extensions()
        self.assertEqual(supported & 28, 28)
        flags = tuple(bit for bit in (4, 8, 16, 32, 64) if supported & bit)
        if supported & 96 == 96:
            flags += (32 | 64,)
        experiments = [self.backend(data) for _ in flags]
        mesh = Tissue(data).mesh
        advance = control.dll.ktf_ipc_advance_profiled
        callback_type = c.CFUNCTYPE(c.c_int32, c.c_void_p)
        advance.argtypes = [c.c_void_p, F32, F32, c.c_size_t, c.POINTER(Stats), c.c_void_p,
                            c.c_uint32, callback_type, c.c_void_p, c.c_char_p, c.c_size_t]

        @callback_type
        def allow(_):
            return 0

        @callback_type
        def cancel_at_ccd(_):
            nonlocal count
            count += 1
            return int(count == 5)

        for frame, depth in enumerate((0., -.006, -.032, -.032, -.031, -.007, 0.)):
            target = np.asarray(data["rest"], dtype=np.float32)
            target[3:] += [0.015 * frame, 0.002, depth]
            reference, _ = control.step(target)
            for bit, trial in zip(flags, experiments):
                with self.subTest(mode=bit, frame=frame):
                    def invoke(cb):
                        return advance(trial.handle, target.ctypes.data_as(F32),
                                       trial.output.ctypes.data_as(F32), len(target),
                                       c.byref(Stats()), None, bit, cb, None,
                                       trial.error, len(trial.error))
                    if frame == 2:
                        unchanged = trial.output.copy()
                        count = 0
                        self.assertEqual(invoke(cancel_at_ccd), 2)
                        np.testing.assert_array_equal(trial.output, unchanged)
                    trial.check(invoke(allow))
                    np.testing.assert_allclose(trial.output, reference, rtol=3e-6, atol=3e-7)
                    self.assertFalse(ipc.has_intersections(mesh, trial.output.astype(float)))

    def test_reduced_direction_uses_parallel_product_with_variable_dimension(self):
        data = scene()
        data["rest"] += [[float(i), 10., 10.] for i in range(7000)]
        data["mobility"] += [1.] * 7000
        data["links"] += [[i, i + 1] for i in range(6, 7005, 2)]
        backend = self.backend(data, threads=4)
        extensions = getattr(backend.dll, "ktf_ipc_stage_g", None)
        if extensions is None or not extensions() & 256:
            self.skipTest("requires the G2 reduced direction")
        advance = backend.dll.ktf_ipc_advance_profiled
        advance.argtypes = [c.c_void_p, F32, F32, c.c_size_t, c.POINTER(Stats), c.c_void_p,
                            c.c_uint32, c.c_void_p, c.c_void_p, c.c_char_p, c.c_size_t]
        count = c.c_uint64 * 10
        stats = count()
        read = backend.dll.ktf_ipc_get_g2_metrics
        read.argtypes = [c.c_void_p, c.POINTER(count)]
        target = np.asarray(data["rest"], dtype=np.float32)
        target[3:6] += [.03, -.01, -.012]
        backend.check(advance(
            backend.handle, target.ctypes.data_as(F32), backend.output.ctypes.data_as(F32),
            len(target), c.byref(Stats()), None, 256 | 2, None, None,
            backend.error, len(backend.error),
        ))
        self.assertEqual(read(backend.handle, c.byref(stats)), 0)
        self.assertGreater(stats[1], 8192)
        self.assertLess(stats[1], stats[0])
        self.assertGreater(stats[6], 0)
        self.assertTrue(np.isfinite(backend.output).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
