"""Repeat Toolkit evaluation on exactly the same synthetic input and state."""
import argparse
import json
import os

import numpy as np

from test_native import Native


def fixture():
    cells = np.array([[x, y, 0.] for x in range(20) for y in range(20)]) * 0.06
    triangle = np.array([[0, 0, 0], [0.025, 0, 0], [0, 0.025, 0]])
    lower = cells[:, None, :] + triangle
    offsets = np.column_stack((np.full(len(cells), 0.004), np.full(len(cells), 0.006),
                               np.linspace(0.002, 0.011, len(cells))))
    upper = lower + offsets[:, None, :]
    rest = np.concatenate((lower, upper)).reshape(-1, 3).astype(np.float32)
    faces = np.arange(len(rest)).reshape(-1, 3)
    links = np.concatenate((faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]]))
    data = {"rest": rest, "start": rest, "mobility": np.ones(len(rest), np.float32),
            "chest": faces[:len(cells)], "limb": faces[len(cells):], "links": links, "tissue": True}
    end = rest.copy()
    end[3 * len(cells):] += [0.004, -0.005, -0.02]
    drive = np.linspace(-1, 1, rest.size)
    return data, end, drive


def profile(threads, count):
    data, end, drive = fixture()
    evaluator = Native(os.environ["KTF_IPC_NATIVE"], data, threads)
    try:
        first_scalar, first_vector = evaluator.probe(data["rest"], end, drive)
        delta_scalar = np.zeros(4)
        delta_vector = np.zeros(4)
        for _ in range(count - 1):
            scalar, vector = evaluator.probe(data["rest"], end, drive)
            delta_scalar = np.maximum(delta_scalar, np.abs(scalar - first_scalar))
            delta_vector = np.maximum(delta_vector, np.max(np.abs(vector - first_vector), axis=1))
        return {"threads": threads, "rounds": count, "contacts": int(first_scalar[3]),
                "barrier_energy_delta": delta_scalar[0], "friction_energy_delta": delta_scalar[1],
                "ccd_alpha_delta": delta_scalar[2], "contact_count_delta": delta_scalar[3],
                "derivative_deltas": delta_vector.tolist()}
    finally:
        evaluator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12, choices=range(2, 101), metavar="2..100")
    args = parser.parse_args()
    print(json.dumps([profile(threads, args.rounds) for threads in (1, 8, 12)], indent=2))
