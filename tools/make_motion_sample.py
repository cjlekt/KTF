"""Build the original KTF rigged motion sample as a single-file GLB."""
import json
import math
from pathlib import Path
import struct


def make_model():
    nodes, joints, world, positions, weights, assignments, indices = [], [], [], [], [], [], []

    def joint(name, position, parent=None):
        index = len(nodes)
        origin = (0, 0, 0) if parent is None else world[parent]
        nodes.append({"name": name, "translation": [p - a for p, a in zip(position, origin)]})
        if parent is not None:
            nodes[parent].setdefault("children", []).append(index)
        joints.append(index)
        world.append(position)
        return index

    def tube(axis, rings):
        base = len(positions)
        sides = 24
        cross = (0, 2) if axis == 1 else (1, 2)
        for center, radius, bound, blend in rings:
            for i in range(sides):
                angle = i * 2 * math.pi / sides
                p = list(center)
                p[cross[0]] += radius[0] * math.cos(angle)
                p[cross[1]] += radius[1] * math.sin(angle)
                positions.append(p)
                assignments.append((*bound, 0, 0))
                weights.append((1 - blend, blend, 0, 0))
        ascending = rings[-1][0][axis] > rings[0][0][axis]
        flip = (axis == 1) == ascending

        def triangle(a, b, c):
            indices.extend((a, c, b) if flip else (a, b, c))

        for row in range(len(rings) - 1):
            for i in range(sides):
                a = base + row * sides + i
                b = base + row * sides + (i + 1) % sides
                triangle(a, b, a + sides)
                triangle(b, b + sides, a + sides)
        for row, reverse in [(0, True), (len(rings) - 1, False)]:
            start = base + sides * row
            for i in range(1, sides - 1):
                face = (start, start + i, start + i + 1)
                triangle(*(face[::-1] if reverse else face))

    hips = joint("Hips", (0, 0.98, 0))
    spine = joint("Spine", (0, 1.20, 0), hips)
    head = joint("Head", (0, 1.60, 0), spine)
    tube(1, [
        ((0, y, 0), (rx, rz), (a, b), blend)
        for y, rx, rz, a, b, blend in [
            (.86, .135, .09, hips, spine, 0), (.95, .235, .13, hips, spine, 0),
            (1.04, .205, .125, hips, spine, .12), (1.16, .164, .103, hips, spine, .55),
            (1.28, .20, .115, hips, spine, 1), (1.39, .242, .11, spine, head, 0),
            (1.48, .15, .085, spine, head, .15), (1.54, .057, .051, spine, head, .5),
            (1.59, .092, .075, head, head, 0), (1.69, .105, .091, head, head, 0),
            (1.78, .078, .075, head, head, 0), (1.805, .026, .027, head, head, 0),
        ]
    ])
    for sign, side in [(1, "Left"), (-1, "Right")]:
        x = sign * .137
        upper = joint(side + "UpLeg", (x, .94, 0), hips)
        lower = joint(side + "Leg", (x, .49, .024), upper)
        foot = joint(side + "Foot", (x, .09, 0), lower)
        tube(1, [
            ((x, y, z), (rx, rz), (a, b), blend)
            for y, z, rx, rz, a, b, blend in [
                (.035, .065, .069, .133, lower, foot, 1),
                (.070, .053, .071, .12, lower, foot, .95),
                (.126, .014, .060, .071, lower, foot, .48),
                (.206, .002, .067, .063, lower, foot, 0),
                (.299, -.016, .091, .089, upper, lower, 1),
                (.387, -.009, .084, .081, upper, lower, .91),
                (.477, .018, .074, .077, upper, lower, .55),
                (.55, .015, .086, .094, upper, lower, .19),
                (.65, .006, .099, .107, upper, lower, .02),
                (.76, 0, .113, .119, hips, upper, .99),
                (.87, 0, .111, .114, hips, upper, .74),
                (.97, 0, .077, .087, hips, upper, .24),
            ]
        ])
        y = 1.39
        arm = joint(side + "Arm", (sign * .212, y, 0), spine)
        elbow = joint(side + "ForeArm", (sign * .52, y, 0), arm)
        hand = joint(side + "Hand", (sign * .75, y, 0), elbow)
        tube(0, [
            ((sign * axial, y, 0), (ry, rz), (a, b), blend)
            for axial, ry, rz, a, b, blend in [
                (.16, .093, .080, spine, arm, .18), (.23, .098, .085, spine, arm, .62),
                (.31, .079, .072, spine, arm, 1), (.39, .071, .071, arm, elbow, .01),
                (.47, .062, .060, arm, elbow, .15), (.52, .054, .055, arm, elbow, .48),
                (.59, .059, .056, arm, elbow, .90), (.67, .048, .046, elbow, hand, .04),
                (.75, .036, .035, elbow, hand, .54), (.81, .046, .032, elbow, hand, .98),
                (.865, .032, .022, hand, hand, 0),
            ]
        ])
    bin_data = bytearray()
    views, accessors = [], []

    def buffer(data, component, kind, count, **more):
        while len(bin_data) % 4:
            bin_data.append(0)
        views.append({"buffer": 0, "byteOffset": len(bin_data), "byteLength": len(data)})
        bin_data.extend(data)
        accessors.append({"bufferView": len(views) - 1, "componentType": component,
                          "count": count, "type": kind, **more})
        return len(accessors) - 1

    def packs(layout, rows):
        return b"".join(struct.pack("<" + layout, *row) for row in rows)

    position = buffer(packs("3f", positions), 5126, "VEC3", len(positions),
                      min=[min(col) for col in zip(*positions)], max=[max(col) for col in zip(*positions)])
    joint_array = buffer(packs("4B", assignments), 5121, "VEC4", len(assignments))
    weight_array = buffer(packs("4f", weights), 5126, "VEC4", len(weights))
    triangles = buffer(packs("H", ((index,) for index in indices)), 5123, "SCALAR", len(indices))
    inverse_bind = buffer(packs("16f", [
        (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -x, -y, -z, 1)
        for x, y, z in world
    ]), 5126, "MAT4", len(joints))
    nodes.append({"name": "Motion sample mesh", "mesh": 0, "skin": 0})
    model = {"asset": {"version": "2.0", "generator": "KTF motion sample"},
             "scene": 0, "scenes": [{"nodes": [hips, len(nodes) - 1]}], "nodes": nodes,
             "skins": [{"joints": joints, "inverseBindMatrices": inverse_bind}],
             "meshes": [{"primitives": [{"attributes": {"POSITION": position, "JOINTS_0": joint_array,
                          "WEIGHTS_0": weight_array}, "indices": triangles}]}],
             "buffers": [{"byteLength": len(bin_data)}], "bufferViews": views, "accessors": accessors}
    chunks = json.dumps(model, separators=(",", ":")).encode()
    chunks += b" " * (-len(chunks) % 4)
    bin_data.extend(b"\0" * (-len(bin_data) % 4))
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(chunks) + len(bin_data))
            + struct.pack("<I4s", len(chunks), b"JSON") + chunks
            + struct.pack("<I4s", len(bin_data), b"BIN\0") + bin_data)


if __name__ == "__main__":
    (Path(__file__).resolve().parent.parent / "assets" / "motion-sample.glb").write_bytes(make_model())
