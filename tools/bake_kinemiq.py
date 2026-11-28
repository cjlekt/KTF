"""Bake selected KinemIQ v1.0 CC0 clips for KTF from the extracted GLB release."""
import bisect
import functools
import json
from pathlib import Path
import struct
import sys

from mathutils import Matrix, Quaternion, Vector

ROLES = (
    "pelvis", "spine_01", "thigh_l", "thigh_r", "calf_l", "calf_r",
    "foot_l", "foot_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r",
)
CLIPS = (
    ("Walk_forwards", "Walk"), ("Run_jog_forwards", "Jog"),
    ("Run_sprint", "Sprint"), ("Jump_take_off", "Jump takeoff"),
    ("Jump_in_the_air", "Jump airborne"), ("Jump_landing", "Jump landing"),
    ("Walk_crouched_forwards", "Crouch walk"), ("Idle_relaxed", "Idle"),
    ("Action_sit_down", "Sit down"), ("Action_stand_up_from_sitting", "Stand up"),
)
FPS = 60


def load(path):
    b = path.read_bytes()
    size = struct.unpack_from("<I", b, 12)[0]
    return json.loads(b[20:20 + size]), memoryview(b)[28 + size:]


def data(document, binary, index):
    a = document["accessors"][index]
    v = document["bufferViews"][a["bufferView"]]
    assert a["componentType"] == 5126 and "sparse" not in a
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride", width * 4)
    return [struct.unpack_from("<" + "f" * width, binary, offset + n * stride)
            for n in range(a["count"])]


def bind_pose(source):
    doc, binary = load(source)
    skin = doc["skins"][0]
    bind = {}
    for i, packed in zip(skin["joints"], data(doc, binary, skin["inverseBindMatrices"])):
        inverse = Matrix(tuple(tuple(packed[col * 4 + row] for col in range(4)) for row in range(4)))
        bind[doc["nodes"][i]["name"]] = inverse.inverted()
    parents = {doc["nodes"][child]["name"]: node["name"]
               for node in doc["nodes"] for child in node.get("children", [])}
    return bind, parents


def quat(value):
    return Quaternion((value[3], *value[:3])).normalized()


def track(doc, binary, animation, channel):
    s = animation["samplers"][channel["sampler"]]
    assert s.get("interpolation", "LINEAR") in ("LINEAR", "STEP")
    times = [t[0] for t in data(doc, binary, s["input"])]
    values = data(doc, binary, s["output"])
    make = quat if channel["target"]["path"] == "rotation" else Vector
    values = [make(value) for value in values]
    func = "slerp" if make == quat else "lerp"

    def sample(time):
        i = bisect.bisect_right(times, time)
        if i == 0 or i >= len(times):
            return values[0] if i == 0 else values[-1]
        if s.get("interpolation") == "STEP":
            return values[i - 1]
        fraction = (time - times[i - 1]) / (times[i] - times[i - 1])
        return getattr(values[i - 1], func)(values[i], fraction)

    return times[-1], sample


def sole_curve(doc, tracks, bind, duration, count):
    nodes = doc["nodes"]
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    ids = {node["name"]: i for i, node in enumerate(nodes)}
    probes = []
    for side in ("l", "r"):
        # One point under the ankle and one under the ball approximate heel and toe contact.
        for name in ("foot_" + side, "ball_" + side):
            matrix = bind[name]
            anchor = matrix.translation.copy()
            anchor.y = 0.0
            probes.append((ids[name], matrix.inverted() @ anchor))

    def sample(t):
        @functools.cache
        def world(i):
            node = nodes[i]
            name = node["name"]
            rotation = tracks.get((name, "rotation"))
            translation = tracks.get((name, "translation"))
            local = Matrix.LocRotScale(
                translation[1](t) if translation else Vector(node.get("translation", (0, 0, 0))),
                rotation[1](t) if rotation else quat(node.get("rotation", (0, 0, 0, 1))),
                Vector(node.get("scale", (1, 1, 1))),
            )
            return world(parents[i]) @ local if i in parents else local
        return min((world(i) @ point).y for i, point in probes)

    return [sample(duration * i / (count - 1)) for i in range(count)]

def bake(input_path, target):
    bind, parents = bind_pose(input_path / "KinemIQ_Mannequin.glb")
    p = lambda role: bind[role].translation
    left = (p("thigh_l") - p("thigh_r")).normalized()
    torso = (p("upperarm_l") + p("upperarm_r") - p("thigh_l") - p("thigh_r")) * 0.5
    up = (torso - left * torso.dot(left)).normalized()
    basis = Matrix((left, up, left.cross(up))).transposed().to_quaternion()
    canonical = basis.inverted()
    height = (p("Head") - (p("foot_l") + p("foot_r")) * 0.5).length + 0.12
    align = {}
    for side, sign in (("l", 1), ("r", -1)):
        upper, lower = "upperarm_" + side, "lowerarm_" + side
        axis = canonical @ (p(lower) - p(upper)).normalized()
        align[upper] = align[lower] = axis.rotation_difference(Vector((sign, 0, 0)))
    rest = {name: (bind[parents[name]].inverted() @ bind[name]).to_quaternion()
            for name in (*ROLES, "spine_02", "spine_03")}
    orientations = {name: canonical @ bind[name].to_quaternion() for name in rest}
    out = bytearray(b"KTFMOV02")
    out += struct.pack("<I", len(CLIPS))
    for stem, label in CLIPS:
        doc, binary = load(input_path / "GLB" / (stem + ".glb"))
        animation = doc["animations"][0]
        tracks = {(doc["nodes"][c["target"]["node"]]["name"], c["target"]["path"]):
                  track(doc, binary, animation, c) for c in animation["channels"]
                  if c["target"]["path"] in ("rotation", "translation")}
        duration = max(end for end, _ in tracks.values())
        count = round(duration * FPS) + 1
        label = label.encode("ascii")
        out += struct.pack("<BI", len(label), count) + label
        hip = tracks["pelvis", "translation"][1]
        hip_start = hip(0)
        travel = hip(duration) - hip_start
        origin = (bind[parents["pelvis"]].inverted() @ bind["pelvis"]).translation
        sole = sole_curve(doc, tracks, bind, duration, count)
        floor = sorted(sole)[len(sole) // 6]
        for i in range(count):
            fraction = i / (count - 1)
            t = duration * fraction

            def delta(name):
                _, sample = tracks[name, "rotation"]
                local = rest[name].inverted() @ sample(t)
                basis_in_role = orientations[name]
                return basis_in_role @ local @ basis_in_role.inverted()

            for name in ROLES:
                q = delta(name)
                if name == "spine_01":
                    q = q @ delta("spine_02") @ delta("spine_03")
                if name.startswith("upperarm"):
                    q = q @ align[name].inverted()
                if name.startswith("lowerarm"):
                    q = align[name] @ q @ align[name].inverted()
                q.normalize()
                out += struct.pack("<4f", q.x, q.y, q.z, q.w)
            root = canonical @ (bind[parents["pelvis"]].to_3x3() @ (hip(t) - origin)) / height
            drift = canonical @ (bind[parents["pelvis"]].to_3x3() @ travel) / height
            root.x -= drift.x * fraction
            root.z -= drift.z * fraction
            clearance = max(0.0, (sole[i] - floor) / height - 0.010)
            out += struct.pack("<4f", *root, clearance)
        print(stem, count, f"{duration:.3f} sec")
    target.write_bytes(out)


if __name__ == "__main__":
    bake(*(Path(p) for p in sys.argv[sys.argv.index("--") + 1:]))
