"""Convert the mesh geometry of one FBX to KTF's bundled test asset."""
import argparse
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--uv", type=Path, help="Write the active UV layer for each face corner.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(args.source))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if len(objects) != 1:
        raise ValueError(f"Expected one mesh, found {len(objects)}")
    obj = objects[0]
    positions = [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]
    faces = [tuple(face.vertices) for face in obj.data.polygons]
    reverse = obj.matrix_world.to_3x3().determinant() < 0.0
    if reverse:
        faces = [face[::-1] for face in faces]

    lower = Vector(tuple(min(p[i] for p in positions) for i in range(3)))
    upper = Vector(tuple(max(p[i] for p in positions) for i in range(3)))
    center = (lower + upper) * 0.5
    scale = 4.3 / max(upper - lower)

    with args.target.open("wb") as out:
        out.write(struct.pack("<8sII", b"KTFMESH1", len(positions), len(faces)))
        for point in positions:
            x, y, z = (point - center) * scale
            out.write(struct.pack("<3f", x, z, -y))
        for face in faces:
            out.write(struct.pack("<I", len(face)))
            out.write(struct.pack(f"<{len(face)}I", *face))

    if args.uv:
        layer = obj.data.uv_layers.active
        if not layer:
            raise ValueError("The mesh has no active UV layer.")
        with args.uv.open("wb") as out:
            for face in obj.data.polygons:
                corners = list(face.loop_indices)
                if reverse:
                    corners.reverse()
                for corner in corners:
                    u, v = layer.data[corner].uv
                    out.write(struct.pack("<2f", u, 1.0 - v))


    print(f"Wrote {len(positions)} vertices and {len(faces)} polygons to {args.target}")


if __name__ == "__main__":
    main()