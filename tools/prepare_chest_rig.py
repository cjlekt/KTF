"""Create a KTF GLB copy with soft-tissue deformers under the breathing bones."""
import bpy
import sys
from mathutils import Vector
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
source, target = map(Path, args[:2])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(source), use_anim=True)
rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.find_armature() == rig]
bpy.context.view_layer.objects.active = rig
rig.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
for side in ("L", "R"):
    parent = rig.data.edit_bones["breast." + side]
    child = rig.data.edit_bones.new("KTF_Tissue." + side)
    child.head, child.tail, child.roll = parent.head.copy(), parent.tail.copy(), parent.roll
    child.parent = parent
    child.use_connect = False
bpy.ops.object.mode_set(mode="OBJECT")

def snapshot():
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    return [[v.co.copy() for v in m.evaluated_get(deps).data.vertices] for m in meshes]

def breathing(angle):
    for side in ("L", "R"):
        b = rig.pose.bones["breast." + side]
        b.rotation_mode = "XYZ"
        b.rotation_euler.x = angle

breathing(0.16)
before = snapshot()
for mesh in meshes:
    coords = rig.matrix_world.inverted() @ mesh.matrix_world
    for side in ("L", "R"):
        group = mesh.vertex_groups.get("breast." + side)
        if group is None:
            continue
        child = mesh.vertex_groups.new(name="KTF_Tissue." + side)
        bone = rig.data.bones["breast." + side]
        axis = bone.tail_local - bone.head_local
        for v in mesh.data.vertices:
            weight = next((g.weight for g in v.groups if g.group == group.index), 0.0)
            if weight <= 0:
                continue
            delta = coords @ v.co - bone.head_local
            t = max(0.0, min(1.0, delta.dot(axis) / axis.length_squared))
            lateral = (delta - axis * delta.dot(axis) / axis.length_squared).length / axis.length
            edge = max(0.0, 1.0 - (lateral / 1.35) ** 2)
            fraction = t*t*(3-2*t)*edge*edge*(3-2*edge)
            if fraction > 0.001:
                child.add([v.index], weight*fraction, "REPLACE")
                group.add([v.index], weight*(1-fraction), "REPLACE")
after = snapshot()
error = max((x-y).length for a,b in zip(before,after) for x,y in zip(a,b))
print("Breathing pose max local vertex deviation:", error)
assert error < 0.0001
breathing(0.0)
bpy.context.view_layer.update()
if "--detail" in args[2:]:
    for mesh in meshes:
        bpy.context.view_layer.objects.active = mesh
        sub = mesh.modifiers.new("Sculpt detail", "SUBSURF")
        sub.levels = 1
        sub.uv_smooth = "PRESERVE_BOUNDARIES"
        bpy.ops.object.modifier_move_to_index(modifier=sub.name, index=0)
        bpy.ops.object.modifier_apply(modifier=sub.name)
        print("Detail vertices:", len(mesh.data.vertices))
# A second UV channel transports authoring polygon and loop IDs through glTF triangulation.
# Emit it only in the internal topology caches. The first UV set remains the material UV.
if "--topology" in args:
    from collections import Counter
    for obj in meshes:
        mesh=obj.data
        print("Authoring faces:",dict(Counter(len(p.vertices) for p in mesh.polygons)))
        assert len(mesh.uv_layers)==1
        layer=mesh.uv_layers.new(name="KTF_polygon_loop")
        for poly in mesh.polygons:
            for corner,loop in enumerate(poly.loop_indices):
                layer.data[loop].uv=(poly.index + 1,corner)
bpy.ops.export_scene.gltf(filepath=str(target),export_format="GLB",export_skins=True,export_all_influences=True,export_animations=True,export_animation_mode="ACTIONS",export_morph=True,export_extras=True)
