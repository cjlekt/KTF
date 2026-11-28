import sys

import bpy


source, target = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
if "FINISHED" not in bpy.ops.import_scene.fbx(filepath=source, use_anim=True):
    raise RuntimeError("FBX import failed")
if "FINISHED" not in bpy.ops.export_scene.gltf(
    filepath=target,
    export_format="GLB",
    export_skins=True,
    export_all_influences=True,
    export_animations=True,
    export_animation_mode="ACTIONS",
    export_morph=True,
    export_extras=True,
):
    raise RuntimeError("GLB export failed")
