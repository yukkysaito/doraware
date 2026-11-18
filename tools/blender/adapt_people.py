"""Downloaded people (Microsoft Rocketbox avatars, MIT; see data/people.yaml) as glTF for the GUI's
pedestrians, in Blender, headless:

    blender --background --python tools/blender/adapt_people.py -- SPEC.json OUT_DIR

SPEC.json: {name: {"fbx": the avatar's FBX, "textures": its texture folder, "anims": {"walk": FBX,
"idle": FBX, "phone": FBX}}}. Each avatar (the shared 3ds Max biped rig: Bip01, the children's
Bip02) gets the animations of its FBX files (the same rig: in-place walking with the motion
extracted, standing, texting; a child only the clip's hip motion, not its height) as actions ``walk``, ``idle`` and ``phone``; its colour textures are scaled down to 1024 px
(JPEG, PNG where the alpha cuts out hair and lashes); written to OUT_DIR/<name>.glb (+Y up, metres,
facing +Z as Rocketbox does).
"""
import json
import os
import re
import sys

import bpy


def load_image(path, size=1024):
    img = bpy.data.images.load(path, check_existing=True)
    if img.size[0] > size:
        img.scale(size, size)
    return img


def adapt(name, spec, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=spec["fbx"])
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    keep = {arm} | {o for o in bpy.context.scene.objects if o.type == "MESH"}
    for o in list(bpy.context.scene.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    arm.animation_data_create()
    for role, path in spec["anims"].items():                  # the clips: each bone follows the clip's
        before = set(bpy.context.scene.objects)                # (world rotation; the hips also its
        acts = set(bpy.data.actions)                           # place), baked (the clip's rig may rest
        bpy.ops.import_scene.fbx(filepath=path)                # in another pose than the avatar's)
        src = next(o for o in set(bpy.context.scene.objects) - before if o.type == "ARMATURE")
        act = src.animation_data.action
        f0, f1 = (int(round(v)) for v in act.frame_range)
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = arm
        arm.select_set(True)
        bpy.ops.object.mode_set(mode="POSE")
        prefix = next(m.group(0) for b in src.pose.bones if (m := re.match(r"Bip\d\d", b.name)))
        other = not any(b.name.startswith(prefix) for b in arm.pose.bones)   # (the children's rig is
                                                                            # Bip02, the clips' Bip01)
        for pb in arm.pose.bones:
            bone = re.sub(r"^Bip\d\d", prefix, pb.name)
            if bone not in src.pose.bones:
                continue
            c = pb.constraints.new("COPY_ROTATION")
            c.target, c.subtarget = src, bone
            if pb.parent is None or pb.name.endswith("Pelvis"):
                c2 = pb.constraints.new("COPY_LOCATION")
                c2.target, c2.subtarget = src, bone
                if other:                                  # another body (a child): only the clip's motion
                    c2.target_space = c2.owner_space = "LOCAL"   # (its hips bob), not its hips' height
        bpy.ops.nla.bake(frame_start=f0, frame_end=f1, only_selected=False, visual_keying=True,
                         clear_constraints=True, use_current_action=False, bake_types={"POSE"})
        bpy.ops.object.mode_set(mode="OBJECT")
        baked = arm.animation_data.action
        baked.name = role
        baked.use_fake_user = True
        arm.animation_data.action = None
        for o in set(bpy.context.scene.objects) - before:
            bpy.data.objects.remove(o, do_unlink=True)
        for a in set(bpy.data.actions) - acts - {baked}:
            bpy.data.actions.remove(a)
        track = arm.animation_data.nla_tracks.new()
        track.name = role
        track.strips.new(role, f0, baked)
    arm.animation_data.action = None
    for m in bpy.data.materials:                               # the colour maps, smaller; the lost
        if not m.use_nodes:                                    # normal / specular maps dropped
            continue
        nodes = m.node_tree.nodes
        for n in list(nodes):
            if n.type != "TEX_IMAGE":
                continue
            fp = bpy.path.abspath(n.image.filepath) if n.image else ""
            base = os.path.basename(fp)
            local = os.path.join(spec["textures"], base)
            if "_color" not in base or not os.path.isfile(local):
                nodes.remove(n)
                continue
            n.image = load_image(local)
            n.image.file_format = "PNG" if "opacity" in base else "JPEG"
        bsdf = nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Roughness"].default_value = 0.75
            bsdf.inputs["Metallic"].default_value = 0.0
            for link in list(bsdf.inputs["Normal"].links):
                m.node_tree.links.remove(link)
    bpy.ops.export_scene.gltf(filepath=f"{out}/{name}.glb", export_format="GLB", export_yup=True,
                              export_animations=True, export_animation_mode="NLA_TRACKS",
                              export_image_format="AUTO", export_apply=False)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    specs = json.load(open(argv[0]))
    for name in (argv[2:] or specs):
        adapt(name, specs[name], argv[1])


main()
