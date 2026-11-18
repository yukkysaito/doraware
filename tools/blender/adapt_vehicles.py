"""Downloaded vehicle models (CC-BY, see data/assets.yaml ``vehicles``) adapted to what the GUI
expects of a car model (tools/blender/make_vehicles.py's contract), in Blender, headless:

    blender --background --python tools/blender/adapt_vehicles.py -- SPEC.json OUT_DIR

SPEC.json: {kind: {"file": the downloaded GLB, "length": [m], "width": [m], "keep": a regex of the
objects to keep (a pack of several cars: one car's body) or "", "paint": [paint material names],
"glass": [glass material names], "head", "brake", "ind": regexes of the lamp objects (object or
material names), "wheels": a regex of the wheel objects, "drop": a regex of objects to remove
(badges, logos)}}. Each model is turned to face +X, scaled to ``length`` (the width within 6 % of
``width``), centred over the origin on the ground; its wheels gathered under ``wheel_fl`` /
``wheel_fr`` / ``wheel_rl`` / ``wheel_rr`` (the axle along the node's local Y in glTF), its lamps
joined as ``lamp_head``, ``lamp_brake``, ``ind_left``, ``ind_right``, its paint material renamed
``paint_plain`` (the GUI paints it the vehicle's colour, without the generated bodies' panel gaps)
and its glass ``glass``; written to OUT_DIR/<kind>.glb.
"""
import json
import math
import re
import sys

import bpy
from mathutils import Matrix, Vector


def objects():
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def matches(o, rx):
    if not rx:
        return False
    names = [o.name] + [s.material.name for s in o.material_slots if s.material]
    return any(n and re.search(rx, n, re.I) for n in names)        # ("" never matches: none)


def world_bbox(objs):
    """From the vertices (an object's bound_box is stale right after its mesh was transformed)."""
    import numpy as np
    arrs = []
    for o in objs:
        co = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        m = np.array(o.matrix_world)
        arrs.append(co @ m[:3, :3].T + m[:3, 3])
    a = np.concatenate(arrs) if arrs else np.zeros((1, 3))
    return Vector(a.min(axis=0)), Vector(a.max(axis=0))


def flatten():
    """Every mesh object a root with its transform applied (no hierarchy, no empties)."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = objects()[0]
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def split_by_material(rx):
    """Objects with a material matching ``rx`` among others: that material's faces apart."""
    for o in objects():
        names = [s.material.name if s.material else "" for s in o.material_slots]
        if len(names) > 1 and any(re.search(rx, n, re.I) for n in names):
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.separate(type="MATERIAL")
            bpy.ops.object.mode_set(mode="OBJECT")


def separate_loose(o):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    return [x for x in bpy.context.selected_objects]


def split_rear(o):
    """The faces of ``o`` behind the middle (x <= 0) as their own object (``o`` itself when all are),
    None when there are none."""
    world = o.matrix_world
    rear = [p.index for p in o.data.polygons if (world @ p.center).x <= 0.0]
    if not rear:
        return None
    if len(rear) == len(o.data.polygons):
        return o
    for p in o.data.polygons:
        p.select = p.index in set(rear)
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.object.mode_set(mode="OBJECT")
    for p in o.data.polygons:
        p.select = p.index in set(rear)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.separate(type="SELECTED")
    bpy.ops.object.mode_set(mode="OBJECT")
    return next(x for x in bpy.context.selected_objects if x is not o)


def join(objs, name):
    objs = [o for o in objs if o.name in bpy.context.scene.objects]
    if not objs:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    o.data.name = name
    return o


def centre(o):
    lo, hi = world_bbox([o])
    return (lo + hi) / 2


def adapt(kind, spec, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=spec["file"])
    flatten()
    if spec.get("split"):
        split_by_material(spec["split"])
    if spec.get("keep"):                                        # one car of a pack: its body and the
        import numpy as np                                      # wheels under it (in the body's own
        body = [o for o in objects() if re.search(spec["keep"], o.name, re.I)]   # frame: the pack's cars
        pts = []                                                # stand at angles, close together)
        for o in body:
            co = np.empty(len(o.data.vertices) * 3)
            o.data.vertices.foreach_get("co", co)
            pts.append(co.reshape(-1, 3)[:, :2])
        xy = np.concatenate(pts)
        mid = xy.mean(axis=0)
        w, vecs = np.linalg.eigh(np.cov((xy - mid).T))
        uv = (xy - mid) @ vecs                                  # (columns: minor, major axis)
        half = np.abs(uv).max(axis=0)
        for o in objects():
            if o in body:
                continue
            c = centre(o)
            q = (np.array([c.x, c.y]) - mid) @ vecs
            inside = abs(q[0]) <= half[0] * 1.05 and abs(q[1]) <= half[1] * 1.02
            if not (inside and matches(o, spec["wheels"])):
                bpy.data.objects.remove(o, do_unlink=True)
    for o in objects():
        if matches(o, spec.get("drop", "")):
            bpy.data.objects.remove(o, do_unlink=True)
    # face +X: along the line between the axles (the wheels' main direction; else the longer
    # horizontal side), the head lamps ahead (or as the spec says: "reverse")
    lo, hi = world_bbox(objects())
    wc = [centre(o) for o in objects() if matches(o, spec["wheels"])]
    if len(wc) >= 4:
        mx = sum(p.x for p in wc) / len(wc)
        my = sum(p.y for p in wc) / len(wc)
        sxx = sum((p.x - mx) ** 2 for p in wc)
        syy = sum((p.y - my) ** 2 for p in wc)
        sxy = sum((p.x - mx) * (p.y - my) for p in wc)
        turn = -0.5 * math.atan2(2 * sxy, sxx - syy)          # the principal axis onto x
    else:
        turn = math.pi / 2 if hi.y - lo.y > hi.x - lo.x else 0.0
    rot = Matrix.Rotation(turn, 4, "Z")
    heads = [o for o in objects() if matches(o, spec["head"])]
    for o in objects():
        o.data.transform(rot)
    lo, hi = world_bbox(objects())
    mid = (lo.x + hi.x) / 2
    rot_back = rot.inverted()
    for o in objects():
        o.data.transform(rot_back)
    c = sum((rot @ centre(o) for o in heads), Vector()) / max(len(heads), 1)
    if bool(heads and c.x < mid) != bool(spec.get("reverse")):    # (bool: [] != False is True)
        rot = Matrix.Rotation(turn + math.pi, 4, "Z")
    for o in objects():
        o.data.transform(rot)
    lo, hi = world_bbox(objects())
    s = spec["length"] / (hi.x - lo.x)
    sy = min(max(spec.get("width", (hi.y - lo.y) * s) / ((hi.y - lo.y) * s), 0.94), 1.06)
    m = Matrix.Diagonal((s, s * sy, s, 1.0)) @ Matrix.Translation(-Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)))
    for o in objects():
        o.data.transform(m)
    # materials
    for o in objects():
        for slot in o.material_slots:
            mat = slot.material
            if mat is None:
                continue
            if mat.name in spec.get("paint", []):
                mat.name = "paint_plain"
            elif mat.name in spec.get("glass", []):
                mat.name = "glass"
    # lamps
    heads = [o for o in objects() if matches(o, spec["head"]) and not matches(o, spec["wheels"])]
    brakes = [o for o in objects() if matches(o, spec["brake"]) and not matches(o, spec["wheels"])
              and o not in heads]
    for o in list(heads):                                       # (a lamp glass may hold the rear lamps
        rear = split_rear(o)                                    # too: those are brake lamps)
        if rear is o:
            heads.remove(o)
        if rear is not None:
            brakes.append(rear)
    join(heads, "lamp_head")
    join(brakes, "lamp_brake")
    inds = [o for o in objects() if matches(o, spec.get("ind", "")) and not o.name.startswith("lamp_")]
    parts = []
    for o in inds:
        parts += separate_loose(o)
    left = [o for o in parts if centre(o).y > 0]                 # (+Y: the left in Blender with x forward)
    right = [o for o in parts if o not in left]
    join(left, "ind_left")
    join(right, "ind_right")
    # wheels: four clusters by the quarter they stand in
    wheels = [o for o in objects() if matches(o, spec["wheels"]) and not o.name.startswith(("lamp_", "ind_"))]
    for name, fx, fy in (("wheel_fl", 1, 1), ("wheel_fr", 1, -1), ("wheel_rl", -1, 1), ("wheel_rr", -1, -1)):
        group = [o for o in wheels if (centre(o).x > 0) == (fx > 0) and (centre(o).y > 0) == (fy > 0)]
        if not group:
            continue
        lo, hi = world_bbox(group)
        piv = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(piv)
        piv.location = ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, (lo.z + hi.z) / 2)
        piv.rotation_euler = (math.pi / 2, 0.0, 0.0)          # its local Z (glTF Y) along the axle
        bpy.context.view_layer.update()
        for o in group:                                         # its origin at the wheel's centre (it
            o.name = "part_" + o.name                           # (only the pivots' names start wheel_)
            o.data.transform(Matrix.Translation(-piv.location))  # spins about it, not about the car's)
            o.location = piv.location
            bpy.context.view_layer.update()
            mw = o.matrix_world.copy()
            o.parent = piv
            o.matrix_world = mw
    rest = [o for o in objects() if o.parent is None and not o.name.startswith(("lamp_", "ind_", "wheel_"))]
    join(rest, "body")
    bpy.ops.export_scene.gltf(filepath=f"{out}/{kind}.glb", export_format="GLB", export_apply=True,
                              export_yup=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    specs = json.load(open(argv[0]))
    for kind in (argv[2:] or specs):
        adapt(kind, specs[kind], argv[1])


main()
