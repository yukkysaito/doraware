"""Street props for the generated town, generated in Blender (no external assets).

    blender --background --python tools/blender/make_props.py -- OUT_DIR [KIND ...]

writes OUT_DIR/<kind>.glb for street_light, banner and bollard (`doraware world assets` runs
it when Blender is installed):

* street_light: a tapered steel pole on a base cover, an arm curving out to a slim LED
  luminaire (its lens underneath) 1.75 m out at 8.1 m, as the GUI's lamp and its night light
  (street_view.gd) expect;
* banner: two brackets on the pole and a fabric banner hanging between them, facing along the
  street (the GUI tints it per light);
* bollard: a stainless steel bollard (車止め) with a domed cap and two reflective bands.

Axes (glTF): +X the arm's direction (out over the road), +Y up, the origin at the pole's
foot on the sidewalk. Node names the GUI uses: banner (tinted), lamp (the lens); the other
nodes keep their materials.
"""
import math
import sys

import bpy

KINDS = ("street_light", "banner", "bollard")
ARM_OUT, HEAD_Y = 1.75, 8.1          # [m] street_view.gd: the lamp head 1.75 m out, 8.1 m up


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, color, metallic=0.0, rough=0.5, emission=None, double=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if emission is not None:
        b.inputs["Emission Color"].default_value = (*emission, 1.0)
        b.inputs["Emission Strength"].default_value = 1.0
    m.use_backface_culling = not double
    return m


def _new(obj, mat, smooth=True):
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = smooth
    return obj


def cylinder(r0, r1, z0, z1, mat, x=0.0, y=0.0, verts=16, smooth=True):
    """A (tapered) cylinder along Blender Z (up) from z0 to z1 at (x, y)."""
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r0, radius2=r1, depth=z1 - z0,
                                    location=(x, y, (z0 + z1) / 2.0))
    return _new(bpy.context.active_object, mat, smooth)


def box(x0, x1, y0, y1, z0, z1, mat, bevel=0.0):
    """Blender axes: x along the arm, y across (glTF -Z), z up."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    ob = bpy.context.active_object
    ob.scale = (x1 - x0, y1 - y0, z1 - z0)
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        bpy.ops.object.modifier_apply(modifier="bevel")
    return _new(ob, mat, smooth=bevel > 0)


def tube_arc(points, radius, mat):
    """A tube along a polyline of (x, z) points in the x-z plane (a curve with a bevel)."""
    cu = bpy.data.curves.new("arm", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 3
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for p, (x, z) in zip(sp.points, points):
        p.co = (x, 0.0, z, 1.0)
    ob = bpy.data.objects.new("arm", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    return _new(bpy.context.active_object, mat)


def join(objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = name
    return ob


def street_light():
    steel = material("steel", (0.46, 0.48, 0.50), 0.7, 0.42)
    dark = material("housing", (0.20, 0.21, 0.22), 0.5, 0.45)
    lens = material("lens", (0.92, 0.92, 0.88), 0.0, 0.2, emission=(0.0, 0.0, 0.0))
    parts = [cylinder(0.115, 0.07, 0.0, 7.55, steel, verts=20),
             box(-0.17, 0.17, -0.17, 0.17, 0.0, 0.55, steel, bevel=0.02),          # the base cover
             cylinder(0.075, 0.075, 0.55, 0.62, steel, verts=20)]
    arc = [(0.0, 7.5)]                                                            # up, then out
    for k in range(1, 9):
        a = k / 8.0 * math.pi / 2.0
        arc.append((0.55 - 0.55 * math.cos(a), 7.5 + 0.55 * math.sin(a)))
    arc.append((ARM_OUT - 0.3, 8.05 + 0.03))
    parts.append(tube_arc(arc, 0.045, steel))
    join(parts, "pole")
    head = box(ARM_OUT - 0.42, ARM_OUT + 0.36, -0.16, 0.16, HEAD_Y - 0.05, HEAD_Y + 0.07, dark, bevel=0.03)
    join([head], "housing")
    lamp = box(ARM_OUT - 0.32, ARM_OUT + 0.28, -0.12, 0.12, HEAD_Y - 0.065, HEAD_Y - 0.05, lens)
    join([lamp], "lamp")


def banner():
    steel = material("steel", (0.46, 0.48, 0.50), 0.7, 0.42)
    cloth = material("banner", (0.9, 0.9, 0.9), 0.0, 0.85, double=True)
    arms = []
    for z in (4.0, 5.55):                    # brackets out over the sidewalk's road side
        arms.append(cylinder(0.018, 0.018, 0.0, 0.62, steel, verts=8))
        ob = arms[-1]
        ob.rotation_euler = (0.0, math.pi / 2.0, 0.0)
        ob.location = (0.05 + 0.31, 0.0, z)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.transform_apply(rotation=True, location=True)
        arms.append(cylinder(0.03, 0.03, z - 0.04, z + 0.04, steel, x=0.66, verts=8))
    join(arms, "bracket")
    # the banner: a cloth panel between the brackets, its plane across the street's axis (it faces
    # the traffic along the street), slightly bowed
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=10, size=1.0)
    ob = bpy.context.active_object
    for v in ob.data.vertices:
        u, w = v.co.x + 0.5, v.co.y + 0.5     # 0..1 across, 0..1 up
        v.co = (0.1 + u * 0.52, 0.012 * math.sin(math.pi * u) * (1.0 - 0.4 * w), 4.03 + w * 1.48)
    _new(ob, cloth, smooth=True)
    join([ob], "banner")


def bollard():
    steel = material("stainless", (0.70, 0.71, 0.72), 0.9, 0.28)
    band = material("reflector", (0.95, 0.72, 0.05), 0.0, 0.35)
    body = cylinder(0.057, 0.057, 0.0, 0.78, steel, verts=20)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=8, radius=0.057, location=(0.0, 0.0, 0.78))
    cap = _new(bpy.context.active_object, steel)
    join([body, cap], "body")
    join([cylinder(0.059, 0.059, 0.60, 0.66, band, verts=20), cylinder(0.059, 0.059, 0.50, 0.54, band, verts=20)],
         "band")


def build(kind, out_dir):
    clear_scene()
    {"street_light": street_light, "banner": banner, "bollard": bollard}[kind]()
    bpy.ops.export_scene.gltf(filepath=f"{out_dir}/{kind}.glb", export_format="GLB", export_yup=True,
                              export_apply=True, use_selection=False)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out_dir, kinds = argv[0], argv[1:] or list(KINDS)
    for kind in kinds:
        build(kind, out_dir)


if __name__ == "__main__":
    main()
