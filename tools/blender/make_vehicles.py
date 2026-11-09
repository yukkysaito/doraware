"""Detailed passenger car models for the GUI, generated in Blender (no external assets).

    blender --background --python tools/blender/make_vehicles.py -- OUT_DIR

writes OUT_DIR/<kind>.glb for sedan, kei, minivan and taxi (`doraware world assets` runs it
when Blender is installed). Each body is a cage of cross-sections along the car smoothed by
subdivision, its wheel arches cut out; then the smooth surface is painted by region (windows
set in behind frames, sills and the bumpers' lower parts trim), lamp lenses, grille and intake
are cut from it (boolean intersections lifted off the surface), and a simple cabin sits behind
the see-through glass. Mirrors, door handles and plates are parts of their own. All surfaces
are single-sided, so a camera inside the roof sees out. Axes (glTF): +X forward, +Y up, the
origin on the ground under the middle of the car. Node names the GUI uses: body (materials
paint, glass, trim), wheel_fl / wheel_fr / wheel_rl / wheel_rr (spinning about their axle),
lamp_head, lamp_brake, ind_left, ind_right (lamps it lights).
"""
import math
import sys

import bmesh
import bpy
from mathutils import Vector

# kind: length, width, height, wheel base, wheel radius, profile (x fraction of the length
# from the rear -> top height), the greenhouse (x fractions: rear window base, roof start,
# roof end, windscreen base), waistline height, clearance
KINDS = {
    "sedan": dict(L=4.5, W=1.76, H=1.45, wb=2.7, r=0.31, belt=0.92, clear=0.17,
                  top=[(0.0, 0.70), (0.025, 0.96), (0.19, 1.0), (0.31, 1.40), (0.6, 1.45), (0.75, 1.0),
                       (0.95, 0.84), (1.0, 0.70)],
                  glass=(0.205, 0.33, 0.6, 0.745)),
    "taxi": dict(L=4.4, W=1.70, H=1.52, wb=2.68, r=0.30, belt=0.93, clear=0.17,
                 top=[(0.0, 0.70), (0.025, 0.95), (0.19, 0.99), (0.31, 1.46), (0.62, 1.52), (0.75, 1.0),
                      (0.95, 0.84), (1.0, 0.70)],
                 glass=(0.205, 0.33, 0.61, 0.745)),
    "kei": dict(L=3.4, W=1.48, H=1.68, wb=2.45, r=0.28, belt=0.92, clear=0.16,
                top=[(0.0, 0.78), (0.03, 1.55), (0.1, 1.68), (0.7, 1.68), (0.86, 0.98), (0.97, 0.82),
                     (1.0, 0.68)],
                glass=(0.02, 0.1, 0.7, 0.865), hatch=True),
    "minivan": dict(L=4.7, W=1.72, H=1.85, wb=2.85, r=0.31, belt=1.0, clear=0.17,
                    top=[(0.0, 0.85), (0.03, 1.72), (0.08, 1.85), (0.67, 1.85), (0.85, 1.02), (0.96, 0.86),
                         (1.0, 0.70)],
                    glass=(0.02, 0.08, 0.67, 0.855), hatch=True),
}
STATIONS = 44


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, color, metallic=0.0, rough=0.5, emission=None, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    m.use_backface_culling = True                                 # single-sided (a camera inside sees out)
    if alpha < 1.0:                                               # see-through (glTF BLEND)
        b.inputs["Alpha"].default_value = alpha
        m.surface_render_method = "BLENDED"
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if emission is not None:
        b.inputs["Emission Color"].default_value = (*emission, 1.0)
        b.inputs["Emission Strength"].default_value = 1.0
    return m


def interp(top, f):
    for (a, ya), (b, yb) in zip(top, top[1:]):
        if a <= f <= b:
            return ya + (yb - ya) * (f - a) / max(b - a, 1e-6)
    return top[-1][1]


def body(k, mats):
    """The body cage: STATIONS sections of 12 points (a rounded section narrowing above the
    waistline), quads between them, end caps; faces in the greenhouse are glass."""
    L, W, belt, clear = k["L"], k["W"], k["belt"], k["clear"]
    rw0, roof0, roof1, ws0 = k["glass"]
    bm = bmesh.new()
    rings = []
    xs = [i / (STATIONS - 1) for i in range(STATIONS)]
    for f in xs:
        x = -L / 2 + f * L
        top = interp(k["top"], f)
        end = min(f, 1 - f) / 0.06
        plan = 0.86 + 0.14 * min(end, 1.0) ** 0.5             # rounded corners in plan
        hw = W / 2 * plan
        cabin = rw0 <= f <= ws0
        ytop = max(top, belt + 0.02)
        roof_hw = hw * 0.78
        lift = 0.16 * max(0.0, 1.0 - min(f, 1 - f) / 0.1) ** 2    # the bumpers' undersides rise to the ends
        bot = clear + lift
        sec = [(bot, 0.0), (bot + 0.02, hw * 0.85), (bot + 0.08, hw * 0.97), (bot + 0.2, hw),
               ((bot + belt) / 2, hw), (belt - 0.1, hw), (belt - 0.03, hw * 0.995), (min(belt, ytop - 0.01), hw * 0.975)]
        if cabin:                                                 # tumblehome: the cabin leans in
            sec += [(belt + 0.02, hw * 0.95), ((belt + ytop) / 2, (hw * 0.95 + roof_hw) / 2), (ytop - 0.04, roof_hw),
                    (ytop - 0.01, roof_hw * 0.92), (ytop, roof_hw * 0.6)]
        else:                                                     # bonnet / boot lid: a crisp shoulder
            sec += [(ytop - 0.03, hw * 0.96), (ytop - 0.012, hw * 0.9), (ytop, hw * 0.7), (ytop + 0.01, hw * 0.3)]
        pts = [(y, z) for y, z in sec] + [(y, -z) for y, z in reversed(sec)]
        pts = pts[1:] if pts[0][1] == 0.0 else pts                # one bottom centre point shared
        ring = [bm.verts.new((x, z, y)) for y, z in pts]          # Blender: x forward, y across, z up
        rings.append((ring, cabin, f))
    n = len(rings[0][0])
    for (ra, _, _), (rb, _, _) in zip(rings, rings[1:]):
        for j in range(n):
            bm.faces.new([ra[j], rb[j], rb[(j + 1) % n], ra[(j + 1) % n]]).material_index = 0
    for ring, _, _ in (rings[0], rings[-1]):                      # caps
        c = bm.verts.new(sum((v.co for v in ring), Vector()) / len(ring))
        for j in range(n):
            f = bm.faces.new([c, ring[j], ring[(j + 1) % n]])
            f.material_index = 0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("body")
    bm.to_mesh(me)
    ob = bpy.data.objects.new("body", me)
    bpy.context.collection.objects.link(ob)
    for m in mats:
        me.materials.append(m)
    sub = ob.modifiers.new("smooth", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier="smooth")
    for poly in me.polygons:
        poly.use_smooth = True
    return ob


def cut_arches(ob, k):
    for ax in (k["L"] / 2 - (k["L"] - k["wb"]) / 2 + 0.0, -k["wb"] / 2 + 0.0):
        x = ax if ax > 0 else ax
        bpy.ops.mesh.primitive_cylinder_add(radius=k["r"] + 0.07, depth=k["W"] + 0.5, vertices=48,
                                            location=(x, 0, k["r"]), rotation=(math.pi / 2, 0, 0))
        cyl = bpy.context.active_object
        mod = ob.modifiers.new("arch", "BOOLEAN")
        mod.object = cyl
        mod.operation = "DIFFERENCE"
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier="arch")
        bpy.data.objects.remove(cyl)


def regions(ob, k, mats):
    """Paint the smoothed body by region: side windows (the B pillar blacked out), windscreen
    and rear window set in behind rubber frames, sills and the bumpers' lower edges trim."""
    me = ob.data
    L, W, belt, clear, top = k["L"], k["W"], k["belt"], k["clear"], k["top"]
    rw0, roof0, roof1, ws0 = k["glass"]
    bm = bmesh.new()
    bm.from_mesh(me)
    glass = []
    for f in bm.faces:
        c, n = f.calc_center_median(), f.normal
        fr = (c.x + L / 2) / L
        ay = abs(c.y)
        h = interp(top, fr)
        m = 0
        if c.z < clear + 0.11:
            m = 2
        elif rw0 < fr < ws0 and c.z > belt + 0.035:
            if abs(n.y) > 0.5 and c.z < h - 0.075 and rw0 + 0.05 < fr < ws0 - 0.04:
                m = 2 if abs(fr - (roof0 + roof1) / 2) < 0.016 else 1
            elif n.x > 0.25 and roof1 - 0.005 < fr < ws0 - 0.012 and ay < W / 2 * 0.6:
                m = 1
            elif n.x < -0.25 and rw0 + 0.012 < fr < roof0 + 0.005 and ay < W / 2 * 0.56:
                m = 1
        elif k.get("hatch") and fr < 0.05 and n.x < -0.5 and belt + 0.06 < c.z < k["H"] - 0.1 and ay < W / 2 * 0.62:
            m = 1                                                 # a hatchback's tailgate window
        f.material_index = m
        if m == 1:
            glass.append(f)
    res = bmesh.ops.inset_region(bm, faces=glass, thickness=0.014, depth=-0.012, use_even_offset=True)
    for f in res["faces"]:
        f.material_index = 2                                      # window rubber
    bm.to_mesh(me)
    bm.free()


def shell(ob, name, mat, size, loc, rot=(0, 0, 0), lift=0.004):
    """The part of the body's surface inside a box (a lamp lens, the grille), lifted off it
    along the normals: it follows the body's curves with clean outlines."""
    part = ob.copy()
    part.data = ob.data.copy()
    part.name = name
    bpy.context.collection.objects.link(part)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    cut = bpy.context.active_object
    cut.scale = size
    cut.data.materials.append(bpy.data.materials.get("cutter") or material("cutter", (1, 0, 1)))
    mod = part.modifiers.new("cut", "BOOLEAN")
    mod.object = cut
    mod.operation = "INTERSECT"
    mod.material_mode = "TRANSFER"
    bpy.context.view_layer.objects.active = part
    bpy.ops.object.modifier_apply(modifier="cut")
    bpy.data.objects.remove(cut)
    bm = bmesh.new()
    bm.from_mesh(part.data)
    slots = [m.name if m else "" for m in part.data.materials]
    inner = [f for f in bm.faces if slots[f.material_index] != "paint"]
    bmesh.ops.delete(bm, geom=inner, context="FACES")            # keep the painted surface only
    for v in bm.verts:
        v.co += v.normal * lift
    bm.to_mesh(part.data)
    bm.free()
    part.data.materials.clear()
    part.data.materials.append(mat)
    for poly in part.data.polygons:
        poly.material_index = 0
    return part


def lamps(ob, k, mats):
    """Head lamps, brake lamps and indicators (named as the GUI expects), grille and intake."""
    L, W, clear, top = k["L"], k["W"], k["clear"], k["top"]
    hw = W / 2 * 0.86                                             # the half width at the ends
    x0, x1 = -L / 2, L / 2
    nose = interp(top, 0.965)
    deck = interp(top, 0.035)
    for s in (1, -1):
        shell(ob, "lamp_head", mats["lamp_head"], (0.5, 0.36, 0.1), (x1, s * (hw - 0.26), nose - 0.09), (s * 0.12, 0, 0))
        shell(ob, "ind_left" if s > 0 else "ind_right", mats["ind_left"], (0.6, 0.1, 0.1),
              (x1 - 0.05, s * (hw - 0.02), nose - 0.09), (s * 0.12, 0, 0))
        if k.get("hatch"):                                        # tall lamps beside the tailgate
            shell(ob, "lamp_brake", mats["lamp_brake"], (0.3, 0.2, 0.3), (x0, s * (hw - 0.05), k["belt"] - 0.02))
            shell(ob, "ind_left" if s > 0 else "ind_right", mats["ind_left"], (0.3, 0.2, 0.07),
                  (x0, s * (hw - 0.05), k["belt"] - 0.23))
        else:
            shell(ob, "lamp_brake", mats["lamp_brake"], (0.3, 0.42, 0.1), (x0, s * (hw - 0.2), deck - 0.15))
            shell(ob, "ind_left" if s > 0 else "ind_right", mats["ind_left"], (0.3, 0.42, 0.035),
                  (x0, s * (hw - 0.2), deck - 0.225))
    shell(ob, "grille", mats["trim"], (0.4, (hw - 0.5) * 2, 0.13), (x1, 0, nose - 0.12), lift=0.003)
    shell(ob, "intake", mats["trim"], (0.4, hw * 1.1, 0.12), (x1, 0, clear + 0.24), lift=0.003)



def interior(k, mats):
    """A cabin seen through the glass: the tub (floor and door panels, facing in), a headliner,
    dashboard, steering wheel (right-hand drive), two front seats and a rear bench."""
    L, W, belt, clear = k["L"], k["W"], k["belt"], k["clear"]
    rw0, roof0, roof1, ws0 = k["glass"]
    x0 = -L / 2
    xa, xb = x0 + (rw0 + 0.03) * L, x0 + (ws0 - 0.01) * L
    yh = W / 2 * 0.86 - 0.04
    m = mats["interior"]
    tub = box("interior", (xb - xa, 2 * yh, belt - clear - 0.2), ((xa + xb) / 2, 0, (belt + clear + 0.2) / 2 - 0.01), m, 0.0)
    bm = bmesh.new()
    bm.from_mesh(tub.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.z > 0.5], context="FACES")
    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))             # seen from inside
    bm.to_mesh(tub.data)
    bm.free()
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x0 + (roof0 + roof1) / 2 * L, 0,
                                     interp(k["top"], (roof0 + roof1) / 2) - 0.07), rotation=(math.pi, 0, 0))
    liner = bpy.context.active_object                             # headliner: seen from below only (a roof
    liner.name = "interior"                                       # camera above it sees the road)
    liner.scale = ((roof1 - roof0) * L + 0.3, W * 0.86 * 0.7, 1)
    liner.data.materials.append(m)
    xd = x0 + ws0 * L - 0.28
    box("interior", (0.36, 2 * yh, 0.18), (xd, 0, belt - 0.07), m, 0.04)                        # dashboard
    bpy.ops.mesh.primitive_torus_add(major_radius=0.18, minor_radius=0.02, location=(xd - 0.3, -yh * 0.5, belt + 0.06),
                                     rotation=(0, math.radians(65), 0), major_segments=24, minor_segments=6)
    bpy.context.active_object.data.materials.append(m)
    xf = x0 + ws0 * L - 0.95                                      # front seats, rear bench
    for xs, ys, w in ((xf, yh * 0.5, 0.5), (xf, -yh * 0.5, 0.5), (xf - 0.85, 0, 2 * yh - 0.1)):
        if xs - 0.3 < xa:
            continue
        zs = clear + 0.36
        box("seat", (0.5, w, 0.12), (xs, ys, zs), m, 0.03)
        box("seat", (0.12, w, 0.6), (xs - 0.27, ys, zs + 0.32), m, 0.04, rot=(0, -0.2, 0))
        if w < 1.0:
            box("seat", (0.1, 0.26, 0.16), (xs - 0.34, ys, zs + 0.7), m, 0.03)


def box(name, size, loc, mat, bevel=0.01, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0:
        b = ob.modifiers.new("bevel", "BEVEL")
        b.width = bevel
        b.segments = 3
        bpy.ops.object.modifier_apply(modifier="bevel")
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def wheel(name, k, x, y, mats):
    r = k["r"]
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=0.21, vertices=40, location=(0, 0, 0),
                                        rotation=(math.pi / 2, 0, 0))
    tyre = bpy.context.active_object
    b = tyre.modifiers.new("bevel", "BEVEL")
    b.width = 0.05
    b.segments = 4
    bpy.ops.object.modifier_apply(modifier="bevel")
    tyre.data.materials.append(mats["tyre"])
    parts = [tyre]
    side = 1 if y > 0 else -1
    bpy.ops.mesh.primitive_cylinder_add(radius=r * 0.66, depth=0.03, vertices=32,
                                        location=(0, side * 0.1, 0), rotation=(math.pi / 2, 0, 0))
    disc = bpy.context.active_object
    disc.data.materials.append(mats["rim_dark"])
    parts.append(disc)
    for s in range(5):                                            # spokes
        a = 2 * math.pi * s / 5
        sp = box(f"spoke{s}", (r * 0.56, 0.035, 0.07), (math.cos(a) * r * 0.32, side * 0.115, math.sin(a) * r * 0.32),
                 mats["rim"], bevel=0.008, rot=(0, -a, 0))
        parts.append(sp)
    bpy.ops.mesh.primitive_torus_add(major_radius=r * 0.64, minor_radius=0.018, location=(0, side * 0.115, 0),
                                     rotation=(math.pi / 2, 0, 0), major_segments=40, minor_segments=8)
    lip = bpy.context.active_object
    lip.data.materials.append(mats["rim"])
    parts.append(lip)
    bpy.ops.mesh.primitive_cylinder_add(radius=r * 0.13, depth=0.06, vertices=16, location=(0, side * 0.12, 0),
                                        rotation=(math.pi / 2, 0, 0))
    hub = bpy.context.active_object
    hub.data.materials.append(mats["rim"])
    parts.append(hub)
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = tyre
    bpy.ops.object.join()
    w = bpy.context.active_object
    w.name = name
    w.location = (x, y, r)
    for p in w.data.polygons:
        p.use_smooth = True
    return w


def make(kind, out):
    clear_scene()
    k = KINDS[kind]
    mats = {"paint": material("paint", (0.6, 0.6, 0.6), 0.5, 0.3), "glass": material("glass", (0.02, 0.03, 0.035), 0.3, 0.04, alpha=0.72),
            "interior": material("interior", (0.045, 0.045, 0.05), 0.0, 0.85),
            "trim": material("trim", (0.04, 0.04, 0.045), 0.0, 0.6), "chrome": material("chrome", (0.8, 0.8, 0.82), 1.0, 0.15),
            "tyre": material("tyre", (0.03, 0.03, 0.03), 0.0, 0.9), "rim": material("rim", (0.7, 0.71, 0.73), 0.9, 0.25),
            "rim_dark": material("rim_dark", (0.12, 0.12, 0.13), 0.6, 0.4),
            "lamp_head": material("lamp_head", (0.9, 0.9, 0.85), 0.2, 0.1),
            "lamp_brake": material("lamp_brake", (0.5, 0.03, 0.03), 0.1, 0.2),
            "ind_left": material("ind_left", (0.6, 0.35, 0.05), 0.1, 0.2),
            "ind_right": material("ind_right", (0.6, 0.35, 0.05), 0.1, 0.2), "plate": material("plate", (0.9, 0.9, 0.88), 0.0, 0.5)}
    ob = body(k, [mats["paint"], mats["glass"], mats["trim"]])
    cut_arches(ob, k)
    regions(ob, k, mats)
    lamps(ob, k, mats)
    interior(k, mats)
    L, W = k["L"], k["W"]
    x0, x1 = -L / 2, L / 2
    for s in (1, -1):
        gx0, gx1 = x0 + k["glass"][0] * L + 0.1, x0 + k["glass"][3] * L - 0.1      # chrome under the side windows
        box("chrome_strip", (gx1 - gx0, 0.015, 0.018), ((gx0 + gx1) / 2, s * (W / 2 * 0.935), k["belt"] + 0.012),
            mats["chrome"], 0.004)
        xm = x0 + k["glass"][3] * L - 0.12
        box("mirror_stem", (0.06, 0.08, 0.04), (xm, s * (W / 2 * 0.93 + 0.02), k["belt"] + 0.02), mats["trim"], 0.01)
        box("mirror", (0.12, 0.2, 0.12), (xm - 0.02, s * (W / 2 * 0.93 + 0.12), k["belt"] + 0.07), mats["paint"], 0.035)
        for ax in (x1 - (L - k["wb"]) / 2, x1 - (L - k["wb"]) / 2 - k["wb"]):   # black arch liners
            bpy.ops.mesh.primitive_cylinder_add(radius=k["r"] + 0.065, depth=0.18, vertices=48,
                                                location=(ax, s * (W / 2 - 0.12), k["r"]), rotation=(math.pi / 2, 0, 0))
            liner = bpy.context.active_object
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
            bm = bmesh.new()
            bm.from_mesh(liner.data)
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if abs(f.normal.y) > 0.5 or f.calc_center_median().z < -0.02],
                             context="FACES")
            bm.to_mesh(liner.data)
            bm.free()
            liner.data.materials.append(mats["trim"])
            liner.name = "arch"
        for xd in (x0 + k["glass"][1] * L + 0.25, x0 + (k["glass"][1] + k["glass"][2]) / 2 * L + 0.35):
            box("handle", (0.14, 0.02, 0.025), (xd, s * (W / 2 * 0.995), k["belt"] - 0.08), mats["chrome"], 0.006)
    box("plate", (0.02, 0.34, 0.17), (x1 + 0.0, 0, k["clear"] + 0.25), mats["plate"], 0.005)
    box("plate", (0.02, 0.34, 0.17), (x0 - 0.0, 0, k["clear"] + 0.33), mats["plate"], 0.005)
    af = x1 - (L - k["wb"]) / 2
    ar = af - k["wb"]
    for name, x, y in (("wheel_fl", af, W / 2 - 0.16), ("wheel_fr", af, -(W / 2 - 0.16)),
                       ("wheel_rl", ar, W / 2 - 0.16), ("wheel_rr", ar, -(W / 2 - 0.16))):
        wheel(name, k, x, y, mats)
    bpy.ops.export_scene.gltf(filepath=f"{out}/{kind}.glb", export_format="GLB", export_apply=True,
                              export_yup=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = argv[0] if argv else "."
    kinds = argv[1:] or list(KINDS)
    for kind in kinds:
        make(kind, out)
        print("wrote", f"{out}/{kind}.glb")


if __name__ == "__main__":
    main()
