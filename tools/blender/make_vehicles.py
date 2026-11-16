"""Detailed passenger car models for the GUI, generated in Blender (no external assets).

    blender --background --python tools/blender/make_vehicles.py -- OUT_DIR

writes OUT_DIR/<kind>.glb for sedan, kei, minivan, taxi, suv, van, truck, kei_truck and bus (`doraware world assets`
runs it when Blender is installed). The truck (a cab-over box truck) and the bus (a city bus) are
rounded boxes with their parts (make_truck, make_bus); the passenger cars are smooth bodies. Each body is a cage of cross-sections along the car smoothed by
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
    "sedan": dict(L=4.5, W=1.76, H=1.45, wb=2.7, r=0.33, belt=0.92, clear=0.17,
                  top=[(0.0, 0.72), (0.025, 0.96), (0.17, 1.0), (0.31, 1.40), (0.58, 1.45), (0.76, 0.99),
                       (0.9, 0.86), (0.97, 0.76), (1.0, 0.6)],                    # a raked screen, the bonnet falling to the nose
                  glass=(0.185, 0.33, 0.58, 0.755)),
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
    "suv": dict(L=4.6, W=1.85, H=1.70, wb=2.7, r=0.36, belt=1.05, clear=0.21,      # a crossover SUV
                top=[(0.0, 0.86), (0.03, 1.52), (0.1, 1.66), (0.62, 1.70), (0.79, 1.10), (0.95, 0.96),
                     (1.0, 0.82)],
                glass=(0.05, 0.11, 0.62, 0.78), hatch=True),
    "van": dict(L=4.7, W=1.70, H=1.98, wb=2.57, r=0.31, belt=1.05, clear=0.18,     # a one-box van (ハイエース型)
                top=[(0.0, 0.86), (0.02, 1.88), (0.06, 1.98), (0.88, 1.98), (0.965, 1.25), (1.0, 0.92)],
                glass=(0.02, 0.06, 0.88, 0.96), hatch=True),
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
        end = min(f, 1 - f) / 0.13
        plan = 0.8 + 0.2 * min(end, 1.0) ** 0.6               # rounded corners in plan (a curved nose and tail)
        hw = W / 2 * plan
        cabin = rw0 <= f <= ws0
        ytop = max(top, belt + 0.02)
        roof_hw = hw * 0.78
        lift = 0.16 * max(0.0, 1.0 - min(f, 1 - f) / 0.1) ** 2    # the bumpers' undersides rise to the ends
        bot = clear + lift
        af = L / 2 - (L - k["wb"]) / 2
        flare = max(max(0.0, 1.0 - abs(x - ax) / (k["r"] + 0.45)) for ax in (af, af - k["wb"]))
        lo = hw * (0.975 + 0.025 * flare ** 0.7)                  # the wings swell over the wheels, the doors between
        sec = [(bot, 0.0), (bot + 0.02, lo * 0.8), (bot + 0.08, lo * 0.93), (bot + 0.22, lo * 0.975),   # (the sills tuck under)
               ((bot + belt) / 2, lo), (belt - 0.1, (lo + hw) / 2), (belt - 0.03, hw * 0.995), (min(belt, ytop - 0.01), hw * 0.975)]
        if cabin:                                                 # tumblehome: the cabin leans in
            sec += [(belt + 0.02, hw * 0.95), ((belt + ytop) / 2, (hw * 0.95 + roof_hw) / 2), (ytop - 0.04, roof_hw),
                    (ytop - 0.01, roof_hw * 0.92), (ytop, roof_hw * 0.6)]
        else:                                                     # bonnet / boot lid: a crisp shoulder
            sec += [(ytop - 0.03, hw * 0.96), (ytop - 0.018, hw * 0.93), (ytop - 0.008, hw * 0.86), (ytop, hw * 0.65),
                    (ytop + 0.01, hw * 0.3)]                      # (as many points as a cabin section)
        pts = [(y, z) for y, z in sec] + [(y, -z) for y, z in reversed(sec)]
        pts = pts[1:] if pts[0][1] == 0.0 else pts                # one bottom centre point shared
        near = max(0.0, 1.0 - min(f, 1 - f) / 0.07)               # the faces of the ends lean in above the
        lean = (-0.45 if f > 0.5 else 0.25) * near                # bumpers (the nose more than the tail)
        ring = [bm.verts.new((x + lean * min(max(0.0, y - 0.48), belt - 0.48), z, y))   # (up to the waistline:
                for y, z in pts]                                  # the profile shapes the glass above it)   # Blender: x forward, y across, z up
        rings.append((ring, cabin, f))
    n = len(rings[0][0])
    assert all(len(r) == n for r, _, _ in rings), "sections of different sizes"
    m = (n + 2) // 2                                              # points per half section (with the bottom centre)
    crease = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    lines = {6: 0.8, 10: 0.6}                                     # the waistline; the bonnet's / roof's edge
    for (ra, _, _), (rb, _, _) in zip(rings, rings[1:]):
        for j in range(n):
            bm.faces.new([ra[j], rb[j], rb[(j + 1) % n], ra[(j + 1) % n]]).material_index = 0
        for i, c in lines.items():                                # feature lines kept crisp through the smoothing
            for j in (i - 1, 2 * m - 2 - i):
                e = bm.edges.get([ra[j], rb[j]])
                if e is not None:
                    e[crease] = c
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
            elif n.x > 0.25 and roof1 - 0.005 < fr < ws0 - 0.012 and ay < W / 2 * 0.66 and abs(n.y) < 0.4:
                m = 1
            elif n.x < -0.25 and rw0 + 0.012 < fr < roof0 + 0.005 and ay < W / 2 * 0.62 and abs(n.y) < 0.4:
                m = 1
        elif k.get("hatch") and fr < 0.06 and n.x < -0.2 and belt + 0.08 < c.z < k["H"] - 0.12 and ay < W / 2 * 0.64:
            m = 1                                                 # a hatchback's tailgate window (a clean
                                                                  # rectangle: by position, not by the normal)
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
    nose = min(interp(top, 0.965), k["belt"] - 0.05)              # (a one-box van's lamps sit under the screen)
    deck = interp(top, 0.035)
    for s in (1, -1):
        shell(ob, "lamp_head", mats["lamp_head"], (0.5, 0.46, 0.1), (x1, s * (hw - 0.25), nose - 0.08), (s * 0.18, 0, 0))   # swept
        shell(ob, "ind_left" if s > 0 else "ind_right", mats["ind_left"], (0.6, 0.34, 0.028),     # a strip under the
              (x1, s * (hw - 0.27), nose - 0.16), (s * 0.18, 0, 0))                               # head lamp
        if k.get("hatch"):                                        # tall lamps beside the tailgate
            shell(ob, "lamp_brake", mats["lamp_brake"], (0.3, 0.2, 0.3), (x0, s * (hw - 0.05), k["belt"] - 0.02))
            shell(ob, "ind_left" if s > 0 else "ind_right", mats["ind_left"], (0.3, 0.2, 0.07),
                  (x0, s * (hw - 0.05), k["belt"] - 0.23))
            shell(ob, "lamp_reverse", mats["lamp_reverse"], (0.3, 0.12, 0.06),                  # the reversing lamp
                  (x0, s * (hw - 0.07), k["belt"] - 0.1), lift=0.007)
        else:
            shell(ob, "lamp_brake", mats["lamp_brake"], (0.3, 0.52, 0.11), (x0, s * (hw - 0.23), deck - 0.12))   # wide clusters
            shell(ob, "ind_left" if s > 0 else "ind_right", mats["ind_left"], (0.3, 0.42, 0.03),
                  (x0, s * (hw - 0.2), deck - 0.19))
            shell(ob, "lamp_reverse", mats["lamp_reverse"], (0.3, 0.13, 0.05),                  # the reversing lamp,
                  (x0, s * (hw - 0.4), deck - 0.12), lift=0.007)                                  # inboard in the cluster
        shell(ob, "lamp_drl", mats["lamp_drl"], (0.5, 0.34, 0.018), (x1, s * (hw - 0.27), nose - 0.035),   # a daytime
              (s * 0.18, 0, 0), lift=0.008)                                                   # running light strip
        shell(ob, "reflector", mats["lamp_brake"], (0.3, 0.1, 0.03), (x0, s * (hw - 0.04), clear + 0.27), lift=0.005)
    shell(ob, "grille", mats["trim"], (0.4, (hw - 0.52) * 2, 0.2), (x1, 0, nose - 0.17), lift=0.003)   # a larger grille
    for dz in (-0.055, 0.0, 0.055):                                # its bars, lifted off it
        shell(ob, "grille_bar", mats["chrome"], (0.4, (hw - 0.56) * 2, 0.014), (x1, 0, nose - 0.17 + dz), lift=0.008)
    shell(ob, "intake", mats["trim"], (0.4, hw * 1.3, 0.1), (x1, 0, clear + 0.22), lift=0.003)
    if not k.get("hatch"):                                        # a red bar joining the tail lamps across the boot lid
        shell(ob, "lamp_bar", mats["lamp_bar"], (0.3, (hw - 0.45) * 2, 0.022), (x0, 0, deck - 0.1), lift=0.005)
    shell(ob, "diffuser", mats["trim"], (0.3, hw * 1.45, 0.11), (x0, 0, clear + 0.15), lift=0.003)   # the rear bumper's
    for dy in (-0.3, -0.1, 0.1, 0.3):                                                               # dark lower part, fins
        shell(ob, "diffuser_fin", mats["seam"], (0.3, 0.012, 0.1), (x0, dy * hw, clear + 0.15), lift=0.006)


def seams(ob, k, mats):
    """Panel gaps: dark hairlines lifted off the paint where the doors, bonnet, boot lid and
    bumpers meet (each a thin slab across the car, so both sides get the same line)."""
    L, W, belt, clear, top = k["L"], k["W"], k["belt"], k["clear"], k["top"]
    rw0, roof0, roof1, ws0 = k["glass"]
    x0 = -L / 2
    g = 0.006                                                     # the gap's width
    lo, hi = clear + 0.12, belt + 0.02                            # doors: sill to waistline
    doors = [x0 + (ws0 - 0.035) * L, x0 + (roof0 + roof1) / 2 * L + 0.02]
    if not k.get("hatch") or k["L"] > 4.0:                        # rear doors behind the B pillar
        doors.append(x0 + (rw0 + 0.075) * L)
    for x in doors:
        shell(ob, "seam", mats["seam"], (g, W + 0.2, hi - lo), (x, 0, (lo + hi) / 2), lift=0.0025)
    zb = clear + 0.12                                             # the doors' bottom edge
    xa, xb = doors[-1], doors[0]
    shell(ob, "seam", mats["seam"], (xb - xa, W + 0.2, g), ((xa + xb) / 2, 0, zb + 0.02), lift=0.0025)
    xw = x0 + ws0 * L + 0.04                                      # the bonnet's rear edge under the screen
    shell(ob, "seam", mats["seam"], (g, W * 0.8, 0.3), (xw, 0, interp(top, ws0 + 0.04)), lift=0.0025)
    nose = interp(top, 0.97)                                      # the bonnet meets the bumper above the lamps
    if nose < belt:                                               # (a one-box van has no bonnet)
        shell(ob, "seam", mats["seam"], (0.5, W + 0.2, g), (L / 2 - 0.1, 0, nose + 0.01), lift=0.0025)
    af = L / 2 - (L - k["wb"]) / 2                                # the wing meets the bumper ahead of the arch
    for x in (af + k["r"] + 0.16, af - k["wb"] - k["r"] - 0.16):
        shell(ob, "seam", mats["seam"], (g, W + 0.2, 0.3), (x, 0, clear + 0.35), lift=0.0025)
    if not k.get("hatch"):                                        # the boot lid
        deck = interp(top, 0.06)
        xr = x0 + (rw0 - 0.01) * L
        shell(ob, "seam", mats["seam"], (g, W * 0.75, 0.2), (xr, 0, interp(top, rw0 - 0.01)), lift=0.0025)
        shell(ob, "seam", mats["seam"], (0.5, W + 0.2, g), (x0 + 0.1, 0, deck - 0.06), lift=0.0025)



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
    bpy.ops.mesh.primitive_cylinder_add(radius=r * 0.76, depth=0.03, vertices=40,       # a large rim (low tyre)
                                        location=(0, side * 0.1, 0), rotation=(math.pi / 2, 0, 0))
    disc = bpy.context.active_object
    disc.data.materials.append(mats["rim_dark"])
    parts.append(disc)
    for s in range(10):                                           # ten slim spokes in pairs
        a = 2 * math.pi * (s // 2) / 5 + (0.13 if s % 2 else -0.13)
        sp = box(f"spoke{s}", (r * 0.62, 0.03, 0.035), (math.cos(a) * r * 0.38, side * 0.115, math.sin(a) * r * 0.38),
                 mats["rim"], bevel=0.006, rot=(0, -a, 0))
        parts.append(sp)
    bpy.ops.mesh.primitive_torus_add(major_radius=r * 0.74, minor_radius=0.016, location=(0, side * 0.115, 0),
                                     rotation=(math.pi / 2, 0, 0), major_segments=48, minor_segments=8)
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
            "lamp_reverse": material("lamp_reverse", (0.82, 0.82, 0.84), 0.2, 0.08),
            "lamp_drl": material("lamp_drl", (0.95, 0.96, 1.0), 0.0, 0.1, emission=(0.6, 0.62, 0.7)),
            "lamp_bar": material("lamp_bar", (0.28, 0.02, 0.02), 0.2, 0.15),
            "ind_left": material("ind_left", (0.6, 0.35, 0.05), 0.1, 0.2),
            "ind_right": material("ind_right", (0.6, 0.35, 0.05), 0.1, 0.2), "plate": material("plate", (0.9, 0.9, 0.88), 0.0, 0.5),
            "seam": material("seam", (0.015, 0.015, 0.018), 0.0, 0.8)}
    ob = body(k, [mats["paint"], mats["glass"], mats["trim"]])
    cut_arches(ob, k)
    regions(ob, k, mats)
    lamps(ob, k, mats)
    seams(ob, k, mats)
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
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))     # (single-sided: seen from inside the arch)
            bm.to_mesh(liner.data)
            bm.free()
            liner.data.materials.append(mats["trim"])
            liner.name = "arch"
            bpy.ops.mesh.primitive_circle_add(radius=k["r"] + 0.07, vertices=48, fill_type="NGON",   # its inner wall:
                                              location=(ax, s * (W / 2 - 0.21), k["r"]), rotation=(-s * math.pi / 2, 0, 0))
            wall = bpy.context.active_object                      # nothing seen through the arch
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
            if wall.data.polygons[0].normal.y * s < 0:
                wall.data.flip_normals()
            wall.data.materials.append(mats["trim"])
            wall.name = "arch"
        for xd in (x0 + k["glass"][1] * L + 0.25, x0 + (k["glass"][1] + k["glass"][2]) / 2 * L + 0.35):
            box("handle", (0.14, 0.02, 0.025), (xd, s * (W / 2 * 0.995), k["belt"] - 0.08), mats["chrome"], 0.006)
    box("plate", (0.02, 0.34, 0.17), (x1 + 0.0, 0, k["clear"] + 0.25), mats["plate"], 0.005)
    box("plate", (0.02, 0.34, 0.17), (x0 - 0.0, 0, k["clear"] + 0.33), mats["plate"], 0.005)
    af = x1 - (L - k["wb"]) / 2
    ar = af - k["wb"]
    for name, x, y in (("wheel_fl", af, W / 2 - 0.13), ("wheel_fr", af, -(W / 2 - 0.13)),   # (near flush with the body)
                       ("wheel_rl", ar, W / 2 - 0.13), ("wheel_rr", ar, -(W / 2 - 0.13))):
        wheel(name, k, x, y, mats)
    bpy.ops.export_scene.gltf(filepath=f"{out}/{kind}.glb", export_format="GLB", export_apply=True,
                              export_yup=True)


# heavy vehicles (sim/traffic VEHICLE_TYPES): length, width, height, wheel radius, front and rear
# axles from the middle (traffic_view.gd: _axle_front / _axle_rear)
HEAVY = {"truck": dict(L=6.6, W=2.05, H=2.9, r=0.38, af=6.6 / 2 - 1.0, ar=-6.6 / 2 + 1.6),
         "kei_truck": dict(L=3.39, W=1.47, H=1.78, r=0.27, af=3.39 / 2 - 0.62, ar=3.39 / 2 - 0.62 - 1.9),
         "bus": dict(L=9.0, W=2.3, H=3.0, r=0.45, af=9.0 / 2 - 1.3, ar=-9.0 / 2 + 2.0)}


def _arches(ob, k, axles, width):
    """Wheel arches cut through ``ob`` at the axles."""
    for ax in axles:
        bpy.ops.mesh.primitive_cylinder_add(radius=k["r"] + 0.07, depth=width + 0.4, vertices=40,
                                            location=(ax, 0.0, k["r"]), rotation=(math.pi / 2, 0, 0))
        cut = bpy.context.active_object
        mod = ob.modifiers.new("arch", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cut
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier="arch")
        bpy.data.objects.remove(cut)


def _heavy_mats():
    return {"paint": material("paint", (0.85, 0.85, 0.83), 0.3, 0.3),
            "glass": material("glass", (0.02, 0.03, 0.035), 0.3, 0.04, alpha=0.8),
            "trim": material("trim", (0.04, 0.04, 0.045), 0.0, 0.6),
            "chrome": material("chrome", (0.8, 0.8, 0.82), 1.0, 0.15),
            "cargo": material("cargo", (0.74, 0.75, 0.76), 0.75, 0.35),
            "band": material("band", (0.08, 0.40, 0.26), 0.2, 0.35),
            "sign": material("sign", (0.05, 0.03, 0.0), 0.0, 0.4, emission=(1.0, 0.45, 0.05)),
            "chassis": material("chassis", (0.06, 0.06, 0.065), 0.4, 0.6),
            "tyre": material("tyre", (0.03, 0.03, 0.03), 0.0, 0.9), "rim": material("rim", (0.7, 0.71, 0.73), 0.9, 0.25),
            "rim_dark": material("rim_dark", (0.12, 0.12, 0.13), 0.6, 0.4),
            "lamp_head": material("lamp_head", (0.9, 0.9, 0.85), 0.2, 0.1),
            "lamp_brake": material("lamp_brake", (0.5, 0.03, 0.03), 0.1, 0.2),
            "ind_left": material("ind_left", (0.6, 0.35, 0.05), 0.1, 0.2),
            "plate": material("plate", (0.9, 0.9, 0.88), 0.0, 0.5),
            "seam": material("seam", (0.015, 0.015, 0.018), 0.0, 0.8)}


def _lamps(m, x, hw, z, rear, size=(0.06, 0.24, 0.14)):
    """Head (or brake) lamps and indicators at both corners of the end at ``x``."""
    for sgn in (1, -1):
        name = "lamp_brake" if rear else "lamp_head"
        box(name, size, (x, sgn * (hw - 0.22), z), m["lamp_brake" if rear else "lamp_head"], 0.01)
        box("ind_left" if sgn > 0 else "ind_right", (size[0], 0.12, 0.08), (x, sgn * (hw - 0.05), z),
            m["ind_left"], 0.01)


def _wheels(k, m, dual_rear):
    hw = k["W"] / 2.0
    for name, x, y in (("wheel_fl", k["af"], hw - 0.2), ("wheel_fr", k["af"], -(hw - 0.2)),
                       ("wheel_rl", k["ar"], hw - 0.2), ("wheel_rr", k["ar"], -(hw - 0.2))):
        wheel(name, k, x, y, m)
        if dual_rear and name in ("wheel_rl", "wheel_rr"):
            wheel(name + "_inner", k, x, y - (0.24 if y > 0 else -0.24), m)


def make_truck(out):
    """A cab-over 2 t box truck (Japanese city delivery): a rounded cab with a large windscreen,
    an aluminium box with ribs and rear doors, a frame with side guards, dual rear wheels."""
    clear_scene()
    k, m = HEAVY["truck"], _heavy_mats()
    L, W, H = k["L"], k["W"], k["H"]
    x0, x1, hw = -L / 2, L / 2, W / 2
    cab_x0 = x1 - 1.75
    cab = box("body", (1.75, W - 0.1, 1.8), ((cab_x0 + x1) / 2, 0, 0.45 + 0.9), m["paint"], 0.12)
    _arches(cab, k, [k["af"]], W)
    box("windscreen", (0.04, W - 0.36, 0.78), (x1 + 0.005, 0, 1.78), m["glass"], 0.03, rot=(0, -0.08, 0))
    for sgn in (1, -1):
        box("side_window", (0.95, 0.03, 0.62), (x1 - 0.75, sgn * (hw - 0.04), 1.8), m["glass"], 0.02)
        box("mirror_arm", (0.05, 0.3, 0.05), (x1 - 0.1, sgn * (hw + 0.1), 1.95), m["trim"], 0.01)
        box("mirror", (0.06, 0.12, 0.4), (x1 - 0.1, sgn * (hw + 0.26), 1.8), m["trim"], 0.02)
        box("handle", (0.14, 0.02, 0.03), (x1 - 1.35, sgn * (hw - 0.04), 1.35), m["chrome"], 0.005)
        box("step", (0.4, 0.12, 0.05), (x1 - 0.85, sgn * (hw - 0.1), 0.42), m["trim"], 0.01)
    box("grille", (0.03, W - 0.6, 0.32), (x1 + 0.01, 0, 1.0), m["trim"], 0.01)
    box("bumper", (0.12, W - 0.08, 0.22), (x1 + 0.02, 0, 0.55), m["trim"], 0.03)
    _lamps(m, x1 + 0.03, hw - 0.05, 0.85, False)
    box("plate", (0.02, 0.34, 0.17), (x1 + 0.09, 0, 0.55), m["plate"], 0.005)
    box_x1 = cab_x0 - 0.1                                              # the aluminium box
    box("cargo", (box_x1 - x0, W, H - 0.95), ((x0 + box_x1) / 2, 0, 0.95 + (H - 0.95) / 2), m["cargo"], 0.03)
    for sgn in (1, -1):
        x = x0 + 0.35
        while x < box_x1 - 0.2:                                        # ribs
            box("rib", (0.05, 0.03, H - 1.0), (x, sgn * (hw + 0.012), 0.95 + (H - 0.95) / 2), m["cargo"], 0.006)
            x += 0.62
        box("guard", (k["af"] - k["ar"] - 2.0, 0.04, 0.05), ((k["af"] + k["ar"]) / 2, sgn * (hw - 0.05), 0.62),
            m["chassis"], 0.005)
        box("guard", (k["af"] - k["ar"] - 2.0, 0.04, 0.05), ((k["af"] + k["ar"]) / 2, sgn * (hw - 0.05), 0.8),
            m["chassis"], 0.005)
    box("door_seam", (0.01, 0.015, H - 1.05), (x0 - 0.002, 0, 0.95 + (H - 0.95) / 2), m["trim"], 0.0)
    for sgn in (1, -1):
        box("door_handle", (0.02, 0.05, 0.5), (x0 - 0.02, sgn * 0.12, 1.75), m["chrome"], 0.005)
        for z in (1.2, 2.5):
            box("hinge", (0.03, 0.1, 0.06), (x0 - 0.015, sgn * (hw - 0.05), z), m["chrome"], 0.005)
    box("frame", (L - 0.6, 0.9, 0.22), (0.0, 0, 0.72), m["chassis"], 0.01)
    box("tank", (0.7, 0.35, 0.35), (k["ar"] + 1.3, -(hw - 0.35), 0.62), m["chrome"], 0.06)
    box("rear_bar", (0.08, W - 0.1, 0.12), (x0 - 0.02, 0, 0.62), m["chassis"], 0.01)
    _lamps(m, x0 - 0.07, hw - 0.1, 0.62, True, size=(0.05, 0.3, 0.1))
    box("plate", (0.02, 0.34, 0.17), (x0 - 0.07, 0, 0.45), m["plate"], 0.005)
    _wheels(k, m, dual_rear=True)
    bpy.ops.export_scene.gltf(filepath=f"{out}/truck.glb", export_format="GLB", export_apply=True, export_yup=True)


def make_kei_truck(out):
    """A kei truck (軽トラ): a short cab-over cab with a near-vertical windscreen and a flat bed
    with low side and tail gates (あおり), single rear wheels."""
    clear_scene()
    k, m = HEAVY["kei_truck"], _heavy_mats()
    L, W, H = k["L"], k["W"], k["H"]
    x0, x1, hw = -L / 2, L / 2, W / 2
    cab_x0 = x1 - 1.25
    cab = box("body", (1.25, W - 0.04, H - 0.42), ((cab_x0 + x1) / 2, 0, 0.42 + (H - 0.42) / 2), m["paint"], 0.1)
    _arches(cab, k, [k["af"]], W)
    box("windscreen", (0.04, W - 0.24, 0.62), (x1 + 0.005, 0, H - 0.42), m["glass"], 0.03, rot=(0, -0.12, 0))
    box("rear_window", (0.03, W - 0.4, 0.34), (cab_x0 - 0.005, 0, H - 0.4), m["glass"], 0.02)
    for sgn in (1, -1):
        box("side_window", (0.6, 0.03, 0.46), (x1 - 0.5, sgn * (hw - 0.02), H - 0.42), m["glass"], 0.02)
        box("mirror", (0.05, 0.1, 0.16), (x1 - 0.05, sgn * (hw + 0.1), H - 0.55), m["trim"], 0.02)
        box("handle", (0.12, 0.02, 0.03), (x1 - 0.95, sgn * (hw - 0.01), 1.0), m["chrome"], 0.005)
    box("grille", (0.03, W - 0.5, 0.12), (x1 + 0.01, 0, 0.82), m["trim"], 0.01)
    box("bumper", (0.1, W - 0.04, 0.16), (x1 + 0.02, 0, 0.45), m["trim"], 0.03)
    _lamps(m, x1 + 0.02, hw - 0.05, 0.68, False, size=(0.05, 0.2, 0.12))
    box("plate", (0.02, 0.33, 0.165), (x1 + 0.08, 0, 0.45), m["plate"], 0.005)
    bed_x1 = cab_x0 - 0.06                                                  # the flat bed and its gates
    box("bed", (bed_x1 - x0, W, 0.06), ((x0 + bed_x1) / 2, 0, 0.72), m["paint"], 0.01)
    for sgn in (1, -1):
        box("side_gate", (bed_x1 - x0, 0.04, 0.3), ((x0 + bed_x1) / 2, sgn * (hw - 0.02), 0.9), m["paint"], 0.01)
    box("tail_gate", (0.04, W, 0.3), (x0 + 0.02, 0, 0.9), m["paint"], 0.01)
    box("guard_frame", (0.05, W - 0.1, 0.5), (bed_x1 - 0.02, 0, 1.0), m["chassis"], 0.01)   # the cab guard
    box("frame", (L - 0.5, 0.7, 0.14), (0.0, 0, 0.55), m["chassis"], 0.01)
    _lamps(m, x0 - 0.03, hw - 0.08, 0.6, True, size=(0.05, 0.22, 0.1))
    box("plate", (0.02, 0.33, 0.165), (x0 - 0.04, 0, 0.45), m["plate"], 0.005)
    _wheels(k, m, dual_rear=False)
    bpy.ops.export_scene.gltf(filepath=f"{out}/kei_truck.glb", export_format="GLB", export_apply=True,
                              export_yup=True)


def make_bus(out):
    """A mid-size Japanese city bus: a rounded box body, a large windscreen under a destination
    display, a band of side windows with pillars, the front and middle doors on the left (the kerb
    side when driving on the left), a roof air conditioner, a green band and rear lamps."""
    clear_scene()
    k, m = HEAVY["bus"], _heavy_mats()
    L, W, H = k["L"], k["W"], k["H"]
    x0, x1, hw = -L / 2, L / 2, W / 2
    body = box("body", (L, W, H - 0.32), (0, 0, 0.32 + (H - 0.32) / 2), m["paint"], 0.18)
    _arches(body, k, [k["af"], k["ar"]], W)
    box("windscreen", (0.04, W - 0.2, 1.45), (x1 + 0.01, 0, 1.75), m["glass"], 0.04, rot=(0, -0.04, 0))
    box("destination", (0.05, W - 0.5, 0.22), (x1 + 0.015, 0, 2.68), m["sign"], 0.01)
    box("rear_window", (0.04, W - 0.5, 0.7), (x0 - 0.01, 0, 2.1), m["glass"], 0.03)
    box("rear_grille", (0.03, W - 0.7, 0.5), (x0 - 0.01, 0, 1.0), m["trim"], 0.01)
    for sgn in (1, -1):
        box("windows", (L - 1.6, 0.03, 1.1), (-0.2, sgn * (hw + 0.002), 1.95), m["glass"], 0.02)
        x = x0 + 0.5
        while x < x1 - 1.0:                                            # window pillars
            box("pillar", (0.09, 0.035, 1.1), (x, sgn * (hw + 0.006), 1.95), m["trim"], 0.005)
            x += 1.25
        box("band", (L - 0.4, 0.02, 0.16), (0, sgn * (hw + 0.004), 1.25), m["band"], 0.005)
        box("skirt", (L - 0.4, 0.02, 0.12), (0, sgn * (hw + 0.004), 0.45), m["trim"], 0.005)
        box("mirror_arm", (0.35, 0.05, 0.05), (x1 + 0.15, sgn * (hw - 0.2), 2.35), m["trim"], 0.01)
        box("mirror", (0.06, 0.16, 0.42), (x1 + 0.32, sgn * (hw - 0.2), 2.15), m["trim"], 0.02)
    for xa, xb in ((x1 - 1.15, x1 - 0.2), (-0.7, 0.45)):                 # doors on the left (+Y)
        box("door", (xb - xa, 0.04, 2.2), ((xa + xb) / 2, hw + 0.01, 0.35 + 1.1), m["glass"], 0.02)
        box("door_frame", (0.06, 0.05, 2.2), ((xa + xb) / 2, hw + 0.014, 0.35 + 1.1), m["trim"], 0.005)
    box("aircon", (2.6, 1.6, 0.25), (-0.4, 0, H + 0.12), m["paint"], 0.08)
    box("bumper", (0.12, W - 0.05, 0.3), (x1 + 0.02, 0, 0.45), m["trim"], 0.03)
    box("bumper", (0.12, W - 0.05, 0.3), (x0 - 0.02, 0, 0.45), m["trim"], 0.03)
    _lamps(m, x1 + 0.03, hw - 0.02, 0.75, False, size=(0.06, 0.3, 0.16))
    _lamps(m, x0 - 0.03, hw - 0.02, 0.95, True, size=(0.06, 0.18, 0.4))
    box("plate", (0.02, 0.34, 0.17), (x1 + 0.09, 0, 0.45), m["plate"], 0.005)
    box("plate", (0.02, 0.34, 0.17), (x0 - 0.09, 0, 0.45), m["plate"], 0.005)
    _wheels(k, m, dual_rear=False)
    bpy.ops.export_scene.gltf(filepath=f"{out}/bus.glb", export_format="GLB", export_apply=True, export_yup=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = argv[0] if argv else "."
    kinds = argv[1:] or list(KINDS) + list(HEAVY)
    for kind in kinds:
        {"truck": make_truck, "bus": make_bus, "kei_truck": make_kei_truck}.get(kind, lambda o: make(kind, o))(out)
        print("wrote", f"{out}/{kind}.glb")


if __name__ == "__main__":
    main()
