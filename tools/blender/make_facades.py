"""Facade trims for the generated town's urban walls, generated in Blender (no external assets).

    blender --background --python tools/blender/make_facades.py -- OUT_DIR [KIND ...]

writes OUT_DIR/<kind>.glb for window_0, window_1, window_2, window_3 (the facade shader's narrow,
wide, ribbon and classic windows), shop (a ground floor shop front), shop_classic (the classic
facades' arcade) and the windows' variants window_<type>_<variant> (KINDS; a building takes one); `doraware world assets` runs it when
Blender is installed. Each is one bay of a storey (BAY wide, STOREY high) of what stands out of
the wall round the opening that facade.gdshader draws there (its glass and reveals stay the
shader's): surrounds, sills, hoods, bands, fins, pilasters and the fascia's ledges, with
bevelled edges that catch the light. Axes (glTF): +X along the wall, +Y up, +Z out of the wall;
the origin on the wall at the bottom of the bay's middle. Nodes: trim (tinted by the GUI to the
building) and metal (dark anodised).
"""
import math
import sys

import bmesh
import bpy

BAY, STOREY = 3.0, 3.2               # [m] facade.gdshader: bay, storey (meshkit / buildings.py BAY, STOREY)
# the openings as facade.gdshader cuts them (fractions of the bay and the storey)
SIDE = {"window_0": 0.22, "window_1": 0.12, "window_2": 0.03}
BOTTOM, TOP = 0.30, 0.80             # upper floors
SHOP = dict(side=0.04, bottom=0.04, top=0.78, fascia=(0.82, 0.97))
CLASSIC = dict(side=0.27, bottom=0.22, top=0.76)                 # type 3 upper floors
ARCADE = dict(side=0.14, bottom=0.04, top=0.80)                  # type 3 ground floor
KINDS = ("window_0", "window_1", "window_2", "window_3", "shop", "shop_classic",
         "window_0_balcony", "window_0_parapet", "window_0_box", "window_1_louver", "window_2_fins",
         "shop_shutter", "window_3_balustrade", "window_3_arch")
# variants (a building takes one for all its upper floors): the type's trims and, out of the wall,
# a balcony with a metal railing, a balcony with a solid parapet (an apartment block's), a deep
# frame round the window, sunshade louvers over it, deep vertical fins between the bays


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, color, metallic=0.0, rough=0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


class Part:
    """Boxes of one material gathered into one object; their faces against the wall are left out."""

    def __init__(self, name, mat):
        self.name, self.mat, self.boxes = name, mat, []

    def box(self, x0, x1, y0, y1, out, bevel=0.012, off=0.0):
        """x along the wall, y up, ``out`` [m] out of the wall (Blender: -Y); ``off``: from this far
        out of the wall (a part standing off it, e.g. a balcony's railing) instead of from the wall."""
        if x1 - x0 > 1e-3 and y1 - y0 > 1e-3 and out - off > 1e-3:
            self.boxes.append((x0, x1, y0, y1, out, bevel, off))

    def front_box(self, x0, x1, y0, y1, out0, out1, bevel=0.006):
        """A box from ``out0`` to ``out1`` out of the wall."""
        self.box(x0, x1, y0, y1, out1, bevel, out0)

    def slab(self, points, out):
        """A flat shape in the wall's plane (x along, y up; counter-clockwise) standing ``out``."""
        self.boxes.append(("slab", [tuple(p) for p in points], out))

    def build(self):
        if not self.boxes:
            return None
        slabs = [b for b in self.boxes if b[0] == "slab"]
        self.boxes = [b for b in self.boxes if b[0] != "slab"]
        extra = []
        for _, pts, out in slabs:
            bm = bmesh.new()
            front = [bm.verts.new((x, -out, y)) for x, y in pts]
            back = [bm.verts.new((x, 0.0, y)) for x, y in pts]
            bm.faces.new(front[::-1])
            n = len(pts)
            for i in range(n):
                j = (i + 1) % n
                bm.faces.new([front[i], front[j], back[j], back[i]])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            me = bpy.data.meshes.new("slab")
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new("slab", me)
            bpy.context.scene.collection.objects.link(ob)
            extra.append(ob)
        if not self.boxes and not extra:
            return None
        objs = []
        for x0, x1, y0, y1, out, bevel, off in self.boxes:
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:                       # Blender: X along, -Y out of the wall, Z up
                v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
                v.co.y = -(off + (v.co.y + 0.5) * (out - off))
                v.co.z = y0 + (v.co.z + 0.5) * (y1 - y0)
            me = bpy.data.meshes.new("box")
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new("box", me)
            bpy.context.scene.collection.objects.link(ob)
            mod = ob.modifiers.new("bevel", "BEVEL")
            mod.width = min(bevel, (out - off) / 3.0, (x1 - x0) / 3.0, (y1 - y0) / 3.0)
            mod.segments = 1
            mod.limit_method = "NONE"
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier="bevel")
            objs.append(ob)
        objs += extra
        bpy.ops.object.select_all(action="DESELECT")
        for ob in objs:
            ob.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        ob = bpy.context.view_layer.objects.active
        ob.name = ob.data.name = self.name
        bm = bmesh.new()                             # the faces against the wall are never seen
        bm.from_mesh(ob.data)
        back = [f for f in bm.faces if f.normal.y > 0.9 and all(v.co.y > -1e-4 for v in f.verts)]
        bmesh.ops.delete(bm, geom=back, context="FACES")
        bm.to_mesh(ob.data)
        bm.free()
        ob.data.materials.append(self.mat)
        for p in ob.data.polygons:
            p.use_smooth = False
        return ob


def window(kind, trim, metal):
    side = SIDE[kind]
    ox = BAY / 2.0 - side * BAY                  # the opening: |x| < ox, y0 < y < y1
    y0, y1 = BOTTOM * STOREY, TOP * STOREY
    if kind == "window_0":                       # punched: a moulded surround, sill and hood
        w = 0.12
        trim.box(-ox - w, -ox, y0 - 0.02, y1 + w, 0.05)
        trim.box(ox, ox + w, y0 - 0.02, y1 + w, 0.05)
        trim.box(-ox, ox, y1, y1 + w, 0.05)
        trim.box(-ox - w - 0.06, ox + w + 0.06, y0 - 0.09, y0, 0.11)          # sill
        trim.box(-ox - w - 0.04, ox + w + 0.04, y1 + w, y1 + w + 0.07, 0.09)   # hood
        trim.box(-ox - w - 0.08, ox + w + 0.08, y1 + w + 0.07, y1 + w + 0.11, 0.12)
    elif kind == "window_1":                     # wide: a slim frame, a metal sill, a slab band
        w = 0.07
        trim.box(-ox - w, -ox, y0, y1, 0.035)
        trim.box(ox, ox + w, y0, y1, 0.035)
        trim.box(-ox - w, ox + w, y1, y1 + w, 0.035)
        metal.box(-ox - w - 0.03, ox + w + 0.03, y0 - 0.05, y0, 0.08, bevel=0.006)
        trim.box(-BAY / 2.0, BAY / 2.0, 0.0, 0.16, 0.05)                         # the storey's slab
    else:                                        # ribbon: spandrel bands and fins between the bays
        trim.box(-BAY / 2.0, BAY / 2.0, y0 - 0.30, y0, 0.07)
        trim.box(-BAY / 2.0, BAY / 2.0, y1, y1 + 0.14, 0.07)
        for x in (-BAY / 2.0, BAY / 2.0 - 0.06):                                 # half a fin each side
            trim.box(x, x + 0.06, y0 - 0.30, y1 + 0.14, 0.16, bevel=0.008)
        metal.box(-ox, ox, y0 - 0.03, y0, 0.05, bevel=0.005)


def classic_variant(kind, trim):
    """Type 3's variants: a balustrade under the window (balusters between a plinth and a rail) or
    an arched head (a segmental arch of voussoirs and a keystone) instead of the pediment."""
    extra = kind.rsplit("_", 1)[1]
    ox = BAY / 2.0 - CLASSIC["side"] * BAY
    y0, y1 = CLASSIC["bottom"] * STOREY, CLASSIC["top"] * STOREY
    w = 0.14
    if extra == "arch":
        trim.box(-ox - w, -ox, y0, y1, 0.06)                                         # the architrave's jambs
        trim.box(ox, ox + w, y0, y1, 0.06)
        r_in, r_out = ox, ox + w + 0.06
        for k in range(9):                                                          # voussoirs
            a0, a1 = math.radians(180 - k * 20), math.radians(180 - (k + 1) * 20 + 2)
            pts = [(r_in * math.cos(a0), y1 + 0.35 * math.sin(a0)), (r_out * math.cos(a0), y1 + 0.5 * math.sin(a0)),
                   (r_out * math.cos(a1), y1 + 0.5 * math.sin(a1)), (r_in * math.cos(a1), y1 + 0.35 * math.sin(a1))]
            trim.slab(pts, 0.09)
        trim.slab([(-0.12, y1 + 0.28), (0.12, y1 + 0.28), (0.16, y1 + 0.62), (-0.16, y1 + 0.62)], 0.14)   # keystone
        trim.box(-ox - w - 0.06, ox + w + 0.06, y0 - 0.10, y0, 0.15)                 # sill
    for x in (-BAY / 2.0, BAY / 2.0 - 0.13):                                        # pilasters (halves)
        trim.box(x, x + 0.13, 0.16, STOREY - 0.22, 0.10)
    trim.box(-BAY / 2.0, BAY / 2.0, 0.0, 0.16, 0.09)                                 # string course


def balustrade(trim):
    """A balustrade under a classic window: a plinth, balusters and a rail across the opening."""
    ox = BAY / 2.0 - CLASSIC["side"] * BAY
    y0 = CLASSIC["bottom"] * STOREY
    trim.box(-ox - 0.1, ox + 0.1, 0.16, 0.24, 0.22)                                  # plinth
    trim.box(-ox - 0.12, ox + 0.12, y0 - 0.10, y0, 0.24)                             # rail (the sill)
    x = -ox
    while x < ox - 0.05:
        trim.box(x + 0.03, x + 0.10, 0.24, y0 - 0.10, 0.16, bevel=0.02)             # balusters
        x += 0.15


def window_variant(kind, trim, metal):
    base, extra = kind.rsplit("_", 1)
    window(base, trim, metal)
    side = SIDE[base]
    ox = BAY / 2.0 - side * BAY
    y0, y1 = BOTTOM * STOREY, TOP * STOREY
    if extra in ("balcony", "parapet"):
        depth, h = 1.05, 1.1
        trim.box(-BAY / 2.0, BAY / 2.0, -0.18, 0.0, depth, bevel=0.01)             # the slab
        trim.box(-BAY / 2.0, -BAY / 2.0 + 0.04, 0.0, 2.3, depth - 0.12, bevel=0.005)   # the partition
        #                                     (隔て板) between this bay's balcony and the next
        if extra == "parapet":                                                      # a solid parapet
            trim.front_box(-BAY / 2.0, BAY / 2.0, 0.0, h - 0.06, depth - 0.10, depth)
            metal.front_box(-BAY / 2.0, BAY / 2.0, h - 0.06, h, depth - 0.12, depth + 0.02)
        else:                                                                       # a railing
            metal.front_box(-BAY / 2.0, BAY / 2.0, h - 0.05, h, depth - 0.06, depth)    # top rail
            metal.front_box(-BAY / 2.0, BAY / 2.0, 0.08, 0.12, depth - 0.05, depth - 0.01)
            x = -BAY / 2.0 + 0.06
            while x < BAY / 2.0 - 0.04:                                             # balusters
                metal.front_box(x, x + 0.025, 0.12, h - 0.05, depth - 0.045, depth - 0.02)
                x += 0.12
    elif extra == "box":                                                            # a deep frame
        w, d = 0.16, 0.38
        trim.box(-ox - w, -ox, y0 - w, y1 + w, d)
        trim.box(ox, ox + w, y0 - w, y1 + w, d)
        trim.box(-ox, ox, y1, y1 + w, d)
        trim.box(-ox, ox, y0 - w, y0, d)
    elif extra == "louver":                                                         # sunshade louvers
        for k in range(3):
            y = y1 + 0.12 + k * 0.11
            metal.box(-ox - 0.15, ox + 0.15, y, y + 0.03, 0.55 - 0.1 * k, bevel=0.004)
        for x in (-ox - 0.15, ox + 0.12):                                           # their brackets
            metal.box(x, x + 0.03, y1 + 0.10, y1 + 0.45, 0.56, bevel=0.004)
    elif extra == "fins":                                                           # deep vertical fins
        for x in (-BAY / 2.0, BAY / 2.0 - 0.05):
            trim.box(x, x + 0.05, 0.0, STOREY, 0.55, bevel=0.008)


def classic_window(trim):
    """Type 3: an architrave round a tall window, a pediment over it, a sill on corbels; pilasters
    with capitals at the bay's edges (halves) and a string course at the slab."""
    ox = BAY / 2.0 - CLASSIC["side"] * BAY
    y0, y1 = CLASSIC["bottom"] * STOREY, CLASSIC["top"] * STOREY
    w = 0.14
    trim.box(-ox - w, -ox, y0, y1 + w, 0.06)
    trim.box(ox, ox + w, y0, y1 + w, 0.06)
    trim.box(-ox, ox, y1, y1 + w, 0.06)
    trim.box(-ox - w - 0.08, ox + w + 0.08, y1 + w, y1 + w + 0.07, 0.15)            # the pediment's ledge
    b = ox + w + 0.06
    trim.slab([(-b, y1 + w + 0.07), (b, y1 + w + 0.07), (0.0, y1 + w + 0.45)], 0.12)   # the pediment
    trim.box(-ox - w - 0.06, ox + w + 0.06, y0 - 0.10, y0, 0.15)                     # sill
    for x in (-ox, ox - 0.12):                                                      # corbels under it
        trim.box(x, x + 0.12, y0 - 0.32, y0 - 0.10, 0.11, bevel=0.01)
    for x in (-BAY / 2.0, BAY / 2.0 - 0.13):                                        # pilasters (halves)
        trim.box(x, x + 0.13, 0.16, STOREY - 0.22, 0.10)
        trim.box(x - (0.03 if x < 0 else 0.0), x + 0.13 + (0.0 if x < 0 else 0.03), STOREY - 0.22,
                 STOREY - 0.08, 0.15)                                                # capitals
    trim.box(-BAY / 2.0, BAY / 2.0, 0.0, 0.16, 0.09)                                 # string course


def arcade(trim):
    """Type 3's ground floor: rusticated piers between arches (spandrels fill the opening's top
    corners round the arch), a keystone, an entablature and a cornice over it."""
    ox = BAY / 2.0 - ARCADE["side"] * BAY
    y1 = ARCADE["top"] * STOREY
    yc = y1 - ox                                                                    # the arch's centre
    for x in (-BAY / 2.0, ox):                                                      # rusticated piers
        y = 0.0
        while y < y1 - 0.05:
            trim.box(x, x + (BAY / 2.0 - ox), y, min(y + 0.37, y1), 0.13, bevel=0.02)
            y += 0.41
    for sgn in (-1.0, 1.0):                                                         # spandrels
        arc = [(sgn * ox * math.cos(math.radians(a)), yc + ox * math.sin(math.radians(a)))
               for a in range(0, 91, 10)]
        pts = arc + [(0.0, y1), (sgn * ox, y1)]
        trim.slab(pts if sgn < 0 else pts[::-1], 0.05)
    trim.slab([(-0.11, y1 - 0.28), (0.11, y1 - 0.28), (0.16, y1 + 0.06), (-0.16, y1 + 0.06)], 0.12)  # keystone
    trim.box(-BAY / 2.0, BAY / 2.0, y1 + 0.06, STOREY - 0.12, 0.14)                 # entablature
    trim.box(-BAY / 2.0, BAY / 2.0, STOREY - 0.12, STOREY + 0.02, 0.26)             # cornice


def shop(trim, metal):
    ox = BAY / 2.0 - SHOP["side"] * BAY
    y1 = SHOP["top"] * STOREY
    f0, f1 = (v * STOREY for v in SHOP["fascia"])
    for x in (-BAY / 2.0, ox):                                                   # pilasters (halves)
        trim.box(x, x + (BAY / 2.0 - ox), 0.0, f0 - 0.02, 0.12)
    trim.box(-BAY / 2.0, BAY / 2.0, f0 - 0.06, f0, 0.10)                          # the fascia's ledges
    trim.box(-BAY / 2.0, BAY / 2.0, f1, f1 + 0.08, 0.26)
    trim.box(-BAY / 2.0, BAY / 2.0, f1 + 0.08, f1 + 0.11, 0.30, bevel=0.006)
    metal.box(-ox, ox, 0.0, SHOP["bottom"] * STOREY, 0.03, bevel=0.004)           # the stall riser
    metal.box(-ox, ox, y1, y1 + 0.05, 0.05, bevel=0.004)                          # the head frame


def shop_shutter(trim, metal):
    """A shop front closed for the day: the roller shutter down over the opening (its slats as
    shallow ribs), its housing under the fascia and the guide rails at its sides."""
    shop(trim, metal)
    ox = BAY / 2.0 - SHOP["side"] * BAY
    y1 = SHOP["top"] * STOREY
    metal.box(-ox - 0.02, ox + 0.02, y1 - 0.30, y1, 0.22, bevel=0.01)              # the housing
    for x in (-ox - 0.02, ox - 0.04):
        metal.box(x, x + 0.06, 0.0, y1 - 0.30, 0.09, bevel=0.004)                   # guide rails
    slats = Part("shutter", material("shutter", (0.55, 0.56, 0.57), 0.5, 0.45))
    y = 0.0
    while y < y1 - 0.32:
        slats.box(-ox + 0.02, ox - 0.02, y, min(y + 0.09, y1 - 0.30), 0.07, bevel=0.006)
        y += 0.10
    return slats


def build(kind, out_dir):
    clear_scene()
    trim = Part("trim", material("trim", (0.85, 0.85, 0.83), 0.0, 0.62))
    metal = Part("metal", material("metal", (0.10, 0.11, 0.12), 0.6, 0.38))
    extra = None
    if kind == "shop":
        shop(trim, metal)
    elif kind == "shop_shutter":
        extra = shop_shutter(trim, metal)
    elif kind == "shop_classic":
        arcade(trim)
    elif kind == "window_3":
        classic_window(trim)
    elif kind == "window_3_balustrade":
        classic_window(trim)
        balustrade(trim)
    elif kind == "window_3_arch":
        classic_variant(kind, trim)
    elif kind.count("_") == 2:
        window_variant(kind, trim, metal)
    else:
        window(kind, trim, metal)
    for p in (trim, metal, extra):
        if p is not None:
            p.build()
    bpy.ops.export_scene.gltf(filepath=f"{out_dir}/{kind}.glb", export_format="GLB", export_yup=True,
                              export_apply=True, use_selection=False)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out_dir, kinds = argv[0], argv[1:] or list(KINDS)
    for kind in kinds:
        build(kind, out_dir)


if __name__ == "__main__":
    main()
