"""Facade trims for the generated town's urban walls, generated in Blender (no external assets).

    blender --background --python tools/blender/make_facades.py -- OUT_DIR [KIND ...]

writes OUT_DIR/<kind>.glb for window_0, window_1, window_2 (the facade shader's narrow, wide
and ribbon windows) and shop (a ground floor shop front); `doraware world assets` runs it when
Blender is installed. Each is one bay of a storey (BAY wide, STOREY high) of what stands out of
the wall round the opening that facade.gdshader draws there (its glass and reveals stay the
shader's): surrounds, sills, hoods, bands, fins, pilasters and the fascia's ledges, with
bevelled edges that catch the light. Axes (glTF): +X along the wall, +Y up, +Z out of the wall;
the origin on the wall at the bottom of the bay's middle. Nodes: trim (tinted by the GUI to the
building) and metal (dark anodised).
"""
import sys

import bmesh
import bpy

BAY, STOREY = 3.0, 3.2               # [m] facade.gdshader: bay, storey (meshkit / buildings.py BAY, STOREY)
# the openings as facade.gdshader cuts them (fractions of the bay and the storey)
SIDE = {"window_0": 0.22, "window_1": 0.12, "window_2": 0.03}
BOTTOM, TOP = 0.30, 0.80             # upper floors
SHOP = dict(side=0.04, bottom=0.04, top=0.78, fascia=(0.82, 0.97))
KINDS = ("window_0", "window_1", "window_2", "shop")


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

    def box(self, x0, x1, y0, y1, out, bevel=0.012):
        """x along the wall, y up, ``out`` [m] out of the wall (Blender: -Y)."""
        if x1 - x0 > 1e-3 and y1 - y0 > 1e-3 and out > 1e-3:
            self.boxes.append((x0, x1, y0, y1, out, bevel))

    def build(self):
        if not self.boxes:
            return None
        objs = []
        for x0, x1, y0, y1, out, bevel in self.boxes:
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:                       # Blender: X along, -Y out of the wall, Z up
                v.co.x = x0 + (v.co.x + 0.5) * (x1 - x0)
                v.co.y = -(v.co.y + 0.5) * out
                v.co.z = y0 + (v.co.z + 0.5) * (y1 - y0)
            me = bpy.data.meshes.new("box")
            bm.to_mesh(me)
            bm.free()
            ob = bpy.data.objects.new("box", me)
            bpy.context.scene.collection.objects.link(ob)
            mod = ob.modifiers.new("bevel", "BEVEL")
            mod.width = min(bevel, out / 3.0, (x1 - x0) / 3.0, (y1 - y0) / 3.0)
            mod.segments = 1
            mod.limit_method = "NONE"
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier="bevel")
            objs.append(ob)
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


def build(kind, out_dir):
    clear_scene()
    trim = Part("trim", material("trim", (0.85, 0.85, 0.83), 0.0, 0.62))
    metal = Part("metal", material("metal", (0.10, 0.11, 0.12), 0.6, 0.38))
    if kind == "shop":
        shop(trim, metal)
    else:
        window(kind, trim, metal)
    for p in (trim, metal):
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
