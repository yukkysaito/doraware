"""World building blocks: projection, triangulation, GLB writer, texture atlas."""
import io
import math

import numpy as np
import pytest
from PIL import Image
from scipy.integrate import quad

from doraware.worlds.atlas import Atlas
from doraware.worlds.geo import GRS80_A, GRS80_F, LocalProjection
from doraware.worlds.gltf import GlbWriter, Material, Mesh, Primitive, flat_normals, read_glb_json
from doraware.worlds.mesh import map_to_godot, triangulate

E2 = GRS80_F * (2 - GRS80_F)


def test_projection_is_true_to_scale_near_the_origin():
    p = LocalProjection(35.5626, 139.7161)
    assert np.allclose(p.to_map(35.5626, 139.7161), (0.0, 0.0), atol=1e-9)
    # north: the meridian arc length (numerical integral of the meridian radius of curvature)
    meridian = quad(lambda f: GRS80_A * (1 - E2) / (1 - E2 * math.sin(f) ** 2) ** 1.5,
                    math.radians(35.5626), math.radians(35.5726))[0]
    x, y = p.to_map(35.5726, 139.7161)
    assert abs(float(x)) < 1e-9 and abs(float(y) - meridian) < 1e-4
    # east: the parallel's radius times the longitude difference (to second order)
    n = GRS80_A / math.sqrt(1 - E2 * math.sin(math.radians(35.5626)) ** 2)
    x, y = p.to_map(35.5626, 139.7261)
    assert abs(float(x) - n * math.cos(math.radians(35.5626)) * math.radians(0.01)) < 1e-3
    with pytest.raises(ValueError):
        LocalProjection(95.0, 0.0)


# Reference values from PROJ 9.8.1 (pyproj 3.8.0), computed independently of this code:
#   +proj=tmerc +lat_0=<origin lat> +lon_0=<origin lon> +k=1 +x_0=0 +y_0=0 +ellps=GRS80
# from EPSG:6668 (JGD2011 geographic) at the origins of the kamata and heiwajima worlds.
PROJ_REFERENCE = [
    ((35.562623, 139.716097), (35.5726, 139.7261), (906.7487, 1107.0042)),
    ((35.562623, 139.716097), (35.5526, 139.7061), (-906.4300, -1112.0141)),
    ((35.562623, 139.716097), (35.5650, 139.7100), (-552.7311, 263.7475)),
    ((35.581060, 139.748051), (35.5900, 139.7550), (629.7745, 991.9272)),
    ((35.581060, 139.748051), (35.5750, 139.7400), (-729.7827, -672.3344)),
]


@pytest.mark.parametrize("origin, point, expected", PROJ_REFERENCE)
def test_projection_matches_proj(origin, point, expected):
    x, y = LocalProjection(*origin).to_map(*point)
    assert abs(float(x) - expected[0]) < 1e-3 and abs(float(y) - expected[1]) < 1e-3   # 1 mm


def test_triangulation_keeps_vertices_and_faces_the_polygon_normal():
    square = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], float)      # CCW from above
    v, t = triangulate([square])
    assert len(t) == 2 and np.array_equal(v, square)
    hole = np.array([[0.5, 0.5, 0], [0.5, 1.5, 0], [1.5, 1.5, 0], [1.5, 0.5, 0]], float)
    lshape = np.array([[0, 0, 0], [4, 0, 0], [4, 1, 0], [1, 1, 0], [1, 4, 0], [0, 4, 0]], float)
    for rings, area in (([square * 2, hole * 2], 16 - 4), ([lshape], 7.0)):
        v, t = triangulate(rings)
        tri = v[t]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        assert np.all(cross[:, 2] > 0)                         # all face +z like the exterior ring
        assert abs(cross[:, 2].sum() / 2 - area) < 1e-9        # holes are left open
    wall = np.array([[0, 0, 0], [3, 0, 0], [3, 0, 2], [0, 0, 2]], float)        # vertical, faces -y
    v, t = triangulate([wall])
    n = np.cross(v[t[0, 1]] - v[t[0, 0]], v[t[0, 2]] - v[t[0, 0]])
    assert n[1] < 0
    assert triangulate([np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float)]) is None   # degenerate


def test_map_to_godot_is_a_rotation():
    v = np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(map_to_godot(v), [[1.0, 3.0, -2.0]])
    basis = map_to_godot(np.eye(3))
    assert abs(np.linalg.det(basis) - 1.0) < 1e-12


def test_glb_round_trip(tmp_path):
    w = GlbWriter()
    m0 = w.add_material(Material("plain", (0.5, 0.5, 0.5, 1.0)))
    img = Image.new("RGB", (4, 4), (1, 2, 3))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    m1 = w.add_material(Material("tex", image=buf.getvalue(), image_mime="image/png"))
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 0, -1]], float)
    p, n = flat_normals(pos, np.array([0, 1, 2]))
    assert np.allclose(n, [0, 1, 0])                           # CCW seen from +Y faces up
    w.add_mesh(Mesh("a", [Primitive(p, np.arange(3), m0, n), Primitive(p, np.arange(3), m1, n,
                                                                       np.zeros((3, 2)))]))
    size = w.write(tmp_path / "x.glb")
    assert size == (tmp_path / "x.glb").stat().st_size and size % 4 == 0
    doc = read_glb_json(tmp_path / "x.glb")
    assert doc["asset"]["version"] == "2.0" and len(doc["meshes"][0]["primitives"]) == 2
    assert doc["accessors"][0]["count"] == 3 and doc["accessors"][0]["max"] == [1.0, 0.0, 0.0]
    assert doc["images"][0]["mimeType"] == "image/png"
    bad = GlbWriter()
    bad.add_material(Material("m"))
    bad.add_mesh(Mesh("bad", [Primitive(p, np.array([0, 1, 5]), 0, n)]))
    with pytest.raises(ValueError, match="invalid triangle indices"):
        bad.write(tmp_path / "bad.glb")


def test_atlas_packs_and_remaps_into_each_slot(tmp_path):
    paths = {}
    for k, (w, h) in enumerate([(64, 32), (16, 16), (40, 70)]):
        paths[f"i{k}"] = tmp_path / f"i{k}.png"
        Image.new("RGB", (w, h), (k * 80, 10, 10)).save(paths[f"i{k}"])
    a = Atlas(paths, size=256, padding=2)
    assert len(a.pages) == 1 and a.pages[0].height <= 256
    for key in paths:
        page, uv = a.remap(key, np.array([[0.0, 0.0], [1.0, 1.0]]))
        s = a.slots[key]
        px = uv * [a.pages[0].width, a.pages[0].height]
        assert np.allclose(px[0], [s.x, s.y + s.h]) and np.allclose(px[1], [s.x + s.w, s.y])   # v flipped
        colour = a.pages[0].getpixel((s.x + s.w // 2, s.y + s.h // 2))
        assert colour[0] == int(key[1]) * 80
    a.remap("i0", np.array([[1.5, 0.0]]))
    assert a.clamped == 1
    assert a.encode(0)[:2] == b"\xff\xd8"                     # JPEG


def test_side_faces_face_away_from_the_polygon():
    import shapely
    from doraware.worlds.plugins.plateau.ground import rings_out, side_faces
    outer = [[0, 0], [8, 0], [8, 8], [0, 8]]
    hole = [[3, 3], [5, 3], [5, 5], [3, 5]]
    for ext, h in ((outer, hole), (outer[::-1], hole[::-1])):              # either input orientation
        for k, ring in enumerate(rings_out(shapely.Polygon(ext, [h]))):
            v, q = side_faces(ring, np.zeros(len(ring)), np.full(len(ring), 0.15), closed=True, facing_right=True)
            tri = v[q]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            centre = tri.mean(axis=1)[:, :2] - [4.0, 4.0]
            outward = np.sum(n[:, :2] * centre, axis=1) > 0                  # away from the square's centre
            assert np.all(outward == (k == 0)) and np.allclose(n[:, 2], 0.0)   # the hole's faces point into it
            assert np.isclose(v[:, 2].max(), 0.15) and len(q) == 2 * len(ring)
