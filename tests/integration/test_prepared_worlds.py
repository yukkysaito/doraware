"""Consistency of the real prepared worlds (skipped for worlds not prepared on this machine:
their data is downloaded by the user, `doraware world prepare <name>`).

For each prepared world: the display meshes (Godot frame), the collision footprints and
the road surfaces (map frame) occupy the same area, building meshes and footprints line
up building by building, buildings stand on the ground, no deck barrier blocks a road at
grade, the spawn points pass the checks, the origin landmark is at the origin, and the
terrain never lies on a deck (it is cut away under decks resting on it: no z-fighting)."""
import json
import struct
import sys

import numpy as np
import pytest
import shapely

from doraware.worlds.check import check_spawn_points
from doraware.worlds.gltf import read_glb_json
from doraware.worlds.registry import available_worlds, load_definition, prepared_world, world_dir
from doraware.core.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "tests" / "unit" / "worlds"))
from mesh_checks import glb_triangles, lying_on  # noqa: E402

WORLDS = [w for w in available_worlds() if prepared_world(w) is not None]
from doraware.worlds.plugins.plateau.elevation import ROOM  # noqa: E402  (vehicle box 1.55 m + 0.15 m)


def _positions(path):
    data = path.read_bytes()
    doc = read_glb_json(path)
    binary = data[20 + struct.unpack_from("<I", data, 12)[0] + 8:]
    out = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            acc = doc["accessors"][prim["attributes"]["POSITION"]]
            off = doc["bufferViews"][acc["bufferView"]]["byteOffset"]
            out.append(np.frombuffer(binary, np.float32, acc["count"] * 3, off).reshape(-1, 3))
    return np.concatenate(out)


def _ground_heights(tri_map, x, y):
    """Heights of all ground triangles (map frame, (n, 3, 3)) above map (x, y)."""
    a, v0, v1 = tri_map[:, 0], tri_map[:, 1] - tri_map[:, 0], tri_map[:, 2] - tri_map[:, 0]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    u = ((x - a[:, 0]) * v1[:, 1] - v1[:, 0] * (y - a[:, 1])) / np.where(ok, den, 1)
    v = (v0[:, 0] * (y - a[:, 1]) - (x - a[:, 0]) * v0[:, 1]) / np.where(ok, den, 1)
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return a[hit, 2] + u[hit] * v0[hit, 2] + v[hit] * v1[hit, 2]


@pytest.mark.skipif(not WORLDS, reason="no world prepared (doraware world prepare <name>)")
@pytest.mark.parametrize("name", WORLDS)
def test_layers_walls_surfaces_and_spawns_share_one_frame(name):
    d, directory, m = load_definition(name), world_dir(name), prepared_world(name)
    col = json.loads((directory / m.collision).read_text())
    walls = [shapely.Polygon(p["points"], p.get("holes") or []) for p in col["polygons"]]
    surfaces = json.loads((directory / m.surfaces).read_text())["polygons"]
    bpos = np.concatenate([_positions(directory / layer.file) for layer in m.layers if layer.kind == "buildings"])
    bxy = np.stack([bpos[:, 0], -bpos[:, 2]], 1)                             # Godot (X, Z) -> map (x, y)
    if not m.ground:            # a level world (generated): walls of buildings and street furniture
        walls = [w for w, p in zip(walls, col["polygons"]) if p.get("kind") == "building"]
    wb = np.array(shapely.MultiPolygon(walls).bounds)
    sb = np.array(shapely.MultiPolygon([shapely.Polygon(p["points"]) for p in surfaces]).bounds)
    # the meshes may extend beyond the walls (wall-less canopies), never the other way round
    assert np.all(wb[:2] >= bxy.min(0) - 0.05) and np.all(wb[2:] <= bxy.max(0) + 0.05), (wb, bxy.min(0), bxy.max(0))
    if not m.ground:
        assert check_spawn_points(d, directory, m) == []
        return
    tpos = np.concatenate([_positions(directory / layer.file) for layer in m.layers if layer.kind == "terrain"])
    txy = np.stack([tpos[:, 0], -tpos[:, 2]], 1)
    assert np.all(sb[:2] >= txy.min(0)) and np.all(sb[2:] <= txy.max(0))     # the terrain under every road
    # building by building: every wall corner has a mesh vertex within 0.05 m (same projection)
    from scipy.spatial import cKDTree
    tree = cKDTree(bxy)
    corners = np.concatenate([np.asarray(w.exterior.coords) for w in walls])
    dist, _ = tree.query(corners)
    assert np.quantile(dist, 0.99) < 0.05, np.quantile(dist, [0.5, 0.99, 1.0])
    # buildings stand on the ground (the terrain and the buildings come from different surveys)
    g = np.fromfile(directory / m.ground, "<f4").reshape(-1, 3, 3).astype(float)
    g = np.stack([g[..., 0], -g[..., 2], g[..., 1]], -1)                     # Godot -> map
    rng = np.random.default_rng(0)
    off = []
    for k in rng.choice(len(walls), min(150, len(walls)), replace=False):
        c = walls[k].representative_point()
        off.append(col["polygons"][k]["base"] - _ground_heights(g, c.x, c.y).min())
    assert np.quantile(np.abs(off), 0.9) < 1.0, np.quantile(np.abs(off), [0.5, 0.9, 1.0])
    # no low barrier stands inside a road at grade (where it reaches below ROOM above the ground there):
    # measured as barrier length inside the roads' interiors (0.3 m in from their edges, so barriers
    # along a road's edge are not counted; joints on a road's edge are the converter's CHECK below)
    road = shapely.union_all([shapely.Polygon(p["points"], p.get("holes") or []).buffer(0) for p in surfaces
                              if p["level"] == "ground" and p["class"] in ("carriageway", "parking")]).buffer(-0.3)
    blocked = 0.0
    for b in col.get("barriers", []):
        p, bottom, top = np.asarray(b["points"]), np.asarray(b["bottom"]), np.asarray(b["top"])
        for k in range(len(p) - 1):
            seg = shapely.LineString(p[k:k + 2]).intersection(road)
            if seg.is_empty:
                continue
            mid = np.asarray(seg.interpolate(0.5, normalized=True).coords[0])
            ground = _ground_heights(g, *mid).min()
            if min(bottom[k], bottom[k + 1]) < ground + ROOM and max(top[k], top[k + 1]) > ground:
                blocked += seg.length
    assert blocked == 0.0, blocked
    # any estimate is shown with the credits (the GUI reads estimated_heights)
    assert m.estimated_heights == any("ESTIMATED" in n for n in m.notes), m.notes
    # the converter's own check: no barrier closes a joint between a deck and a road at grade
    assert not [n for n in m.notes if n.startswith("CHECK:")]
    assert check_spawn_points(d, directory, m) == []
    # the origin is the landmark building of the definition (a station, an office): it is there
    assert min(w.distance(shapely.Point(0.0, 0.0)) for w in walls) < 5.0


@pytest.mark.skipif(not WORLDS, reason="no world prepared (doraware world prepare <name>)")
@pytest.mark.parametrize("name", WORLDS)
def test_the_terrain_never_lies_on_a_deck(name):
    from doraware.worlds.plugins.plateau.decks import REST
    directory, m = world_dir(name), prepared_world(name)
    terrain = [layer for layer in m.layers if layer.kind == "terrain"]
    decks = [layer for layer in m.layers if layer.kind == "bridges"]
    if not terrain or not decks:
        pytest.skip(f"{name}: no terrain or no decks")
    t = glb_triangles(directory / terrain[0].file, lambda mesh, mat: mesh != "skirts")
    tops = glb_triangles(directory / decks[0].file, lambda mesh, mat: mat not in ("deck_concrete", "deck_parapet"))
    assert lying_on(t, tops, REST - 0.01) < 1.0, f"{name}: terrain lying on decks (prepare it again after converter changes)"
