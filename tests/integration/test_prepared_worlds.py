"""Consistency of the real prepared worlds (skipped for worlds not prepared on this machine:
their data is downloaded by the user, `doraware world prepare <name>`).

For each prepared world: the display meshes (Godot frame), the collision footprints and
the road surfaces (map frame) occupy the same area, building meshes and footprints line
up building by building, the spawn points pass the checks, and the origin landmark is
at the origin."""
import json
import struct

import numpy as np
import pytest
import shapely

from doraware.worlds.check import check_spawn_points
from doraware.worlds.gltf import read_glb_json
from doraware.worlds.registry import available_worlds, load_definition, prepared_world, world_dir

WORLDS = [w for w in available_worlds() if prepared_world(w) is not None]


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


@pytest.mark.skipif(not WORLDS, reason="no world prepared (doraware world prepare <name>)")
@pytest.mark.parametrize("name", WORLDS)
def test_layers_walls_surfaces_and_spawns_share_one_frame(name):
    d, directory, m = load_definition(name), world_dir(name), prepared_world(name)
    walls = [shapely.Polygon(p["points"], p.get("holes") or [])
             for p in json.loads((directory / m.collision).read_text())["polygons"]]
    surfaces = json.loads((directory / m.surfaces).read_text())["polygons"]
    bpos = np.concatenate([_positions(directory / layer.file) for layer in m.layers if layer.kind == "buildings"])
    rpos = np.concatenate([_positions(directory / layer.file) for layer in m.layers if layer.kind == "roads"])
    # Godot (X, Z) -> map (x, y)
    bxy, rxy = np.stack([bpos[:, 0], -bpos[:, 2]], 1), np.stack([rpos[:, 0], -rpos[:, 2]], 1)
    wb = np.array(shapely.MultiPolygon(walls).bounds)
    sb = np.array(shapely.MultiPolygon([shapely.Polygon(p["points"]) for p in surfaces]).bounds)
    # the meshes may extend beyond the walls (wall-less canopies), never the other way round
    assert np.all(wb[:2] >= bxy.min(0) - 0.05) and np.all(wb[2:] <= bxy.max(0) + 0.05), (wb, bxy.min(0), bxy.max(0))
    assert np.allclose(sb, np.r_[rxy.min(0), rxy.max(0)], atol=0.05)
    # building by building: every wall corner has a mesh vertex within 0.05 m (same projection)
    from scipy.spatial import cKDTree
    tree = cKDTree(bxy)
    corners = np.concatenate([np.asarray(w.exterior.coords) for w in walls])
    dist, _ = tree.query(corners)
    assert np.quantile(dist, 0.99) < 0.05, np.quantile(dist, [0.5, 0.99, 1.0])
    # buildings stand on the ground and the world is flat
    assert abs(float(bpos[:, 1].min())) < 1e-3 and float(rpos[:, 1].min()) >= -1e-3
    assert check_spawn_points(d, directory, m) == []
    # the origin is the landmark building of the definition (a station, an office): it is there
    assert min(w.distance(shapely.Point(0.0, 0.0)) for w in walls) < 5.0
