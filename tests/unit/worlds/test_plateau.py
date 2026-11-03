"""The PLATEAU world source on a hand-written archive (plateau_fixture.py)."""
import json

import numpy as np
import pytest

from doraware.worlds.check import check_spawn_points
from doraware.worlds.gltf import read_glb_json
from doraware.worlds.manifest import load_manifest
from doraware.worlds.plugins.plateau.citygml import read_citygml
from doraware.worlds.plugins.plateau.source import PlateauSource, road_surface
import plateau_fixture as fx  # noqa: E402 (tests/unit/worlds is on sys.path)


@pytest.fixture()
def prepared(tmp_path, monkeypatch):
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    archive = fx.make_archive(tmp_path)
    d = fx.definition(archive)
    out = tmp_path / "world"
    m = PlateauSource(d["plateau"], d).prepare(out, log=lambda s: None)
    m.save(out)
    return d, out, m


def test_reader_gets_lods_textures_and_functions(tmp_path):
    import zipfile
    archive = fx.make_archive(tmp_path)
    zipfile.ZipFile(archive).extractall(tmp_path / "x")
    objs, tex = read_citygml(tmp_path / "x" / f"udx/bldg/{fx.MESH}_bldg_6697_op.gml")
    b, parts, canopy = objs
    assert len(parts.lods[1]) == 12                                          # both parts' solids
    assert b.type == "building" and b.name == "test building" and b.usage == "411" and b.cls == "3001"
    assert canopy.cls == "3003" and canopy.best_lod(2) == 1
    assert b.best_lod(2) == 2 and len(b.lods[1]) == 6 and len(b.lods[2]) == 6
    assert {p.kind for p in b.lods[2]} == {"wall", "roof", "ground"}
    assert set(tex) == {"w0_r"} and tex["w0_r"].uv.shape == (4, 2)
    objs, _ = read_citygml(tmp_path / "x" / f"udx/tran/{fx.MESH}_tran_6697_op.gml")
    (r,) = objs
    assert [p.function for p in r.lods[2]] == ["1000", "2000"]
    assert [road_surface(p.kind, p.function) for p in r.lods[2]] == ["carriageway", "sidewalk"]


def test_reader_rejects_other_crs(tmp_path):
    p = tmp_path / "bad.gml"
    p.write_text(fx.building_gml().replace("EPSG/0/6697", "EPSG/0/4326"))
    with pytest.raises(ValueError, match="EPSG:6697"):
        read_citygml(p)


def test_prepare_flattens_and_places_everything_in_the_map_frame(prepared):
    d, out, m = prepared
    assert load_manifest(out).name == "testworld" and m.flattened and m.attribution
    assert {layer.kind for layer in m.layers} == {"buildings", "roads"}
    xmin, xmax, ymin, ymax = m.bounds
    assert xmin <= -20 and xmax >= 40 and ymin <= -4 and ymax >= 13
    # building mesh: Godot frame, base on the ground (flattened), height kept
    doc = read_glb_json(out / m.layers[0].file)
    acc = [a for a in doc["accessors"] if "min" in a]
    lo = np.min([a["min"] for a in acc], axis=0)
    hi = np.max([a["max"] for a in acc], axis=0)
    assert abs(lo[1]) < 1e-3 and abs(hi[1] - fx.HEIGHT) < 1e-3               # Y up: 0 .. height
    assert abs(lo[0] - 5) < 0.05 and abs(hi[0] - 30) < 0.05                  # X = map x (building .. canopy)
    assert abs(lo[2] + 13) < 0.05 and abs(hi[2] - 3) < 0.05                  # Z = -map y
    pos = _positions(out / m.layers[0].file)
    under = pos[(pos[:, 0] > 24.9) & (pos[:, 0] < 30.1) & (pos[:, 2] > -3.1) & (pos[:, 2] < 3.1)]
    assert len(under) and np.allclose(under[:, 1], 4.0, atol=1e-3)           # canopy: only its roof, at 4 m
    assert any(mat["pbrMetallicRoughness"].get("baseColorTexture") for mat in doc["materials"])
    # footprints (collision) and road surfaces in the map frame
    fp = {p["id"]: p for p in json.loads((out / m.collision).read_text())["polygons"]}
    assert set(fp) == {"bldg_test", "bldg_parts"}                            # the canopy is not a wall
    whole = np.array(fp["bldg_parts"]["points"])                             # both parts, one outline
    assert np.allclose(whole.min(axis=0), [20, 8], atol=0.05) and np.allclose(whole.max(axis=0), [28, 12], atol=0.05)
    pts = np.array(fp["bldg_test"]["points"])
    assert any("without walls" in n for n in m.notes)
    assert np.allclose(pts.min(axis=0), [5, 5], atol=0.05) and np.allclose(pts.max(axis=0), [15, 13],
                                                                                             atol=0.05)
    surf = json.loads((out / m.surfaces).read_text())["polygons"]
    assert sorted(s["class"] for s in surf) == ["carriageway", "sidewalk"]


def _positions(glb):
    """All POSITION vertices of a GLB (Godot frame)."""
    import struct
    data = glb.read_bytes()
    doc = read_glb_json(glb)
    jlen = struct.unpack_from("<I", data, 12)[0]
    binary = data[20 + jlen + 8:]
    out = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            acc = doc["accessors"][prim["attributes"]["POSITION"]]
            view = doc["bufferViews"][acc["bufferView"]]
            out.append(np.frombuffer(binary, np.float32, acc["count"] * 3, view["byteOffset"]).reshape(-1, 3))
    return np.concatenate(out)


def test_spawn_points_are_checked(prepared):
    d, out, m = prepared
    assert check_spawn_points(d, out, m) == []
    bad = dict(d, spawn_points=[{"name": "sidewalk", "x": 0.0, "y": 5.0, "yaw": 0.0},
                                {"name": "wall", "x": 6.0, "y": 1.5, "yaw": 1.5708}])
    problems = check_spawn_points(bad, out, m)
    assert any("sidewalk" in p and "drivable" in p for p in problems)
    assert any("wall" in p and "building wall" in p for p in problems)


def test_parameters_are_validated(tmp_path):
    d = fx.definition(tmp_path / "x.zip")
    with pytest.raises(ValueError, match="unknown parameters"):
        PlateauSource(dict(d["plateau"], lod=2), d)
    with pytest.raises(ValueError, match="8-digit"):
        PlateauSource(dict(d["plateau"], mesh_codes=[5339]), d)
    with pytest.raises(ValueError, match="attribution"):
        PlateauSource(dict(d["plateau"], attribution=[]), d)
