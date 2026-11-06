"""The PLATEAU world source on a hand-written archive (plateau_fixture.py)."""
import json

import numpy as np
import pytest
import shapely

from doraware.worlds.check import check_spawn_points
from doraware.worlds.gltf import read_glb_json
from doraware.worlds.manifest import load_manifest
from doraware.worlds.plugins.plateau.citygml import read_citygml
from doraware.worlds.plugins.plateau.source import PlateauSource, road_surface
import plateau_fixture as fx  # noqa: E402 (tests/unit/worlds is on sys.path)


def _prepare(tmp_path, monkeypatch, terrain=None):
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    archive = fx.make_archive(tmp_path)
    d = fx.definition(archive)
    if terrain is not None:
        d["plateau"]["terrain"] = terrain
    out = tmp_path / "world"
    m = PlateauSource(d["plateau"], d).prepare(out, log=lambda s: None)
    m.save(out)
    return d, out, m


@pytest.fixture()
def prepared(tmp_path, monkeypatch):
    return _prepare(tmp_path, monkeypatch)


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
    r, bridge, _, expressway, _ = objs
    assert (r.function, r.usage, r.section) == ("1", "9", "1")                # Road_function, Road_usage
    assert (bridge.section, expressway.function) == ("3", "5")              # 橋梁; 都市高速道路
    assert [p.function for p in r.lods[2]] == ["1000", "2000"]
    assert [road_surface(p.kind, p.function) for p in r.lods[2]] == ["carriageway", "sidewalk"]


def test_reader_rejects_other_crs(tmp_path):
    p = tmp_path / "bad.gml"
    p.write_text(fx.building_gml().replace("EPSG/0/6697", "EPSG/0/4326"))
    with pytest.raises(ValueError, match="EPSG:6697"):
        read_citygml(p)


def test_prepare_places_everything_in_the_map_frame_at_real_heights(prepared):
    d, out, m = prepared
    assert load_manifest(out).name == "testworld" and not m.flattened and m.attribution and m.ground
    assert {layer.kind for layer in m.layers} == {"buildings", "terrain", "roads", "bridges"}
    assert abs(m.origin_height - fx.terrain(0.0, 0.0)) < 1e-3                 # datum: the terrain at the origin
    xmin, xmax, ymin, ymax = m.bounds
    assert xmin <= -40 and xmax >= 80 and ymin <= -4 and ymax >= 60
    # building mesh: Godot frame, at its surveyed height above the datum
    blayer = next(layer for layer in m.layers if layer.kind == "buildings")
    pos = _positions(out / blayer.file)
    dz = fx.BASE - m.origin_height
    house = pos[(pos[:, 0] < 15.05) & (pos[:, 2] < -4.95)]                   # x 5..15, y 5..13
    assert abs(house[:, 1].min() - dz) < 1e-3 and abs(house[:, 1].max() - (dz + fx.HEIGHT)) < 1e-3
    assert abs(pos[:, 0].min() - 5) < 0.05 and abs(pos[:, 0].max() - 30) < 0.05   # X = map x (building .. canopy)
    assert abs(pos[:, 2].min() + 13) < 0.05 and abs(pos[:, 2].max() - 3) < 0.05   # Z = -map y
    under = pos[(pos[:, 0] > 24.9) & (pos[:, 0] < 30.1) & (pos[:, 2] > -3.1) & (pos[:, 2] < 3.1)]
    roof = fx.CANOPY_Z[1] - m.origin_height
    assert len(under) and np.allclose(under[:, 1], roof, atol=1e-3)           # canopy: only its roof
    doc = read_glb_json(out / blayer.file)
    assert any(mat["pbrMetallicRoughness"].get("baseColorTexture") for mat in doc["materials"])
    # footprints (collision) with base and top heights, road surfaces with their level, in the map frame
    col = json.loads((out / m.collision).read_text())
    fp = {p["id"]: p for p in col["polygons"]}
    assert set(fp) == {"bldg_test", "bldg_parts"}                            # the canopy is not a wall
    assert abs(fp["bldg_test"]["base"] - dz) < 1e-3 and abs(fp["bldg_test"]["top"] - dz - fx.HEIGHT) < 1e-3
    whole = np.array(fp["bldg_parts"]["points"])                             # both parts, one outline
    assert np.allclose(whole.min(axis=0), [20, 8], atol=0.05) and np.allclose(whole.max(axis=0), [28, 12], atol=0.05)
    pts = np.array(fp["bldg_test"]["points"])
    assert any("without walls" in n for n in m.notes)
    assert np.allclose(pts.min(axis=0), [5, 5], atol=0.05) and np.allclose(pts.max(axis=0), [15, 13],
                                                                                             atol=0.05)
    surf = json.loads((out / m.surfaces).read_text())["polygons"]
    assert sorted((s["id"], s["class"], s["level"]) for s in surf) == [
        ("tran_beyond", "carriageway", "ground"), ("tran_bridge", "carriageway", "bridge"),
        ("tran_expressway", "carriageway", "expressway"), ("tran_side", "carriageway", "ground"),
        ("tran_test", "carriageway", "ground"), ("tran_test", "sidewalk", "ground")]
    assert any("ESTIMATED" in n and "expressway" in n for n in m.notes)


def _ground(out, m, x, y):
    """Heights (map z, sorted) of the ground surfaces (ground.bin) at map (x, y)."""
    t = np.fromfile(out / m.ground, "<f4").reshape(-1, 3, 3).astype(float)
    t = np.stack([t[..., 0], -t[..., 2], t[..., 1]], -1)                     # Godot -> map
    a, v0, v1 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    u = ((x - a[:, 0]) * v1[:, 1] - v1[:, 0] * (y - a[:, 1])) / np.where(ok, den, 1)
    v = (v0[:, 0] * (y - a[:, 1]) - (x - a[:, 0]) * v0[:, 1]) / np.where(ok, den, 1)
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return np.unique(np.round(a[hit, 2] + u[hit] * v0[hit, 2] + v[hit] * v1[hit, 2], 2))


def test_ground_terrain_bridge_and_estimated_expressway(prepared):
    d, out, m = prepared
    h0 = m.origin_height
    # terrain off the roads: the DEM (linear between the TIN vertices, 10 m apart here: exact on the plane);
    # under the roads it is smoothed, an estimate (noted; the DEM there: test_road_terrain_is_the_dem_...)
    assert np.allclose(_ground(out, m, 22.0, -20.0), fx.terrain(22.0, -20.0) - h0, atol=0.02)
    assert any("smoothed" in n and n.startswith("ESTIMATED") for n in m.notes)
    # the bridge spans the canal at the height of the roads at its ends, the canal bed is below it
    canal, deck = _ground(out, m, 50.0, 0.0)
    assert deck - canal > 3.0
    ends = (fx.terrain(40.0, 0.0) + fx.terrain(60.0, 0.0)) / 2.0 - h0
    assert abs(deck - ends) < 0.3
    # the expressway (no heights in the data): 12 m above the terrain's lie (smoothed over 40 m, not
    # following the canal's dip below it), an estimate; checked exactly in test_expressway_is_12_m_...
    ground, exp = _ground(out, m, 4.0, 35.0)
    assert abs(ground - (fx.terrain(4.0, 35.0) - h0)) < 0.05 and exp > ground
    # barriers: along the bridge's sides, not across its ends (it joins the roads at grade there),
    # all around the expressway (its ramps are not in the data); none blocks the side road below
    col = json.loads((out / m.collision).read_text())
    bars = [shapely.LineString(b["points"]) for b in col["barriers"]]
    assert not any(b.intersects(shapely.LineString([(40.0, -3.0), (40.0, 3.0)])) for b in bars)
    assert not any(b.intersects(shapely.LineString([(60.0, -3.0), (60.0, 3.0)])) for b in bars)
    assert any(b.distance(shapely.Point(50.0, 4.0)) < 0.1 for b in bars)
    assert any(b.distance(shapely.Point(50.0, -4.0)) < 0.1 for b in bars)
    side = shapely.Polygon(fx.SIDE_ROAD).buffer(-0.3)
    for b in col["barriers"]:
        p, bottom = np.asarray(b["points"]), np.asarray(b["bottom"])
        for k in range(len(p) - 1):
            if shapely.LineString(p[k:k + 2]).intersects(side):
                assert min(bottom[k], bottom[k + 1]) - (fx.terrain(*p[k]) - h0) > 5.0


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


def test_road_terrain_is_the_dem_without_road_smoothing(tmp_path, monkeypatch):
    _, out, m = _prepare(tmp_path, monkeypatch, terrain={"road_smoothing": 0.0})
    for x, y in ((22.0, -1.0), (0.0, -1.0)):                       # on the road at grade: the DEM, exact
        assert np.allclose(_ground(out, m, x, y), fx.terrain(x, y) - m.origin_height, atol=0.02)
    assert not any("under the other roads at grade is smoothed" in n for n in m.notes)


def test_expressway_is_12_m_above_the_terrain_smoothed_over_40_m(tmp_path, monkeypatch):
    """Through the whole pipeline, against the definition computed here (scipy on the
    conditioned terrain the converter used)."""
    from scipy.ndimage import gaussian_filter
    from doraware.worlds.plugins.plateau import source as src_mod
    from doraware.worlds.plugins.plateau.terrain import HeightField
    seen = {}

    class Capture(src_mod.RoadHeights):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["t"] = self.t
    monkeypatch.setattr(src_mod, "RoadHeights", Capture)
    _, out, m = _prepare(tmp_path, monkeypatch)
    t = seen["t"]
    lie = HeightField(t.x0, t.y0, t.res, gaussian_filter(t.z, 40.0 / t.res, mode="nearest"))
    _, exp = _ground(out, m, 4.0, 35.0)
    assert exp == pytest.approx(float(lie.sample(4.0, 35.0)) + 12.0, abs=0.05)


def test_prepare_classifies_measured_decks_on_the_dem_for_the_road_heights(tmp_path, monkeypatch):
    """RoadHeights gets the deck classification made on the DEM before the terrain is
    conditioned (not its own, on the conditioned terrain)."""
    from doraware.worlds.plugins.plateau import conditioning
    from doraware.worlds.plugins.plateau import source as src_mod
    seen = {}
    real_decks = conditioning.measured_decks

    def decks(*a, **k):                                           # (the fixture has no measured road:
        seen["decks"] = real_decks(*a, **k) | {0}                 # mark one, so a hard-wired list fails)
        return seen["decks"]

    class Capture(src_mod.RoadHeights):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["passed"] = k.get("decks")
    monkeypatch.setattr(conditioning, "measured_decks", decks)
    monkeypatch.setattr(src_mod, "RoadHeights", Capture)
    _prepare(tmp_path, monkeypatch)
    assert seen["passed"] is not None
    assert [i for i, d in enumerate(seen["passed"]) if d] == sorted(seen["decks"])


def test_a_vanished_deck_is_a_check_note(tmp_path, monkeypatch):
    from doraware.worlds.plugins.plateau import source as src_mod
    real = src_mod.build_decks

    def vanishing(*a, **k):
        d = real(*a, **k)
        d.vanished = 1
        return d
    monkeypatch.setattr(src_mod, "build_decks", vanishing)
    _, _, m = _prepare(tmp_path, monkeypatch)
    assert any(n.startswith("CHECK:") and "wholly below the terrain" in n for n in m.notes)


def test_steep_deck_notes_say_what_is_undrivable_and_what_is_in_the_data(tmp_path, monkeypatch):
    """A deck left steeper than drivable is a CHECK note; the steep deck area names the part
    that is as steep in the measured data."""
    from doraware.worlds.plugins.plateau import source as src_mod
    real_decks = src_mod.build_decks

    def steep_decks(*a, **k):
        d = real_decks(*a, **k)
        d.steep_area, d.steep_data = 10.0, 5.0
        return d

    class Steep(src_mod.RoadHeights):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.steep_bridge = 0.5
    monkeypatch.setattr(src_mod, "build_decks", steep_decks)
    monkeypatch.setattr(src_mod, "RoadHeights", Steep)
    _, _, m = _prepare(tmp_path, monkeypatch)
    assert any(n.startswith("CHECK:") and "keeps a grade of up to 50%" in n for n in m.notes)
    assert any("10 m2 of deck surface are steeper" in n and "5 m2 of them as steep in the measured data" in n
               for n in m.notes)


def test_parameters_are_validated(tmp_path):
    d = fx.definition(tmp_path / "x.zip")
    with pytest.raises(ValueError, match="unknown parameters"):
        PlateauSource(dict(d["plateau"], lod=2), d)
    with pytest.raises(ValueError, match="8-digit"):
        PlateauSource(dict(d["plateau"], mesh_codes=[5339]), d)
    with pytest.raises(ValueError, match="attribution"):
        PlateauSource(dict(d["plateau"], attribution=[]), d)
    with pytest.raises(ValueError, match="road_smoothing"):
        PlateauSource(dict(d["plateau"], terrain={"road_smoothing": 0.5}), d)
    PlateauSource(dict(d["plateau"], terrain={"road_smoothing": 0.0}), d)   # 0: off


def test_manifest_checks_the_ground_file_and_format(prepared):
    from doraware.worlds.manifest import FORMAT, OutdatedWorld
    d, out, m = prepared
    with open(out / m.ground, "ab") as f:
        f.write(b"\0" * 8)                                                   # not whole triangles
    with pytest.raises(ValueError, match="float32 triangles"):
        load_manifest(out)
    raw = json.loads((out / "manifest.json").read_text())
    raw["format"] = FORMAT - 1                                                # prepared by an older doraware
    (out / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(OutdatedWorld, match="--force"):
        load_manifest(out)


def test_a_vehicle_too_tall_for_the_decks_is_refused(prepared):
    from doraware.interfaces import VehicleParameters
    d, out, m = prepared
    assert m.deck_room == pytest.approx(1.7)                         # the fixture has a bridge and an expressway
    assert check_spawn_points(d, out, m, VehicleParameters(vehicle_height=1.5)) == []
    problems = check_spawn_points(d, out, m, VehicleParameters(vehicle_height=1.6))
    assert any("under its decks" in p for p in problems)



def test_the_terrain_is_cut_under_decks_resting_on_it(prepared):
    """Where a deck lies on the terrain (its abutments here) the terrain is cut away, in
    the display and in the ground, so the two surfaces never lie on each other (z-fighting)."""
    from doraware.worlds.plugins.plateau.decks import REST
    from mesh_checks import glb_triangles, lying_on
    _, out, m = prepared
    assert any("cut away under" in n for n in m.notes)
    terrain = glb_triangles(out / "terrain.glb", lambda mesh, mat: mesh != "skirts")
    tops = glb_triangles(out / "decks.glb", lambda mesh, mat: mat not in ("deck_concrete", "deck_parapet"))
    assert len(terrain) and len(tops)
    assert lying_on(terrain, tops, REST - 0.01) < 1e-3
    g = np.fromfile(out / m.ground, "<f4").reshape(-1, 3, 3).astype(float)
    g = g[:, :, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    g = g[np.abs(np.cross(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0])[:, 2]) > 1e-9]
    deck_keys = {tuple(c) for c in np.round(tops.mean(axis=1), 2)}           # the ground's deck tops
    ground_terrain = g[[tuple(c) not in deck_keys for c in np.round(g.mean(axis=1), 2)]]
    assert len(ground_terrain) < len(g)
    assert lying_on(ground_terrain, tops, REST - 0.01) < 1e-3
