"""``doraware dataset helios`` (recording/helios.py): the HELIOS++ inputs it writes and the
conversion of HELIOS++'s returns into scans, without HELIOS++; with it (DORAWARE_HELIOS_PYTHON set),
a short scan of a hand-made world."""
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from doraware.interfaces import Header, ObjectClass, PerceivedObjects, Pose, VehicleState, to_ns
from doraware.interfaces.sensing import PointLabel
from doraware.recording import helios as H
from doraware.worlds.gltf import GlbWriter, Material, Mesh, Primitive, read_glb_meshes


def _state(t, x, y, yaw):
    return VehicleState(header=Header(stamp=to_ns(t)), pose=Pose.from_xyyaw(x, y, yaw))


def _objects(t, rows):
    n = len(rows)
    a = lambda i: np.array([r[i] for r in rows], float)                      # noqa: E731
    return PerceivedObjects(header=Header(stamp=to_ns(t)), object_id=np.array([r[0] for r in rows], np.int64),
                            classification=np.array([r[1] for r in rows], np.int8), class_probability=np.ones(n),
                            existence_probability=np.ones(n), x=a(2), y=a(3), z=a(4), yaw=a(5), length=a(6),
                            width=a(7), height=a(8), velocity_x=np.zeros(n), velocity_y=np.zeros(n),
                            yaw_rate=np.zeros(n))


def _world(tmp_path):
    """A GLB layer in the Godot frame: one triangle at Godot (10, 2, -5) .. (map x 10, y 5, z 2)."""
    w = GlbWriter()
    m = w.add_material(Material("m"))
    p = np.array([[10.0, 2.0, -5.0], [11.0, 2.0, -5.0], [10.0, 3.0, -5.0]])
    w.add_mesh(Mesh("tri", [Primitive(p, np.array([0, 1, 2]), m, normals=np.tile([0.0, 0.0, 1.0], (3, 1)))]))
    w.write(tmp_path / "walls.glb")
    return SimpleNamespace(layers=[SimpleNamespace(name="walls", kind="buildings", file="walls.glb"),
                                   SimpleNamespace(name="road", kind="roads", file="walls.glb")])


def test_world_layers_become_obj_files_in_the_map_frame_with_their_labels(tmp_path):
    manifest = _world(tmp_path)
    (p, idx), = read_glb_meshes(tmp_path / "walls.glb")
    assert p[0] == pytest.approx([10.0, 2.0, -5.0]) and idx.tolist() == [[0, 1, 2]]
    objs = H.world_objs(tmp_path, manifest, tmp_path / "cache")
    assert [lab for _, lab in objs] == [int(PointLabel.STATIC), int(PointLabel.GROUND)]
    v = [list(map(float, ln.split()[1:])) for ln in objs[0][0].read_text().splitlines() if ln.startswith("v ")]
    assert v[0] == pytest.approx([10.0, 5.0, 2.0]) and v[2] == pytest.approx([10.0, 5.0, 3.0])   # y = -z, z = y
    stamp = objs[0][0].stat().st_mtime_ns
    H.world_objs(tmp_path, manifest, tmp_path / "cache")
    assert objs[0][0].stat().st_mtime_ns == stamp                              # converted once


def test_a_box_obj_is_the_object_box_with_outward_faces(tmp_path):
    H.box_obj(tmp_path / "b.obj", 5.0, -2.0, 0.75, math.pi / 2, 4.0, 2.0, 1.5)
    lines = (tmp_path / "b.obj").read_text().splitlines()
    v = np.array([list(map(float, ln.split()[1:])) for ln in lines if ln.startswith("v ")])
    f = np.array([list(map(int, ln.split()[1:])) for ln in lines if ln.startswith("f ")]) - 1
    assert v[:, 0].min() == pytest.approx(4.0) and v[:, 0].max() == pytest.approx(6.0)     # yawed 90 deg:
    assert v[:, 1].min() == pytest.approx(-4.0) and v[:, 1].max() == pytest.approx(0.0)    # length along y
    assert v[:, 2].min() == pytest.approx(0.0) and v[:, 2].max() == pytest.approx(1.5) and len(f) == 12
    c = v.mean(axis=0)
    for t in f:                                                                # normals point out
        n = np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]])
        assert float(np.dot(n, v[t].mean(axis=0) - c)) > 0.0


def test_the_inputs_put_each_revolution_s_objects_where_they_are_at_its_middle(tmp_path):
    states = [_state(t, 2.0 * t, 0.0, 0.0) for t in np.arange(0.0, 1.01, 0.02)]
    track = H.Track(states, [1.4, 0.0, 1.9])
    objs = [_objects(t, [(7, int(ObjectClass.CAR), 10.0 + 5.0 * t, 3.0, 0.75, 0.0, 4.5, 1.8, 1.5),
                         (8, int(ObjectClass.PEDESTRIAN), 500.0, 0.0, 0.85, 0.0, 0.5, 0.5, 1.7)])
            for t in np.arange(0.0, 1.01, 0.1)]
    statics = [(tmp_path / "w.obj", int(PointLabel.STATIC))]
    frames = H.write_inputs(tmp_path / "work", track, objs, statics, "vlp16", 0.2, 0.5, "/helios/data")
    assert [round(f["t"], 3) for f in frames] == [0.2, 0.3, 0.4]
    assert frames[1]["ids"] == {1: (int(PointLabel.STATIC), 0), 1000: (int(PointLabel.VEHICLE), 7)}   # (8: too far)
    scene = (tmp_path / "work" / "scene_00001.xml").read_text()
    assert scene.count("<part ") == 2 and "f00001_1000.obj" in scene
    v = [list(map(float, ln.split()[1:])) for ln in (tmp_path / "work" / "f00001_1000.obj").read_text().splitlines()
         if ln.startswith("v ")]
    assert np.mean(v, axis=0) == pytest.approx([10.0 + 5.0 * 0.4, 3.0, 0.75], abs=1e-6)      # at 0.35 s: the 0.4 s
    survey = (tmp_path / "work" / "survey_00001.xml").read_text()
    assert 'tStart="0.1000" tEnd="0.2000"' in survey and "/helios/data/scanners_tls.xml#vlp16" in survey
    assert 'headRotatePerSec_deg="3600.0"' in survey
    row = (tmp_path / "work" / "trajectory.csv").read_text().splitlines()[0].split(",")
    assert float(row[0]) == pytest.approx(-0.2) and float(row[4]) == pytest.approx(1.4)  # (from 0.2 s before), the sensor
    assert float(row[6]) == pytest.approx(1.9)


def test_returns_go_into_the_sensor_frame_of_their_firing_with_ring_and_label():
    states = [_state(t, 10.0 * t, 0.0, math.pi / 2 * t) for t in np.arange(0.0, 1.01, 0.01)]
    track = H.Track(states, [0.0, 0.0, 2.0])
    frame = {"t": 0.5, "ids": {1: (int(PointLabel.GROUND), 0), 1000: (int(PointLabel.VEHICLE), 7)}}
    gps0 = 1000.0
    meas = np.zeros((2, 17))
    for i, (t, ring_elev, pid) in enumerate(((0.0, -15.0, 1), (0.05, 1.0, 1000))):
        sx, sy, sz, syaw = track.at(0.5 + t)
        d = 10.0                                                              # 10 m ahead (horizontally)
        meas[i, :3] = (sx + d * math.cos(syaw), sy + d * math.sin(syaw), sz + d * math.tan(math.radians(ring_elev)))
        meas[i, 16], meas[i, 14], meas[i, 9], meas[i, 12], meas[i, 11] = gps0 + t, pid, 3.5, 1, 2
    traj = np.array([[0, 0, 0, gps0 * 1e9, 0, 0, 0]], float)
    elev = np.radians(np.arange(-15.0, 16.0, 2.0))
    s = H.to_scan(meas, traj, frame, track, elev)
    assert s["xyz"][:, 0] == pytest.approx([10.0, 10.0], abs=1e-4) and s["xyz"][:, 1] == pytest.approx([0, 0], abs=1e-4)
    assert s["ring"].tolist() == [0, 8] and s["label"].tolist() == [int(PointLabel.GROUND), int(PointLabel.VEHICLE)]
    assert s["object_id"].tolist() == [0, 7] and s["t"] == pytest.approx([0.0, 0.05], abs=1e-6)
    assert s["sensor_pose"] == pytest.approx(track.at(0.5))


def test_channel_elevations_are_read_from_the_scanner_definition():
    xml = ('<scanner id="other"><rot axis="x" angle_deg="9"/></scanner>'
           '<scanner  id = "vlp16" name="x"><channels><channel id="0"><beamOrigin><rot axis="x" angle_deg="-15" />'
           '</beamOrigin></channel><channel id="1"><beamOrigin><rot axis="x" angle_deg="1" /></beamOrigin></channel>'
           '</channels></scanner>')
    assert np.degrees(H.channel_elevations(xml.replace('id = "vlp16"', 'id="vlp16"'), "vlp16")) == \
        pytest.approx([-15.0, 1.0])
    with pytest.raises(ValueError):
        H.channel_elevations(xml, "hdl")


@pytest.mark.skipif(not os.environ.get("DORAWARE_HELIOS_PYTHON"), reason="HELIOS++ not installed "
                    "(set DORAWARE_HELIOS_PYTHON to its environment's Python)")
def test_helios_scans_a_wall_and_a_car_where_they_are(tmp_path):
    py = os.environ["DORAWARE_HELIOS_PYTHON"]
    runner = Path(H.__file__).with_name("helios_runner.py")
    data = subprocess.run([py, str(runner), "--data-dir"], check=True, capture_output=True, text=True).stdout.strip()
    wall = tmp_path / "wall.obj"                                              # a wall 15 m ahead, the ground
    wall.write_text("v 15 -20 0\nv 15 20 0\nv 15 20 10\nv 15 -20 10\nf 1 2 3\nf 1 3 4\n"
                    "v -50 -50 0\nv 50 -50 0\nv 50 50 0\nv -50 50 0\nf 5 6 7\nf 5 7 8\n")
    states = [_state(t, 0.0, 0.0, 0.0) for t in np.arange(0.0, 0.31, 0.01)]
    track = H.Track(states, [0.0, 0.0, 1.9])
    objs = [_objects(t, [(7, int(ObjectClass.CAR), 0.0, 8.0, 0.75, 0.0, 4.5, 1.8, 1.5)]) for t in (0.0, 0.1, 0.2, 0.3)]
    work = tmp_path / "work"
    frames = H.write_inputs(work, track, objs, [(wall, int(PointLabel.STATIC))], "vlp16", 0.0, 0.1, data)
    subprocess.run([py, str(runner), str(work), "1"], check=True, cwd=str(work))
    z = np.load(work / "frame_00000.npz")
    elev = H.channel_elevations(Path(data, "scanners_tls.xml").read_text(), "vlp16")
    s = H.to_scan(z["meas"], z["traj"], frames[0], track, elev)
    xyz, lab = s["xyz"], s["label"]
    wall_pts = xyz[(lab == PointLabel.STATIC) & (xyz[:, 2] > -1.0) & (np.abs(xyz[:, 1]) < 3.0)]
    assert len(wall_pts) > 50 and np.abs(wall_pts[:, 0] - 15.0).max() < 0.15           # the wall 15 m ahead
    car = xyz[lab == PointLabel.VEHICLE]
    assert len(car) > 20 and np.abs(car[:, 1] - (8.0 - 0.9)).min() < 0.1            # its near side
    assert set(s["object_id"][lab == PointLabel.VEHICLE].tolist()) == {7}


def test_furniture_footprints_become_closed_prisms_and_crowns_scattered_leaves():
    col = {"polygons": [{"kind": "building", "points": [[0, 0], [9, 0], [9, 9]], "base": 0, "top": 20},
                        {"kind": "tree", "points": [[1, 1], [1.4, 1], [1.4, 1.4], [1, 1.4]], "base": 0.0, "top": 3.0}]}
    p, idx = H._footprint_prisms(col)
    assert len(p) == 8 and len(idx) == 4 * 2 + 2 * 2                       # the trunk only: 4 sides, 2 caps
    assert p[:, 2].min() == 0.0 and p[:, 2].max() == 3.0 and p[:, 0].max() == pytest.approx(1.4)
    e = {}                                                                 # closed: every edge in two triangles
    for t in idx:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e[frozenset((a, b))] = e.get(frozenset((a, b)), 0) + 1
    assert set(e.values()) == {2}
    p, idx = H._tree_crowns({"trees": [[10.0, -5.0, "zelkova", 1.0, 0.0], [30.0, 0.0, "cherry", 0.5, 0.0]]})
    c = p.reshape(-1, 3, 3)[:, 0]
    first = c[np.hypot(c[:, 0] - 10.0, c[:, 1] + 5.0) < 5.0]
    cz, r, h = H.CROWNS["zelkova"]
    assert len(first) == int(H.LEAF_DENSITY * 4.0 / 3.0 * math.pi * r * r * h)
    assert np.all(((first[:, 0] - 10.0) / r) ** 2 + ((first[:, 1] + 5.0) / r) ** 2 + ((first[:, 2] - cz) / h) ** 2
                  <= 1.0 + 1e-9)                                          # in its crown
    p2, _ = H._tree_crowns({"trees": [[10.0, -5.0, "zelkova", 1.0, 0.0], [30.0, 0.0, "cherry", 0.5, 0.0]]})
    assert np.array_equal(p, p2)                                           # seeded per tree


def test_poles_stand_at_their_heights_and_carry_lamps_and_signal_heads():
    p, _ = H._footprint_prisms({"polygons": [{"kind": "light", "points": [[0, 0], [0.3, 0], [0.3, 0.3], [0, 0.3]],
                                              "base": 0.0, "top": 3.0}]})
    assert p[:, 2].max() == pytest.approx(H.POLE_TOPS["light"])          # not cut at the footprint's 3 m
    p, idx = H._furniture_heads({"lights": [[0.0, 0.0, math.pi / 2, 0]],
                                 "signals": [{"kind": "vehicle", "x": 0.0, "y": 3.3, "z": 5.2, "yaw": 0.0,
                                              "pole": [0.0, 0.0]},
                                             {"kind": "pedestrian", "x": 5.0, "y": 0.0, "z": 2.4, "yaw": 0.0,
                                              "pole": [5.0, 0.0]}]})
    assert len(p) == 5 * 8 and len(idx) == 5 * 12 and idx.max() == len(p) - 1   # arm, lamp, head, arm, head
    lamp = p[8:16]
    assert lamp[:, :2].mean(axis=0) == pytest.approx([0.0, 1.75], abs=1e-9)    # out along its yaw (north)
    head = p[16:24]
    assert head[:, 2].min() == pytest.approx(5.2) and head[:, 1].max() - head[:, 1].min() == pytest.approx(1.25)
    assert p[32:40, 2].min() == pytest.approx(2.4)                              # the pedestrian head


def test_the_ego_body_stands_in_each_revolution_where_the_car_is(tmp_path):
    states = [_state(t, 2.0 * t, 0.0, 0.0) for t in np.arange(0.0, 1.01, 0.02)]
    track = H.Track(states, [1.4, 0.0, 1.9])
    assert track.base_at(0.5) == pytest.approx((1.0, 0.0, 0.0, 0.0))
    ego = {"centre": (1.35, 0.0), "length": 4.7, "width": 1.8, "height": 1.5}
    frames = H.write_inputs(tmp_path / "w", track, [], [], "vlp16", 0.2, 0.3, "/d", ego)
    assert frames[0]["ids"][H.EGO_PART] == (int(PointLabel.VEHICLE), -1)
    v = np.array([list(map(float, ln.split()[1:])) for ln in (tmp_path / "w" / "f00000_ego.obj").read_text().splitlines()
                  if ln.startswith("v ")])
    assert v.mean(axis=0) == pytest.approx([2.0 * 0.25 + 1.35, 0.0, 0.75], abs=1e-6)          # at 0.25 s
    assert v[:, 2].max() == pytest.approx(1.5) and "f00000_ego.obj" in (tmp_path / "w" / "scene_00000.xml").read_text()
