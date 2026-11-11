"""Pedestrians on a city model's sidewalks (simulation/traffic/city.py), on hand-written data:
a sidewalk's loop inside its outline at the ground's height plus the kerb, walked."""
import json

import numpy as np
import pytest

from doraware.simulation.traffic.city import INSET, KERB, GroundHeight, sidewalk_network
from doraware.simulation.traffic.model import TrafficModel


def _world(tmp_path, z=2.0):
    # ground: a 100 m square at height z (Godot frame: x, y up, z = -map y), two triangles
    a, b, c, d = (-50, z, 50), (50, z, 50), (50, z, -50), (-50, z, -50)
    np.array([a, b, c, a, c, d], dtype="<f4").tofile(tmp_path / "ground.bin")
    side = {"id": "s0", "class": "sidewalk", "level": 0, "points": [[0, 0], [30, 0], [30, 4], [0, 4]], "holes": []}
    road = {"id": "c0", "class": "carriageway", "level": 0, "points": [[0, 4], [30, 4], [30, 14], [0, 14]], "holes": []}
    (tmp_path / "surfaces.json").write_text(json.dumps({"frame": "map", "polygons": [side, road]}))
    return tmp_path / "surfaces.json", tmp_path / "ground.bin"


def test_the_ground_height_is_read_from_the_triangles(tmp_path):
    _, g = _world(tmp_path, 2.5)
    gh = GroundHeight(g)
    assert gh.at(10.0, -20.0) == pytest.approx(2.5) and np.isnan(gh.at(80.0, 0.0))


def test_a_sidewalk_is_a_loop_inside_its_outline_at_its_height(tmp_path):
    net = sidewalk_network(*_world(tmp_path))
    assert len(net.lanes) == 0 and len(net.walkways.edges) == 1        # the carriageway is not walked
    e = net.walkways.edges[0]
    pts = e["points"]
    assert pts[:, 0].min() == pytest.approx(INSET, abs=0.05) and pts[:, 1].max() == pytest.approx(4 - INSET, abs=0.05)
    assert np.allclose(e["zs"], 2.0 + KERB)


def test_pedestrians_walk_the_loop_at_its_height(tmp_path):
    m = TrafficModel(sidewalk_network(*_world(tmp_path)), 0, 5, 0)
    assert len(m.vehicles) == 0 and len(m.pedestrians) == 5
    start = [p.pose[:2] for p in m.pedestrians]
    for _ in range(200):
        m.step(0.05)
    for p, s0 in zip(m.pedestrians, start):
        assert p.z == pytest.approx(2.0 + KERB) and np.hypot(p.pose[0] - s0[0], p.pose[1] - s0[1]) > 1.0
        assert INSET - 1.1 <= p.pose[1] <= 4 - INSET + 1.1          # on the sidewalk (its side offset)
