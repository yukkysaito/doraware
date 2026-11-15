"""Pedestrians on a city model's sidewalks (simulation/traffic/city.py), on hand-written data:
a sidewalk's loop inside its outline at the ground's height plus the kerb, walked."""
import json

import numpy as np
import pytest

from doraware.simulation.traffic.city import INSET, KERB, ROAD_GAP, GroundHeight, sidewalk_network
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
    assert pts[:, 0].min() == pytest.approx(INSET, abs=0.05)                        # INSET from its outline,
    assert pts[:, 1].max() == pytest.approx(4 - INSET - ROAD_GAP, abs=0.05)          # more from the carriageway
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


def test_nobody_walks_round_a_traffic_island_or_on_the_carriageway(tmp_path):
    """A sidewalk area with carriageway all round (an island) has no loop; where a sidewalk area
    overlaps the carriageway, its loop keeps off the carriageway."""
    gb = tmp_path / "ground.bin"
    np.array([(-50, 0, 50), (50, 0, 50), (50, 0, -50), (-50, 0, 50), (50, 0, -50), (-50, 0, -50)], dtype="<f4").tofile(gb)
    island = {"id": "i", "class": "sidewalk", "points": [[10, 10], [30, 10], [30, 14], [10, 14]], "holes": []}
    road = {"id": "r", "class": "carriageway", "points": [[0, 4], [40, 4], [40, 20], [0, 20]],
            "holes": [[[10, 10], [30, 10], [30, 14], [10, 14]]]}
    wide = {"id": "w", "class": "sidewalk", "points": [[0, -6], [40, -6], [40, 6], [0, 6]], "holes": []}   # 2 m over it
    (tmp_path / "surfaces.json").write_text(json.dumps({"frame": "map", "polygons": [island, road, wide]}))
    net = sidewalk_network(tmp_path / "surfaces.json", gb)
    assert len(net.walkways.edges) == 1                                   # the island: none
    pts = net.walkways.edges[0]["points"]
    assert pts[:, 1].max() <= 4 - INSET - ROAD_GAP + 0.05 and pts[:, 1].min() >= -6 + INSET - 0.05


def test_the_loop_keeps_off_a_lane_that_crosses_the_sidewalk(tmp_path):
    """An estimated lane graph may cut across an area the data has as sidewalk (where its
    carriageways do not meet): with the lanes given, people keep off where the vehicles drive."""
    from doraware.simulation.traffic.city import LANE_BODY
    lane = np.array([[15.0, -10.0], [15.0, 20.0]])        # straight across the sidewalk
    plain = sidewalk_network(*_world(tmp_path))
    off = sidewalk_network(*_world(tmp_path), [lane])
    near = lambda net: min(float(np.abs(e["points"][:, 0] - 15.0).min()) for e in net.walkways.edges)   # noqa: E731
    assert near(plain) < LANE_BODY                          # (without the lanes the loop runs across it)
    assert near(off) >= LANE_BODY + ROAD_GAP + INSET - 0.3


def test_the_loop_keeps_off_a_lane_running_just_beside_the_sidewalk(tmp_path):
    """A lane beside a sidewalk's outline (its vehicles' corridor not over it, but within the kerb
    gap) keeps the loop as far off as a lane over it would."""
    from doraware.simulation.traffic.city import LANE_BODY
    lane = np.array([[-10.0, -1.5], [40.0, -1.5]])        # along the sidewalk's outer edge (y = 0)
    plain = sidewalk_network(*_world(tmp_path))
    off = sidewalk_network(*_world(tmp_path), [lane])
    low = lambda net: min(float(e["points"][:, 1].min()) for e in net.walkways.edges)   # noqa: E731
    assert low(plain) + 1.5 < LANE_BODY + ROAD_GAP + INSET - 0.3      # (without the gap it walks nearer)
    assert low(off) + 1.5 >= LANE_BODY + ROAD_GAP + INSET - 0.05
