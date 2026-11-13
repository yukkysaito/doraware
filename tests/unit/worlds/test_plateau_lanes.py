"""The lane graph estimated from a city model's carriageways (worlds/plugins/plateau/lanes.py),
on a hand-drawn carriageway (no PLATEAU data): an 8 m ring road round two blocks, crossed in
the middle by a 12 m main road."""
import numpy as np
import pytest
import shapely

from doraware.simulation.traffic.model import Ego, TrafficModel, _box_hits_quad
from doraware.simulation.traffic.network import parse_network
from doraware.worlds.plugins.plateau.lanes import EDGE, lane_graph


def _carriageway():
    ring = shapely.box(-100, -60, 100, 60).difference(shapely.box(-92, -52, 92, 52))       # 8 m wide
    main = shapely.box(-100, -6, 100, 6)                                                      # 12 m wide
    return [ring, main]


def _height(x, y):
    return 0.01 * x + 0.5                       # a gentle slope (the road's height, m)


@pytest.fixture(scope="module")
def graph():
    return lane_graph(_carriageway(), _height, log=lambda m: None)


def test_lanes_both_ways_by_width_with_a_way_on_from_every_lane(graph):
    js, stats = graph
    lanes = js["lanes"]
    road = [ln for ln in lanes if ln["kind"] == "road"]
    assert stats["lanes"] == len(road) and stats["roads"] == 3      # the ring's halves and the main road
    assert min(np.linalg.norm(np.diff(np.array(ln["points"]), axis=0), axis=1).sum() for ln in road) > 80.0
    assert all(ln["successors"] for ln in lanes)                     # nobody stops dead at a lane's end
    for ln in lanes:                                                   # a route runs on without a jump
        for c in ln["successors"]:
            assert np.hypot(*(np.array(lanes[c]["points"][0]) - np.array(ln["points"][-1]))) < 0.01
    by_road = {}
    for ln in road:
        by_road.setdefault(ln["road"], []).append(ln)
    for lns in by_road.values():
        main = all(abs(y) < 8.0 for ln in lns for _, y in ln["points"])     # the 12 m road; else the 8 m ring
        heads = [np.array(ln["points"][-1]) - np.array(ln["points"][0]) for ln in lns]
        ways = [sum(np.dot(heads[0], h) > 0 for h in heads), sum(np.dot(heads[0], h) < 0 for h in heads)]
        assert ways == ([2, 2] if main else [1, 1]), (main, ways)       # both ways, lanes by width


def test_the_main_road_has_priority_and_the_side_roads_stop_signs(graph):
    js, stats = graph
    lanes = js["lanes"]
    assert stats["stop_signs"] > 0
    for ln in lanes:
        if ln["kind"] != "road" or not ln["successors"]:
            continue
        end = np.array(ln["points"][-1])
        on_main = abs(ln["points"][0][1] - ln["points"][-1][1]) < 1.0 and abs(end[1]) < 8.0
        cons = [lanes[c] for c in ln["successors"]]
        if on_main:
            assert not ln["stop_sign"] and all(c["priority"] == 1 for c in cons)
    assert any(ln["stop_sign"] for ln in lanes if ln["kind"] == "road")


def test_lanes_keep_inside_the_carriageway_at_the_road_height(graph):
    js, _ = graph
    u = shapely.unary_union(_carriageway())
    for ln in js["lanes"]:
        p = np.array(ln["points"])
        assert np.allclose(ln["z"], [_height(x, y) for x, y in p], atol=1e-3)
        if ln["kind"] == "road":
            assert shapely.distance(u.boundary, shapely.points(p)).min() >= EDGE - 0.35   # (off the kerb)


def test_no_lane_through_a_building_over_the_road_area():
    """A building whose corner juts 1.5 m into the main road (the data's footprints overlap the
    road areas) is not drivable: no lane runs through it."""
    block = shapely.Polygon([(10, 4.5), (30, 4.5), (30, 20), (10, 20)])
    plain, _ = lane_graph(_carriageway(), _height, log=lambda m: None)
    js, _ = lane_graph(_carriageway(), _height, log=lambda m: None, buildings=[block])
    through = lambda g: [ln["id"] for ln in g["lanes"] if shapely.LineString(ln["points"]).intersects(block)]  # noqa: E731
    assert through(plain)                              # (without it a lane runs through the building)
    assert not through(js)
    for ln in js["lanes"]:                             # still joined without a jump
        for c in ln["successors"]:
            assert np.hypot(*(np.array(js["lanes"][c]["points"][0]) - np.array(ln["points"][-1]))) < 0.01


def test_lane_points_are_dense_enough_to_find_the_conflicts(graph):
    """Conflicts are found from the lanes' points: no gap between two points longer than the
    town's sample (a turn moved in off the kerb could leave a long straight chord without points,
    and a vehicle waiting on it stood in the crossing traffic's way)."""
    from doraware.worlds.plugins.town.network import SAMPLE
    for ln in graph[0]["lanes"]:
        gaps = np.linalg.norm(np.diff(np.array(ln["points"]), axis=0), axis=1)
        assert gaps.max() <= SAMPLE + 1e-3, (ln["id"], gaps.max())


def test_the_graph_is_deterministic():
    a, _ = lane_graph(_carriageway(), _height, log=lambda m: None)
    b, _ = lane_graph(_carriageway(), _height, log=lambda m: None)
    assert a == b


def test_traffic_runs_on_it_without_overlaps(graph):
    net = parse_network(graph[0])
    m = TrafficModel(net, 25, 0, 1)
    box = lambda v: Ego(*v.pose, v.length, v.width, v.v)   # noqa: E731
    moved = {v.id: 0.0 for v in m.vehicles}
    for k in range(int(180 / 0.05)):
        m.step(0.05)
        for v in m.vehicles:
            moved[v.id] += v.v * 0.05
        if k % 4 == 0:
            vs = m.vehicles
            for i, a in enumerate(vs):
                for b in vs[i + 1:]:
                    if abs(a.pose[0] - b.pose[0]) < 12 and abs(a.pose[1] - b.pose[1]) < 12:
                        assert not _box_hits_quad(box(a), box(b).corners(), -0.05), (m.t, a.id, b.id)
    assert min(moved.values()) > 100.0                                 # everybody gets around
    f = m.frame()
    assert f.vehicles.shape == (25, 6) and np.allclose(f.vehicles[:, 5], [_height(*v.pose[:2]) for v in m.vehicles],
                                                       atol=0.05)


def test_buses_keep_off_lanes_narrower_than_they_are(graph):
    """On an estimated graph narrow streets get 2.2 m lanes; a bus (2.3 m) turns into one only
    if it has no other way (it and the oncoming traffic would not pass each other there)."""
    import copy
    js = copy.deepcopy(graph[0])
    ring = {ln["road"] for ln in js["lanes"] if ln["kind"] == "road" and any(abs(y) > 50 for _, y in ln["points"])}
    for ln in js["lanes"]:
        if ln["kind"] == "road" and ln["road"] in ring:
            ln["width"] = 2.2                          # the ring road: narrow lanes
    m = TrafficModel(parse_network(js), 40, 0, 3)
    buses = [v for v in m.vehicles if v.kind == "bus"]
    assert buses
    driven = {v.id: [v.lane] for v in buses}
    for _ in range(int(300 / 0.05)):
        m.step(0.05)
        for v in buses:
            if v.lane != driven[v.id][-1]:
                driven[v.id].append(v.lane)
    lanes = m.net.lanes
    checked = 0
    for v in buses:
        for a, b in zip(driven[v.id], driven[v.id][1:]):
            if lanes[a].kind != "road" or lanes[b].kind != "connector":
                continue
            fits = [m._fits(v, q) for q in lanes[a].successors]
            if any(fits) and not all(fits):
                checked += 1
                assert m._fits(v, b), (v.id, a, b)
    assert checked > 0                                 # (it had the choice somewhere)


def test_a_long_vehicle_keeps_off_a_tight_bend_its_body_would_swing_out_of(graph):
    """A 9 m bus on a bend of radius R swings about L^2 / 8R out of its lane: a lane wide enough
    for it straight is not one with a bend of a few metres (the town's bends: no change)."""
    m = TrafficModel(parse_network(graph[0]), 1, 0, 1)
    bus = m.vehicles[0]
    bus.kind, bus.length, bus.width = "bus", 9.0, 2.3
    straight = next(ln for ln in m.net.lanes if ln.kind == "road" and m._tightest(ln) > 100.0)   # (swing < 0.4 m)
    assert m._fits(bus, straight.id) == (straight.width >= 2.7)
    a = np.linspace(0.0, np.pi, 80)                     # a lane bending round 6 m, 3.4 m wide
    straight.points = np.stack([6.0 * np.cos(a), 6.0 * np.sin(a)], axis=1)
    m._radius.clear()
    assert abs(m._tightest(straight) - 6.0) < 0.3
    straight.width = 3.4
    assert not m._fits(bus, straight.id)
