"""Simulated traffic (simulation/traffic) on a small generated town: signals, safety
invariants of vehicles and pedestrians, the ego vehicle as an obstacle, determinism
and its outputs."""
import math

import numpy as np
import pytest

import doraware.simulation.plugins.godot.frame as gf
from doraware.interfaces import Header, ObjectClass, Pose2D, SimulationScene
from doraware.simulation.ground_truth import TRAFFIC_ID_OFFSET, scene_objects
from doraware.simulation.traffic.model import Ego, TrafficModel, _box_hits_quad
from doraware.simulation.traffic.network import FLASH, GREEN, RED, STOP, WALK, YELLOW, parse_network
from doraware.worlds.plugins.town.layout import build_layout
from doraware.worlds.plugins.town.network import build_network, to_json
from doraware.worlds.plugins.town.params import TownParams

DT = 0.02


def _net(**kw):
    p = TownParams.parse({"grid_x": [-90, 0, 90], "grid_y": [-90, 0, 90], "arterial_x": [1], "arterial_y": [],
                          "attribution": ["test"], **kw})
    n = build_network(p)
    return parse_network(to_json(n, build_layout(n).walkways_json()))


@pytest.fixture(scope="module")
def net():
    return _net()


def _box(v):
    return Ego(*v.pose, v.length, v.width, v.v)


def test_signal_states_follow_the_plan(net):
    g = next(iter(net.signals.groups))
    plan = net.signals.groups[g]
    t0 = plan.green[0] - plan.offset + plan.cycle * 3        # sim time at the start of the green
    assert net.signals.vehicle(g, t0 + 0.1) == GREEN and net.signals.pedestrian(g, t0 + 0.1) == WALK
    assert net.signals.pedestrian(g, t0 + plan.flash[0] - plan.green[0] + 0.1) == FLASH
    assert net.signals.vehicle(g, t0 + plan.yellow[0] - plan.green[0] + 0.1) == YELLOW
    assert net.signals.pedestrian(g, t0 + plan.yellow[0] - plan.green[0] + 0.1) == STOP
    assert net.signals.vehicle(g, t0 + plan.yellow[1] - plan.green[0] + 0.1) == RED
    assert net.signals.vehicle("no such group", 5.0) == GREEN


def test_traffic_is_deterministic(net):
    def run(seed):
        m = TrafficModel(net, 12, 20, seed)
        for _ in range(500):
            m.step(DT)
        return [v.pose for v in m.vehicles] + [p.pose for p in m.pedestrians]
    assert run(3) == run(3)
    assert run(3) != run(4)


def test_traffic_keeps_its_safety_invariants(net):
    """A minute of busy traffic: no two vehicles overlap, no vehicle touches a pedestrian,
    no vehicle's front crosses a stop line on red, and everything keeps moving."""
    m = TrafficModel(net, 26, 80, 1)
    crossed = {}
    moved = np.zeros(len(m.vehicles))
    for k in range(int(60 / DT)):
        m.step(DT)
        for v in m.vehicles:
            ln = net.lanes[v.lane]
            moved[v.id] += v.v * DT
            if ln.kind == "road" and ln.group and v.s + v.length / 2 > ln.length and crossed.get(v.id) != ln.id:
                crossed[v.id] = ln.id
                assert net.signals.vehicle(ln.group, m.t) != RED or v.go.get(ln.id), "a red light run"
        if k % 5:
            continue
        vs = m.vehicles
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                if abs(a.pose[0] - b.pose[0]) < 12 and abs(a.pose[1] - b.pose[1]) < 12:
                    assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05), f"vehicles {a.id}, {b.id} overlap"
            for p in m.pedestrians:
                if abs(a.pose[0] - p.pose[0]) < 8 and abs(a.pose[1] - p.pose[1]) < 8:
                    assert _box(a).distance(np.array([p.pose[:2]]))[0] > 0.25, f"vehicle {a.id} hits {p.id}"
    assert (moved > 20.0).mean() > 0.9 and m.deadlock_breaks == 0


def test_vehicles_stop_behind_a_stopped_ego_and_pass_it_where_there_is_a_lane_beside(net):
    two = next(ln for ln in net.lanes if ln.kind == "road" and ln.adjacent and ln.length > 50)
    x, y, yaw = two.pose(28.0)
    ego = Ego(x, y, yaw, 4.9, 1.9, 0.0)
    m = TrafficModel(net, 26, 0, 2, ego)
    passed = 0
    for _ in range(int(120 / DT)):
        m.step(DT, ego)
        for v in m.vehicles:
            assert not _box_hits_quad(_box(v), ego.corners(), -0.05), f"vehicle {v.id} hits the ego"
            if v.from_lane == two.id:
                passed += 1
    assert passed > 0, "nobody passed the stopped ego vehicle"


def test_pedestrians_do_not_step_out_in_front_of_a_vehicle_on_the_crosswalk(net):
    cw_id, cw = next(iter(net.crosswalks.items()))
    c = cw["polygon"].mean(axis=0)
    along = cw["points"][1] - cw["points"][0]
    ego = Ego(float(c[0]), float(c[1]), math.atan2(along[1], along[0]) + math.pi / 2, 4.9, 1.9, 0.0)
    m = TrafficModel(net, 0, 60, 5, ego)
    for _ in range(int(120 / DT)):
        m.step(DT, ego)
        for p in m.pedestrians:
            e = net.walkways.edges[p.edge]
            if e["kind"] == "crosswalk" and e["crosswalk"] == cw_id:
                assert p.waiting, "a pedestrian started across a crosswalk blocked by a vehicle"


def test_spawning_keeps_clear_of_the_ego_and_outputs_match(net):
    ego = Ego(0.0, 0.0, 0.0, 4.9, 1.9, 0.0)
    m = TrafficModel(net, 20, 30, 0, ego)
    assert len(m.vehicles) == 20 and len(m.pedestrians) == 30
    for v in m.vehicles:
        assert ego.distance(np.array([v.pose[:2]]))[0] > 15.0
    f = m.frame()
    assert f.vehicles.shape == (20, 5) and f.pedestrians.shape == (30, 5) and f.signals
    a = m.agents()
    assert [v["id"] for v in a.vehicles] == list(range(20)) and len(a.pedestrians) == 30
    o = m.objects()
    assert (o["classification"][20:] == int(ObjectClass.PEDESTRIAN)).all()
    assert np.allclose(o["z"][20:], f.pedestrians[:, 4] + o["height"][20:] / 2)
    scene = SimulationScene(initial_pose=Pose2D(), goal_pose=Pose2D())
    gt = scene_objects(scene, Header(stamp=5), m)
    assert list(gt.object_id) == [TRAFFIC_ID_OFFSET + k for k in range(50)]
    g = gf.traffic_poses(f)
    assert g["v"][0][0] == f.vehicles[0, 0] and g["v"][0][1] == -f.vehicles[0, 1]
    assert len(g["p"][0]) == 5 and set(g["signals"]) == set(f.signals)
    assert "signals" not in gf.traffic_poses(f, signals=False)
