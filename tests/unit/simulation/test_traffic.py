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
def long_net():
    """Longer blocks: two-lane streets long enough to pass one at the kerb and be back in, with the
    way back in, 15 m before the junction."""
    return _net(grid_x=[-130, 0, 130], grid_y=[-130, 0, 130])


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


def test_a_roundabout_lets_traffic_through_one_at_a_time_where_paths_overlap():
    """A town whose centre junction is a roundabout: two minutes of traffic, no two vehicles
    overlap (in the ring included), vehicles pass through it and nothing locks up."""
    rnet = _net(arterial_x=[], roundabouts=[[1, 1]])
    assert len([ln for ln in rnet.lanes if ln.kind == "connector" and not ln.group and ln.conflicts]) >= 12
    m = TrafficModel(rnet, 30, 40, 4)
    centre = np.array([0.0, 0.0])
    through = set()
    for k in range(int(120 / DT)):
        m.step(DT)
        for v in m.vehicles:
            if np.linalg.norm(np.asarray(v.pose[:2]) - centre) < 9.5:
                through.add(v.id)
        if k % 5:
            continue
        vs = m.vehicles
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                if abs(a.pose[0] - b.pose[0]) < 12 and abs(a.pose[1] - b.pose[1]) < 12:
                    assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05), f"vehicles {a.id}, {b.id} overlap"
    assert len(through) >= 8 and m.deadlock_breaks == 0


def test_a_busy_roundabout_does_not_lock_up():
    """70 vehicles for four minutes round a roundabout: vehicles stuck waiting for each other
    in a ring (each in the other's conflict zone) move on where the other's body is not in
    their way, so none stands at it for long, and still no two overlap."""
    rnet = _net(arterial_x=[], roundabouts=[[1, 1]])
    m = TrafficModel(rnet, 70, 20, 3)
    still, worst = {}, 0.0
    for k in range(int(240 / DT)):
        m.step(DT)
        for v in m.vehicles:
            near = np.hypot(*v.pose[:2]) < 16.0
            still[v.id] = still.get(v.id, 0.0) + DT if (near and v.v < 0.1) else 0.0
            worst = max(worst, still[v.id])
        if k % 5:
            continue
        vs = [v for v in m.vehicles if np.hypot(*v.pose[:2]) < 30.0]
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                if abs(a.pose[0] - b.pose[0]) < 12 and abs(a.pose[1] - b.pose[1]) < 12:
                    assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05), f"vehicles {a.id}, {b.id} overlap"
    assert worst < 90.0, f"a vehicle stood {worst:.0f} s at the roundabout"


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


def test_pedestrians_on_a_crosswalk_step_round_a_vehicle_that_stops_on_it(net):
    """A vehicle stops with its nose 1 m onto a crosswalk while people are on it: they step
    round it within the crosswalk and get across (no one waits there for ever, which with
    a vehicle waiting for them would be a deadlock), without touching it."""
    m = TrafficModel(net, 0, 300, 3, None)
    cw_id, people = None, []
    for _ in range(int(120 / DT)):                       # until someone is crossing
        m.step(DT, None)
        for cid in net.crosswalks:
            people = [p for p in m.pedestrians if net.walkways.edges[p.edge]["kind"] == "crosswalk"
                      and net.walkways.edges[p.edge]["crosswalk"] == cid and not p.waiting
                      and 1.0 < p.s < 3.0]
            if people:
                cw_id = cid
                break
        if people:
            break
    assert people
    cw = net.crosswalks[cw_id]
    p0 = people[0]
    a, b = np.asarray(cw["points"][0], float), np.asarray(cw["points"][1], float)
    along = (b - a) / np.linalg.norm(b - a)
    road = np.array([-along[1], along[0]])               # across the crosswalk: the road's direction
    width = float(cw.get("width", 4.0))
    lateral = float(np.dot(np.asarray(p0.pose[:2]) - a, road))
    side = 1.0 if lateral >= 0.0 else -1.0               # come in from the side p0 walks on
    nose = side * (width / 2 - 1.5)                      # 1.5 m onto the crosswalk
    at = a + along * float(np.dot(np.asarray(p0.pose[:2]) - a, along) + 1.5)
    c = at + road * (nose + side * 4.9 / 2)
    ego = Ego(float(c[0]), float(c[1]), math.atan2(-side * road[1], -side * road[0]), 4.9, 1.9, 0.0)
    assert m._vehicle_ahead(p0, 1.6, ego) is ego         # p0's way is blocked
    ids = {p.id for p in people}
    left = set()
    for _ in range(int(40 / DT)):
        m.step(DT, ego)
        for p in m.pedestrians:
            if p.id in ids:
                e = net.walkways.edges[p.edge]
                if e["kind"] != "crosswalk" or e["crosswalk"] != cw_id:
                    left.add(p.id)
                assert float(ego.distance(np.array([p.pose[:2]]))[0]) > 0.25, "a pedestrian walked into the vehicle"
    assert left == ids, f"stuck on the crosswalk {cw_id}: {sorted(ids - left)}"


def test_a_tenth_of_the_people_ride_bicycles_on_the_sidewalks(net):
    """Cyclists: about CYCLISTS of the people, faster, on the walkways by the same rules;
    ground truth class BICYCLE with a bicycle's box; the GUI and the bodies know them."""
    from doraware.simulation.traffic.model import BIKE_SIZE, CYCLE_SPEED, CYCLISTS
    m = TrafficModel(net, 0, 400, 2, None)
    bikes = [p for p in m.pedestrians if p.bike]
    assert abs(len(bikes) / len(m.pedestrians) - CYCLISTS) < 0.05
    assert all(CYCLE_SPEED[0] <= p.v_des <= CYCLE_SPEED[1] for p in bikes)
    o = m.objects()
    n = len(m.vehicles)
    for j, p in enumerate(m.pedestrians):
        cls = int(o["classification"][n + j])
        assert cls == (int(ObjectClass.BICYCLE) if p.bike else int(ObjectClass.PEDESTRIAN))
        if p.bike:
            assert (o["length"][n + j], o["width"][n + j]) == BIKE_SIZE
    assert sum(1 for a in m.agents().pedestrians if a["bike"]) == len(bikes)
    for _ in range(int(30 / DT)):
        m.step(DT, None)
    assert max(p.v for p in bikes) > 2.5                  # they ride, not walk


def test_spawning_keeps_clear_of_the_ego_and_outputs_match(net):
    ego = Ego(0.0, 0.0, 0.0, 4.9, 1.9, 0.0)
    m = TrafficModel(net, 20, 30, 0, ego)
    assert len(m.vehicles) == 20 and len(m.pedestrians) == 30
    for v in m.vehicles:
        assert ego.distance(np.array([v.pose[:2]]))[0] > 15.0
    f = m.frame()
    assert f.vehicles.shape == (20, 6) and np.all(f.vehicles[:, 5] == 0.0) and f.pedestrians.shape == (30, 6) and f.signals
    a = m.agents()
    assert [v["id"] for v in a.vehicles] == list(range(20)) and len(a.pedestrians) == 30
    o = m.objects()
    out = [p for p in m.pedestrians if not p.hidden]          # (couriers aboard their vehicles are not)
    assert len(out) < 30 and o["classification"][20:].tolist() == [
        int(ObjectClass.BICYCLE if p.bike else ObjectClass.PEDESTRIAN) for p in out]
    assert np.allclose(o["z"][20:], f.pedestrians[[p.id for p in out], 4] + o["height"][20:] / 2)
    scene = SimulationScene(initial_pose=Pose2D(), goal_pose=Pose2D())
    gt = scene_objects(scene, Header(stamp=5), m)
    assert list(gt.object_id) == [TRAFFIC_ID_OFFSET + k for k in list(range(20)) + [20 + p.id for p in out]]
    g = gf.traffic_poses(f)
    assert g["v"][0][0] == f.vehicles[0, 0] and g["v"][0][1] == -f.vehicles[0, 1]
    assert len(g["p"][0]) == 6 and set(g["signals"]) == set(f.signals)
    old = gf.traffic_poses(type(f)(f.vehicles, f.pedestrians[:, :5], {}))      # rows without the activity: 0
    assert all(len(r) == 6 and r[5] == 0.0 for r in old["p"])
    assert "signals" not in gf.traffic_poses(f, signals=False)
    ids, states = m.lights()                                  # every stop line's light (TrafficLightState)
    assert len(ids) == sum(1 for ln in net.lanes if ln.kind == "road" and ln.group)
    assert set(states.tolist()) <= {1, 2, 3}
    for lid, st in zip(ids, states):
        assert st == 1 + net.signals.vehicle(net.lanes[int(lid)].group, m.t)


def test_a_far_turning_vehicle_yields_to_an_ego_driving_straight_through_the_junction(net):
    """An oncoming vehicle turning across the ego's path (far turn) at the moment the ego
    drives straight through the centre junction on green: it waits, the ego passes."""
    import random as _random
    from doraware.simulation.traffic.model import Vehicle
    j = next(g for g in net.signals.groups if g.startswith("J4") and g.endswith("x"))
    plan = net.signals.groups[j]
    # the westbound lane into the centre junction and its far turn (to the north when driving on the left)
    west_in = next(ln for ln in net.lanes if ln.kind == "road" and ln.group == j
                   and ln.points[-1][0] < ln.points[0][0] - 1.0)
    far = next(q for q in west_in.successors if net.lanes[q].turn == "far")
    # several timings, all with the ego near enough to be seen before the vehicle enters the junction
    # (a vehicle already turning when the ego comes is the ego's to wait for)
    for lead, before in ((0.0, 10.0), (0.0, 20.0), (4.0, 10.0), (8.0, 10.0), (12.0, 10.0), (12.0, 20.0)):
        m = TrafficModel(net, 0, 0, 0)
        m.t = (plan.green[0] - plan.offset) % plan.cycle      # the start of the green
        v = Vehicle(0, "sedan", 1, 4.5, 1.76, 1.45, 0, west_in.id, west_in.length - before, 6.0, 1.0,
                    _random.Random(0), route=[far])
        v.pose = west_in.pose(v.s)
        m.vehicles = [v]
        x0 = -40.0 + lead
        for k in range(int(12 / DT)):
            ego = Ego(x0 + 9.0 * k * DT, 1.65, 0.0, 4.9, 1.9, 9.0)
            m.step(DT, ego)
            assert not _box_hits_quad(_box(v), ego.corners(), -0.05), f"the far turner hits the ego {lead, before}"


def test_a_far_turner_from_a_pocket_waits_clear_of_the_whole_oncoming_carriageway(net):
    """Turning across a two-lane carriageway on which only the far lane has a vehicle coming:
    the turner waits before the near lane too, not standing in it."""
    import random as _random
    from doraware.simulation.traffic.model import Vehicle
    pk = next(ln for ln in net.lanes if ln.kind == "road" and ln.index < 0 and ln.points[-1][1] > ln.points[0][1]
              and abs(ln.points[-1][1]) < 40.0)                          # northbound, into the centre junction
    far = next(q for q in pk.successors if net.lanes[q].turn == "far")
    sb1 = next(ln for ln in net.lanes if ln.kind == "road" and ln.index == 1 and ln.group == pk.group
               and ln.points[-1][1] < ln.points[0][1])                    # southbound, the far lane
    straight = next(q for q in sb1.successors if net.lanes[q].turn == "straight")
    plan = net.signals.groups[pk.group]
    m = TrafficModel(net, 0, 0, 0)
    m.t = (plan.green[0] - plan.offset) % plan.cycle + 1.0
    v = Vehicle(0, "sedan", 1, 4.5, 1.76, 1.45, 0, pk.id, pk.length - 3.0, 3.0, 1.0, _random.Random(0), route=[far])
    w = Vehicle(1, "sedan", 1, 4.5, 1.76, 1.45, 0, sb1.id, sb1.length - 45.0, 8.0, 1.0, _random.Random(1),
                route=[straight])
    v.pose, w.pose = pk.pose(v.s), sb1.pose(w.s)
    m.vehicles = [v, w]
    edge = 3.25 / 2                                                       # the near southbound lane's edge (x)
    stood = False
    for _ in range(int(6 / DT)):
        m.step(DT)
        if v.v < 0.05 and w.v > 1.0:
            stood = True
            assert max(c[0] for c in _box(v).corners()) < edge, "it waits standing in the near lane"
    assert stood


def test_pedestrians_do_not_walk_into_an_ego_standing_in_the_driveway():
    n = _net()
    road = [e for e in n.walkways.edges if e["kind"] == "sidewalk" and len(e["raised"]) > 1]
    assert road, "a sidewalk loop crosses the parking lot's driveway at road level"
    e = road[0]
    s_gap = (e["raised"][0][1] + e["raised"][1][0]) / 2                   # the middle of the driveway
    k = int(np.searchsorted(e["s"], s_gap))
    x, y = e["points"][k]
    d = e["points"][k + 1] - e["points"][k]
    ego = Ego(float(x), float(y), math.atan2(d[1], d[0]) + math.pi / 2, 4.9, 1.9, 0.0)
    m = TrafficModel(n, 0, 150, 6, ego)
    for _ in range(int(150 / DT)):
        m.step(DT, ego)
        for p in m.pedestrians:
            assert ego.distance(np.array([p.pose[:2]]))[0] > 0.25, f"pedestrian {p.id} walks into the ego"
            if p.edge == road[0] and abs(p.s - s_gap) < 1.0:
                assert p.z == 0.0, "the driveway is at road level"


def test_ground_truth_yaw_rates_follow_the_turns(net):
    m = TrafficModel(net, 20, 10, 1)
    seen = 0.0
    for _ in range(int(30 / DT)):
        prev = [v.pose[2] for v in m.vehicles]
        m.step(DT)
        o = m.objects()
        for i, v in enumerate(m.vehicles):
            dyaw = (v.pose[2] - prev[i] + math.pi) % (2 * math.pi) - math.pi
            assert o["yaw_rate"][i] == pytest.approx(dyaw / DT)
            seen = max(seen, abs(o["yaw_rate"][i]))
    assert seen > 0.2, "no vehicle turned"


def test_a_bus_stands_at_its_stop_then_drives_on_and_cars_do_not_stop_there():
    """A stop on a road lane: a bus coming along it stops with its middle at the stop, stands
    BUS_DWELL there, then drives on past it; a car on the same lane does not stop."""
    import random as _random
    from doraware.simulation.traffic.model import BUS_DWELL, BUS_STOP_GAP, Vehicle
    n = _net()
    ln = max((q for q in n.lanes if q.kind == "road" and q.index >= 0), key=lambda q: q.length)
    ln.stops = [40.0]
    for kind, should_stop in (("bus", True), ("sedan", False)):
        m = TrafficModel(n, 0, 0, 0)
        size = (9.0, 2.3, 3.0) if kind == "bus" else (4.5, 1.76, 1.45)
        v = Vehicle(0, kind, 3 if kind == "bus" else 1, *size, 0, ln.id, 6.0, 6.0, 1.0, _random.Random(0))
        v.pose = ln.pose(v.s)
        m.vehicles = [v]
        stood, s_stood = 0.0, None
        for _ in range(int(40 / DT)):
            m.step(DT)
            if v.lane == ln.id and v.v < 0.05 and 30.0 < v.s < 50.0:      # standing at the stop (not a light)
                stood += DT
                s_stood = v.s
        if should_stop:
            assert stood >= BUS_DWELL - 0.1 and abs(s_stood - 40.0) < BUS_STOP_GAP + 0.6, (stood, s_stood)
            assert v.lane != ln.id or v.s > 45.0                   # drove on
        else:
            assert stood == 0.0


def test_road_cyclists_ride_at_the_kerb_at_a_cycling_speed_and_cars_pass_them(net):
    """ROAD_CYCLISTS of the vehicles are cyclists on the kerb lanes of the multi-lane roads:
    ground truth class BICYCLE, at the kerb edge of their lane, never faster than their own
    top speed, never changing lanes; the cars held up behind them pass in the lane beside."""
    from doraware.simulation.traffic.model import KERB_GAP, ROAD_CYCLE_SPEED, ROAD_CYCLISTS
    m = TrafficModel(net, 50, 0, 1)
    bikes = [v for v in m.vehicles if v.kind == "bicycle"]
    assert len(m.vehicles) == 50 and len(bikes) == round(50 * ROAD_CYCLISTS)
    assert all(v.lane in m._kerb and v.cls == int(ObjectClass.BICYCLE) for v in bikes)
    assert all(ROAD_CYCLE_SPEED[0] <= v.vmax <= ROAD_CYCLE_SPEED[1] for v in bikes)
    passed, was = 0, {v.id: v.from_lane for v in m.vehicles}
    for k in range(int(180 / DT)):
        m.step(DT)
        for b in bikes:
            assert b.v <= b.vmax + 1e-6 and b.lat == 0.0 and b.from_lane == -1
            ln = net.lanes[b.lane]
            x, y, yaw = ln.pose(b.s)
            left = -(b.pose[0] - x) * math.sin(yaw) + (b.pose[1] - y) * math.cos(yaw)
            assert abs(left - (ln.width / 2 - KERB_GAP - b.width / 2)) < 1e-6      # kerb on the left
        for v in m.vehicles:
            if v.kind != "bicycle" and v.from_lane != -1 and was[v.id] == -1:
                passed += any(b.lane == v.from_lane and 0.0 < b.s - v.s < 35.0 for b in bikes)
            was[v.id] = v.from_lane
        if k % 5 == 0:
            for b in bikes:
                for v in m.vehicles:
                    if v is not b and abs(v.pose[0] - b.pose[0]) < 8 and abs(v.pose[1] - b.pose[1]) < 8:
                        assert not _box_hits_quad(_box(v), _box(b).corners(), -0.05), f"{v.id} hits cyclist {b.id}"
    assert passed > 0, "no car passed a road cyclist"


def test_taxis_pick_people_up_at_the_kerb_and_set_them_down_at_another_stop(net, monkeypatch):
    """An empty taxi stops on a kerb lane only for someone walking the sidewalk there towards the
    stop, who hails it: walks up to the kerb beside it and waits there, turned to the road; at the
    taxi standing at the kerb (pulled over, its hazards on) gets in after HAIL_BOARD and is out of
    the world while aboard; it gets out at the taxi's next stop, onto the sidewalk beside it. The
    taxi waits HAIL_LATE at most for someone not there yet."""
    from doraware.simulation.traffic.model import HAIL_BOARD, HAIL_LATE, TAXI_BEFORE, TAXI_DWELL, TAXI_FROM, TAXI_PULL
    import doraware.simulation.traffic.model as tm
    monkeypatch.setattr(tm, "TAXI_STOP_P", 1.0)       # every lane they can: the stops themselves are checked
    m = TrafficModel(net, 50, 120, 2)
    taxis = [v for v in m.vehicles if v.kind == "taxi"]
    assert taxis
    standing: dict = {}
    stops, events = [], []
    aboard = {v.id: -1 for v in taxis}
    for _ in range(int(240 / DT)):
        m.step(DT)
        for v in taxis:
            if v.kerb_wait > 0.0:
                ln = net.lanes[v.lane]
                assert TAXI_FROM - 1.0 <= v.s <= ln.length - TAXI_BEFORE + 1.0
                assert v.v < 0.05 and v.indicator == 3                 # hazards while standing
                assert abs(v.pull - (ln.width / 2 - TAXI_PULL - v.width / 2)) < 1e-6
                x, y, yaw = ln.pose(v.s)
                left = -(v.pose[0] - x) * math.sin(yaw) + (v.pose[1] - y) * math.cos(yaw)
                assert abs(left - v.pull) < 1e-6                       # towards the kerb (left)
                standing[v.id] = standing.get(v.id, 0.0) + DT
            elif v.id in standing:
                stops.append(standing.pop(v.id))
            if v.passenger != aboard[v.id]:                             # someone in or out: at the kerb
                assert v.kerb_wait >= HAIL_BOARD - 1e-9 and v.v < 0.05
                if v.passenger >= 0:
                    events.append("in")
                else:
                    q = m.pedestrians[aboard[v.id]]
                    assert not q.hidden and q.edge == v.kerb_side[0]
                    assert math.hypot(q.pose[0] - v.pose[0], q.pose[1] - v.pose[1]) < 8.0
                    events.append("out")
                aboard[v.id] = v.passenger
            if v.passenger >= 0:
                assert m.pedestrians[v.passenger].hidden
            if v.hailer >= 0:
                q = m.pedestrians[v.hailer]
                assert q.hail == v.id and not q.bike and q.lead < 0
                if q.hail_state == 2:
                    assert q.v == 0.0
    assert "in" in events and "out" in events and stops, (events, stops)
    assert all(HAIL_BOARD - 2 * DT <= d <= TAXI_DWELL[1] + HAIL_LATE + 2 * DT for d in stops), stops
    assert all(v.pull == 0.0 or v.kerb_stop is not None or v.v > 0.0 for v in taxis)


def test_delivery_vehicles_unload_at_the_kerb_with_their_hazards_on_and_move_on(net, monkeypatch):
    """Trucks, kei trucks and one-box vans stop at the kerb mid-block like taxis, for DELIVERY_DWELL."""
    from doraware.simulation.traffic.model import DELIVERY_DWELL, DELIVERY_KINDS, TAXI_BEFORE, TAXI_FROM
    import doraware.simulation.traffic.model as tm
    monkeypatch.setattr(tm, "DELIVERY_STOP_P", 1.0)
    monkeypatch.setattr(tm, "TAXI_STOP_P", 0.0)
    m = TrafficModel(net, 60, 0, 2)
    vans = [v for v in m.vehicles if v.kind in DELIVERY_KINDS]
    assert vans
    standing: dict = {}
    stops = []
    for _ in range(int(300 / DT)):
        m.step(DT)
        for v in vans:
            if v.kerb_wait > 0.0:
                ln = net.lanes[v.lane]
                assert TAXI_FROM - 1.0 <= v.s <= ln.length - TAXI_BEFORE + 1.0
                assert v.v < 0.05 and v.indicator == 3
                standing[v.id] = standing.get(v.id, 0.0) + DT
            elif v.id in standing:
                stops.append(standing.pop(v.id))
        assert all(v.kerb_wait == 0.0 for v in m.vehicles if v.kind not in DELIVERY_KINDS)
    assert len(stops) >= 2, stops
    assert all(DELIVERY_DWELL[0] - 2 * DT <= d <= DELIVERY_DWELL[1] + 2 * DT for d in stops), stops


def test_pedestrians_wait_at_bus_stops_board_the_bus_and_get_off_at_another_stop():
    """At a bus standing at its stop, passengers who got on elsewhere get off first, then those
    waiting there get on, one every BOARD_STEP; aboard they are out of the world (no ground
    truth, their row under the ground). Those waiting stand still beside the walking line,
    facing the road, for BUS_PATIENCE at most."""
    import random as _random
    from doraware.simulation.traffic.model import BOARD_STEP, BUS_PATIENCE, HIDDEN_Z, Vehicle
    from doraware.worlds.plugins.town.furniture import _bus_stops
    from doraware.worlds.plugins.town.source import bus_stop_lanes
    p = TownParams.parse({"grid_x": [-90, 0, 90], "grid_y": [-90, 0, 90], "arterial_x": [1], "arterial_y": [],
                          "attribution": ["test"]})
    n = build_network(p)
    net = parse_network(to_json(n, build_layout(n).walkways_json(), bus_stop_lanes(n, _bus_stops(n))))
    m = TrafficModel(net, 0, 40, 0)
    assert len(m._bus_stops) >= 2
    m._companions.clear()                             # each on their own here (pairs: their own test)
    for q in m.pedestrians:
        q.lead = -1
    (lid, st), edge, _, (wx, wy, face) = m._bus_stops[0]
    a = m._stop_index[(lid, st)]
    waiting = m.pedestrians[:3]
    rider = m.pedestrians[3]
    for i, q in enumerate(waiting):                   # walking up to the stop
        q.bus_stop, q.edge, q.forward, q.waiting, q.bike, q.v_des = a, edge, True, False, False, 1.3
        q.s = m._stop_s(q) - 1.0 - 0.5 * i
    rider.aboard, rider.from_stop = 99, 1 - a
    bus = Vehicle(99, "bus", int(ObjectClass.BUS), 9.0, 2.3, 3.0, 0, lid, 4.6, 0.0, 1.0, _random.Random(0))
    bus.pose = net.lanes[lid].pose(bus.s)
    m.vehicles = [bus]
    events = []
    for _ in range(int(60 / DT)):
        before = {q.id: q.aboard for q in m.pedestrians}
        m.step(DT)
        for q in m.pedestrians:
            if before[q.id] != q.aboard:
                assert bus.at_stop == (lid, st) and bus.v < 0.05
                events.append((round(m.t, 2), q.id, "on" if q.aboard >= 0 else "off"))
            if q.at_bus_stop:
                assert q.v == 0.0 and q.stop_wait <= BUS_PATIENCE + DT and q.z == net.walkways.kerb
                if q.stop_wait >= 1.0:                     # aside at the spot, facing the road
                    assert abs(math.remainder(q.pose[2] - face, 2 * math.pi)) < 1e-6
                    assert math.hypot(q.pose[0] - wx, q.pose[1] - wy) < 1.6
        o = m.objects()
        assert set(o["object_id"].tolist()) == {0} | {1 + q.id for q in m.pedestrians if q.aboard < 0}
        rows = m.frame(False).pedestrians
        assert all((rows[q.id][4] == HIDDEN_Z) == (q.aboard >= 0) for q in m.pedestrians)
    kinds = [e[2] for e in events]
    assert kinds == ["off", "on", "on", "on"], events             # off first, then the three waiting
    assert all(b[0] - a_[0] >= BOARD_STEP - 1e-6 for a_, b in zip(events, events[1:]))
    assert events[0][1] == rider.id and all(q.aboard == 99 and q.from_stop == a for q in waiting)


def test_a_pedestrian_walks_into_a_building_stays_inside_and_comes_out_again():
    """At its door it turns off the walking line to the door, is inside (out of the world: no
    ground truth, its row under the ground) for INSIDE, comes out and walks back to the walking
    line and on. Doors are read from the walkways and kept only near a sidewalk."""
    from doraware.simulation.traffic.model import HIDDEN_Z, INSIDE
    n = _net()
    k = max((i for i, e in enumerate(n.walkways.edges) if e["kind"] == "sidewalk"),
            key=lambda i: n.walkways.edges[i]["s"][-1])
    e = n.walkways.edges[k]
    mid = e["points"][len(e["points"]) // 2]
    d = e["points"][-1] - e["points"][0]
    out = np.array([d[1], -d[0]]) / np.hypot(*d)                  # to the right of the edge
    door = mid + out * 4.0
    n.walkways.doors = [(float(door[0]), float(door[1]), float(-out[0]), float(-out[1])), (500.0, 500.0, 1.0, 0.0)]
    m = TrafficModel(n, 0, 20, 0)
    assert len(m._doors) == 1                                      # the far one is not near a sidewalk
    p = m.pedestrians[0]
    p.edge, p.forward, p.door, p.waiting, p.bike, p.v_des = k, True, 0, False, False, 1.2
    p.s = m._door_s(p) - 2.0
    phases, inside_for, front = [], 0.0, np.array(m._doors[0][2])
    for _ in range(int(150 / DT)):
        m.step(DT)
        if not phases or phases[-1] != p.indoor:
            phases.append(p.indoor)
        if p.indoor == 2:
            inside_for += DT
            assert np.hypot(*(np.array(p.pose[:2]) - front)) < 1e-6
        if p.indoor in (1, 3):                 # between the walking line (offset 1 m at most) and the door
            assert np.hypot(*(np.array(p.pose[:2]) - front)) <= 3.6 + 1.0 + 1e-6
        assert (p.id in m.objects()["object_id"].tolist()) == (p.indoor != 2)      # (no vehicles: id = p.id)
        assert (m.frame(False).pedestrians[p.id][4] == HIDDEN_Z) == (p.indoor == 2)
    assert phases[:5] == [0, 1, 2, 3, 0], phases
    assert INSIDE[0] - 2 * DT <= inside_for <= INSIDE[1] + 2 * DT
    assert p.door == -1 and p.v > 0.0


def test_a_vehicle_at_its_stop_line_waits_for_an_ego_finishing_a_turn_across_its_path(net):
    """The ego's motion is extrapolated along its turn (speed and yaw rate): a car sweeping
    round through the junction onto a connector is waited for at the stop line, where a
    straight extrapolation (its heading now) would miss it."""
    import random as _random
    from doraware.simulation.traffic.model import Vehicle
    m = TrafficModel(net, 0, 0, 0)
    ln = next(q for q in net.lanes if q.kind == "connector" and q.turn == "straight" and q.length > 15.0)
    k = len(ln.points) // 2
    px, py = ln.points[k]
    speed, rate, T = 3.0, 0.45, 3.0
    yaw = float(ln.heading[k]) + math.pi / 2                    # across the connector there
    x, y = float(px), float(py)
    for _ in range(int(T / 0.01)):                              # back along the arc to where it is now
        x, y = x - math.cos(yaw) * speed * 0.01, y - math.sin(yaw) * speed * 0.01
        yaw -= rate * 0.01
    v = Vehicle(0, "sedan", 1, 4.5, 1.76, 1.45, 0, ln.predecessors[0], 0.0, 0.0, 1.0, _random.Random(0))
    front, off = v.length / 2, v.length / 2 + 3.0              # its front 3 m before the line
    turning = Ego(x, y, yaw, 4.9, 1.9, speed, rate)
    straight = Ego(x, y, yaw, 4.9, 1.9, speed, 0.0)
    assert m._ego_crossing(v, ln, off, front, straight, m.t) is None
    ob = m._ego_crossing(v, ln, off, front, turning, m.t)
    assert ob is not None and abs(ob[0] - 2.5) < 1e-9 and ob[1] == 0.0


def test_a_vehicle_on_a_new_green_waits_for_a_stopped_ego_still_clearing_the_junction(net):
    """A stopped ego still in the junction from before this vehicle's green (clearing it) is
    assumed to move off on its steering's turn: the vehicle waits at the stop line if that
    crosses its path. A stopped ego that entered on this green (e.g. waiting to turn) is not."""
    import random as _random
    from doraware.simulation.traffic.model import EGO_RESTART, Vehicle
    m = TrafficModel(net, 0, 0, 0)
    ln = next(q for q in net.lanes if q.kind == "connector" and q.turn == "straight" and q.length > 15.0
              and q.predecessors and net.lanes[q.predecessors[0]].group)
    group = net.lanes[ln.predecessors[0]].group
    t = next(float(t) for t in np.arange(0.0, 300.0, 0.5) if net.signals.green_since(group, t) is not None)
    since = net.signals.green_since(group, t)
    k = len(ln.points) // 2
    px, py = ln.points[k]
    rate, T = 0.3, 1.5
    yaw = float(ln.heading[k]) + math.pi / 2
    x, y = float(px), float(py)
    for _ in range(int(T / 0.01)):                              # back along its restart arc
        x, y = x - math.cos(yaw) * EGO_RESTART * 0.01, y - math.sin(yaw) * EGO_RESTART * 0.01
        yaw -= rate * 0.01
    ego = Ego(x, y, yaw, 4.9, 1.9, 0.0, 0.0, rate / EGO_RESTART)
    v = Vehicle(0, "sedan", 1, 4.5, 1.76, 1.45, 0, ln.predecessors[0], 0.0, 0.0, 1.0, _random.Random(0))
    front, off = v.length / 2, v.length / 2 + 3.0
    m._track_ego(ego, since - 5.0)                              # in the junction before the green
    assert ln.junction in m._ego_entered
    ob = m._ego_crossing(v, ln, off, front, ego, t)
    assert ob is not None and abs(ob[0] - 2.5) < 1e-9
    m._track_ego(None, since)
    m._track_ego(ego, since + 0.1)                              # entered on this green
    assert m._ego_crossing(v, ln, off, front, ego, max(t, since + 0.5)) is None


def test_vehicles_overtake_a_standing_taxi_in_the_oncoming_lane_when_it_is_clear(long_net):
    """A car coming up behind a taxi standing at the kerb of a two-lane road stops with room to
    pull out (LC_ROOM), waits OVERTAKE_WAIT, passes it in the oncoming lane (clear) without
    touching it and comes back into its own lane ahead of it."""
    import random as _random
    from doraware.simulation.traffic.model import LC_ROOM, OVERTAKE_WAIT, TAXI_PULL, Vehicle
    net = long_net
    m = TrafficModel(net, 0, 0, 0)
    lid = next(k for k in sorted(m._opposite) if net.lanes[k].length > 70.0)
    ln = net.lanes[lid]
    taxi = Vehicle(1, "taxi", int(ObjectClass.CAR), 4.4, 1.70, 1.55, 0, lid, 26.0, 0.0, 1.0, _random.Random(1))
    taxi.kerb_stop, taxi.kerb_dwell, taxi.kerb_wait = 26.0, 120.0, 0.01
    taxi.pull = max(ln.width / 2 - TAXI_PULL - taxi.width / 2, 0.0)
    car = Vehicle(2, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, lid, 3.0, 5.0, 1.0, _random.Random(2))
    for v in (taxi, car):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [taxi, car]
    started, back, gap_at_stop, stopped = None, None, None, None
    for _ in range(int(60 / DT)):
        m.step(DT)
        if car.v < 1.0 and car.lane == lid and car.passing < 0 and started is None:   # (held up: below 1 m/s)
            stopped = stopped if stopped is not None else m.t
            if car.v < 0.05:
                gap_at_stop = taxi.s - taxi.length / 2 - (car.s + car.length / 2)
        if car.passing == taxi.id and started is None:
            started = m.t
            assert taxi.v < 0.05 and car.lane == lid and car.s < taxi.s and m.t - stopped >= OVERTAKE_WAIT - 1e-6
        if started is not None and car.passing < 0 and back is None:
            back = m.t
            assert car.lane != lid or car.s > taxi.s + taxi.length / 2 + car.length / 2   # ahead of it
        assert not _box_hits_quad(_box(car), _box(taxi).corners(), -0.05), "the car touches the taxi"
    assert gap_at_stop is not None and gap_at_stop >= LC_ROOM, gap_at_stop
    assert started is not None and back is not None, (started, back)
    assert car.over == 0.0


def _crossroads():
    """A main road (west to east, priority) crossing a minor road (south to north, a stop sign)."""
    def lane(i, pts, kind, succ, pred, **kw):
        return {"id": i, "points": pts, "width": 3.0, "speed_limit": 12.0, "kind": kind, "group": "",
                "turn": "straight" if kind == "connector" else "", "successors": succ, "predecessors": pred, **kw}
    d = {"drive_side": "left", "lanes": [
        lane(0, [[-80.0, 0.0], [-5.0, 0.0]], "road", [1], [], road=0),
        lane(1, [[-5.0, 0.0], [5.0, 0.0]], "connector", [2], [0], junction=0, priority=1),
        lane(2, [[5.0, 0.0], [120.0, 0.0]], "road", [], [1], road=1),
        lane(3, [[0.0, -80.0], [0.0, -5.0]], "road", [4], [], road=2, stop_sign=True),
        lane(4, [[0.0, -5.0], [0.0, 5.0]], "connector", [5], [3], junction=0),
        lane(5, [[0.0, 5.0], [0.0, 120.0]], "road", [], [4], road=3)],
        "conflicts": [{"a": 1, "b": 4, "a_s": [1.8, 8.2], "b_s": [1.8, 8.2], "merge": False}]}
    return parse_network(d)


def test_a_minor_road_stops_at_its_stop_sign_and_gives_way_to_the_priority_road():
    """At an unsignalised junction a vehicle on the minor road stands at its stop sign for
    STOP_HOLD, then waits for the one on the priority road (which does not wait for it) and
    goes on after it, the two never touching."""
    import random as _random
    from doraware.simulation.traffic.model import STOP_HOLD, Vehicle
    net = _crossroads()
    assert net.lanes[1].rank > net.lanes[4].rank and net.lanes[3].stop_sign
    m = TrafficModel(net, 0, 0, 0)
    minor = Vehicle(1, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, 3, 40.0, 8.0, 1.0, _random.Random(1))
    main = Vehicle(2, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, 0, 5.0, 11.0, 1.0, _random.Random(2))
    minor.route, main.route = [4, 5], [1, 2]
    for v in (minor, main):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [minor, main]
    stood, entered, main_through = 0.0, None, None
    for _ in range(int(40 / DT)):
        m.step(DT)
        if minor.lane == 3 and minor.v < 0.1 and net.lanes[3].length - minor.s - minor.length / 2 < 2.0:
            stood += DT
        if minor.lane == 4 and entered is None:
            entered = m.t
            assert stood >= STOP_HOLD - 2 * DT, stood                       # stood at the line first
        if main.lane == 2 and main_through is None:
            main_through = m.t
        assert not _box_hits_quad(_box(minor), _box(main).corners(), -0.05)
    assert main_through is not None and entered is not None and entered > main_through - 1.0, (entered, main_through)
    assert minor.lane == 5 and main.lane == 2


def test_a_minor_road_alone_stops_and_goes_on():
    """With nobody on the priority road: a stop at the sign, then on through the junction."""
    import random as _random
    from doraware.simulation.traffic.model import STOP_HOLD, Vehicle
    net = _crossroads()
    m = TrafficModel(net, 0, 0, 0)
    v = Vehicle(1, "kei", int(ObjectClass.CAR), 3.4, 1.48, 1.68, 0, 3, 30.0, 8.0, 1.0, _random.Random(1))
    v.route = [4, 5]
    v.pose = m._vehicle_pose(v)
    m.vehicles = [v]
    low, t_low = 1e9, None
    for _ in range(int(30 / DT)):
        m.step(DT)
        if v.lane == 3 and v.v < low:
            low, t_low = v.v, m.t
    assert low < 0.1 and v.lane == 5 and v.s > 10.0, (low, v.lane, v.s)
    assert STOP_HOLD > 0.0 and t_low is not None


def test_a_pedestrian_waits_for_a_car_body_over_the_sidewalk_edge_but_not_for_a_road_cyclist():
    """On a sidewalk, a vehicle's body within 0.6 m of the next 1.6 m stops the pedestrian (a city
    model's corners); a road cyclist riding by at the kerb does not."""
    import random as _random
    from types import SimpleNamespace
    from doraware.simulation.traffic.model import Vehicle
    net = _crossroads()
    m = TrafficModel(net, 0, 0, 0)
    car = Vehicle(1, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, 0, 40.0, 0.0, 1.0, _random.Random(1))
    bike = Vehicle(2, "bicycle", int(ObjectClass.BICYCLE), 1.8, 0.6, 1.7, 0, 2, 20.0, 4.0, 1.0, _random.Random(2))
    for v in (car, bike):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [car, bike]
    m.step(0.001)                                     # (caches the vehicles for the pedestrians)
    cx, cy, _ = car.pose
    near = SimpleNamespace(pose=(cx - 3.0, cy + 1.3, 0.0))          # walking towards the car's rear corner
    away = SimpleNamespace(pose=(cx - 3.0, cy + 3.0, 0.0))
    bx, by, _ = bike.pose
    by_bike = SimpleNamespace(pose=(bx - 1.5, by + 0.5, 0.0))
    assert m._car_over_edge(near) and not m._car_over_edge(away) and not m._car_over_edge(by_bike)


def test_some_people_walk_in_pairs_side_by_side_and_do_all_things_together(net):
    """GROUPS of the people on foot walk beside the one spawned before them (friends, a parent
    and a child): BESIDE_GAP on its left, at the slower one's pace, over the same crosswalks,
    and out of the world together (aboard, inside). The leaders keep room beside them."""
    from doraware.simulation.traffic.model import BESIDE_GAP, LEAD_OFFSET
    m = TrafficModel(net, 10, 120, 2)
    pairs = [(m.pedestrians[f.lead], f) for f in m.pedestrians if f.lead >= 0]
    assert 0.05 * 120 < len(pairs) < 0.3 * 120
    assert all(not q.bike and not f.bike and q.lead < 0 for q, f in pairs)
    assert len({q.id for q, _ in pairs}) == len(pairs)               # pairs, not groups of three
    assert all(LEAD_OFFSET[0] - 1e-9 <= q.offset <= LEAD_OFFSET[1] + 1e-9 for q, _ in pairs)
    crossed = set()
    for k in range(int(90 / DT)):
        m.step(DT)
        if k % 10:
            continue
        for q, f in pairs:
            x, y, yaw = q.pose
            yaw -= q.face                                             # (turned to the other one, talking)
            assert abs(f.pose[2] - (yaw - q.face)) < 1e-9
            assert f.hidden == q.hidden and f.edge == q.edge and f.v == q.v
            assert math.hypot(f.pose[0] - x + math.sin(yaw) * BESIDE_GAP,
                              f.pose[1] - y - math.cos(yaw) * BESIDE_GAP) < 1e-9
            if net.walkways.edges[q.edge]["kind"] == "crosswalk" and not q.waiting:
                crossed.add(q.id)
    assert crossed                                                    # crossing the street together
    spec = {d["id"]: d for d in m.agents().pedestrians}               # for the GUI (hand in hand)
    for q, f in pairs:
        assert spec[q.id]["beside"] == f.id and spec[q.id]["beside_left"]
        assert spec[f.id]["beside"] == q.id and not spec[f.id]["beside_left"]
    assert all("beside" not in d for d in spec.values() if d["id"] not in {x.id for pr in pairs for x in pr})


def _long_sidewalk(n):
    return max((i for i, e in enumerate(n.walkways.edges) if e["kind"] == "sidewalk"),
               key=lambda i: n.walkways.edges[i]["s"][-1])


def test_a_faster_pedestrian_steps_out_and_passes_a_slower_one_on_the_sidewalk(net):
    """Behind a slower one on the same side, a pedestrian (or a cyclist) steps over beside it
    (PASS_GAP, within PASS_SIDE, at a sidestep's pace) and passes, never walking into it."""
    from doraware.simulation.traffic.model import PASS_SIDE
    m = TrafficModel(net, 0, 2, 0)
    m._companions.clear()
    k = _long_sidewalk(net)
    slow, fast = m.pedestrians
    for q, s, v in ((slow, 6.0, 0.6), (fast, 3.0, 1.4)):
        q.edge, q.forward, q.s, q.v_des, q.offset, q.lead, q.bike = k, True, s, v, 0.5, -1, False
        q.waiting, q.pause_s, q.door, q.bus_stop = False, -1.0, -1, -1
    for _ in range(int(12 / DT)):
        m.step(DT)
        if slow.edge == fast.edge and slow.forward == fast.forward and abs(slow.s - fast.s) < 0.6:
            assert abs(slow.offset - fast.offset) > 0.45 - 1e-6
        assert PASS_SIDE[0] - 1e-9 <= fast.offset <= PASS_SIDE[1] + 1e-9
    assert fast.edge != k or fast.s > slow.s + 1.0                 # passed it


def test_people_stop_on_the_sidewalk_for_a_while_and_a_pair_turns_to_talk(net):
    """A pedestrian with a stop planned on its sidewalk stands there for its time, then walks on;
    a pair stopped faces each other (the leader turned left by TURN_RATE, the other one facing it)."""
    m = TrafficModel(net, 0, 2, 0)
    k = _long_sidewalk(net)
    q, f = m.pedestrians
    q.bike = f.bike = False
    q.edge, q.forward, q.s, q.v_des, q.offset, q.waiting = k, True, 2.0, 1.2, 0.3, False
    q.door, q.bus_stop, q.pause_s, q.pause_for = -1, -1, 6.0, 8.0
    f.lead, f.offset = q.id, q.offset + 0.6
    m._companions = {q.id: f}
    stood = 0.0
    for _ in range(int(16 / DT)):
        m.step(DT)
        if q.paused_at is not None:
            stood += DT
            assert q.v == 0.0 and f.v == 0.0 and abs(q.s - 6.0) < 0.1
            if m.t - q.paused_at > 1.1:
                assert abs(math.remainder(f.pose[2] - q.pose[2], 2 * math.pi)) > math.pi - 1e-6   # face to face
                d = np.array(f.pose[:2]) - np.array(q.pose[:2])
                assert abs(np.hypot(*d) - 0.6) < 1e-6 and np.dot(d, [math.cos(q.pose[2]), math.sin(q.pose[2])]) > 0.59
    assert 8.0 - 2 * DT <= stood <= 8.0 + 2 * DT
    assert q.pause_s == -1.0 and q.s > 7.0 and q.face == 0.0
    m._companions = {}                                           # alone: a look at the phone (activity 1)
    f.lead, q.pause_s, q.pause_for, q.paused_at = -1, q.s + 1.0, 5.0, None
    acts = set()
    for _ in range(int(4 / DT)):
        m.step(DT)
        acts.add(int(m.frame(False).pedestrians[q.id][5]))
    assert acts == {0, 1}
    rows = gf.traffic_poses(m.frame(False))["p"]
    assert all(len(r) == 6 for r in rows)


def test_drivers_differ_and_a_queue_at_a_light_moves_off_one_after_another(net):
    """Each driver has its own acceleration, headway and reaction time (buses and trucks
    accelerate less); a queue standing at a red light moves off on green one after another,
    each at least its reaction time after the one ahead of it."""
    import random as _random
    from doraware.simulation.traffic.model import (ACCEL, DRIVER_ACCEL, DRIVER_HEADWAY, HEAVY_ACCEL, MIN_GAP,
                                                   REACTION, Vehicle)
    m = TrafficModel(net, 40, 0, 3)
    for v in m.vehicles:
        heavy = HEAVY_ACCEL if v.cls in (int(ObjectClass.BUS), int(ObjectClass.TRUCK)) else 1.0
        assert ACCEL * DRIVER_ACCEL[0] * heavy - 1e-9 <= v.accel <= ACCEL * DRIVER_ACCEL[1] * heavy + 1e-9
        assert DRIVER_HEADWAY[0] <= v.headway <= DRIVER_HEADWAY[1] and REACTION[0] <= v.reaction <= REACTION[1]
    assert len({round(v.reaction, 6) for v in m.vehicles}) == len(m.vehicles)
    ln = max((q for q in net.road_lanes if q.group and not q.adjacent), key=lambda q: q.length)
    plan = net.signals.groups[ln.group]
    m.t = plan.yellow[1] - plan.offset + plan.cycle * 2 + 1.0         # red for this group
    assert net.signals.vehicle(ln.group, m.t) == RED
    queue = []
    for i in range(3):                                   # nose to tail at the stop line
        s = ln.length - 2.25 - 0.5 - i * (4.5 + MIN_GAP)
        v = Vehicle(i, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, ln.id, s, 0.0, 1.0, _random.Random(i),
                    accel=ACCEL, reaction=0.5 + 0.3 * i)
        v.pose = m._vehicle_pose(v)
        queue.append(v)
    m.vehicles, m.pedestrians, m._companions = queue, [], {}
    off, green = {}, None
    for _ in range(int(plan.cycle / DT)):
        m.step(DT)
        if green is None and net.signals.vehicle(ln.group, m.t) == GREEN:
            green = m.t
        for v in queue:
            if v.v > 0.3 and v.id not in off:          # (not creeping up to the stop line)
                off[v.id] = m.t
    assert green is not None and len(off) == 3 and off[0] - green >= 0.5 - 2 * DT
    assert off[1] - off[0] >= 0.8 - 2 * DT and off[2] - off[1] >= 1.1 - 2 * DT


def test_oncoming_far_turns_side_by_side_conflict_only_for_long_vehicles():
    """Two oncoming far turns of a junction, or two movements from or into lanes side by side, pass
    side by side (no conflict in the network); their centre lines closer than LONG_DIST make them
    conflict when a truck or bus takes one."""
    from doraware.simulation.traffic.model import LONG_DIST
    net = _net(arterial_y=[1])                                        # two arterials crossing at the centre
    m = TrafficModel(net, 0, 0, 0)
    pairs = [(a, c[0]) for a, cs in m._long_conflicts.items() for c in cs]
    assert pairs
    for a, b in pairs:
        la, lb = net.lanes[a], net.lanes[b]
        beside = (lb.predecessors[0] in net.lanes[la.predecessors[0]].adjacent or
                  lb.successors[0] in net.lanes[la.successors[0]].adjacent)
        assert (la.turn == lb.turn == "far" or beside) and la.junction == lb.junction
        assert la.predecessors != lb.predecessors
        assert b not in {c[0] for c in la.conflicts}
        d = np.linalg.norm(la.points[:, None, :] - lb.points[None, :, :], axis=2)
        assert d.min() < LONG_DIST


def test_a_pedestrian_crosses_a_quiet_street_mid_block_and_waits_while_a_car_comes(net):
    """Mid-block crossings run straight across a two-lane street, away from its junctions. A
    pedestrian walks to one, waits at the kerb while a vehicle could reach it before it is across,
    then hurries across on the road (z 0: the vehicles see it) and walks on along the other side;
    no vehicle comes near it."""
    import random as _random
    from doraware.simulation.traffic.model import JAYWALK_FROM, Vehicle
    m = TrafficModel(net, 0, 1, 0)
    assert m._jay
    k, crossings = next(iter(sorted(m._jay.items())))
    s0, k2, _ = crossings[0]
    p = m.pedestrians[0]
    p.edge, p.forward, p.s, p.bike, p.waiting, p.v_des = k, True, s0 - 3.0, False, False, 1.2
    p.door, p.bus_stop, p.pause_s, p.jay, p.jay_state = -1, -1, -1.0, 0, 1
    x, y, _ = m._ped_pose(p)
    lane = min(net.road_lanes, key=lambda ln: float(np.min(np.hypot(*(ln.points - [x, y]).T))))
    i = int(np.argmin(np.hypot(*(lane.points - [x, y]).T)))
    assert JAYWALK_FROM - 1.0 <= lane.s[i] <= lane.length - JAYWALK_FROM + 1.0
    car = Vehicle(0, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, lane.id, max(lane.s[i] - 45.0, 3.0), 8.0,
                  1.0, _random.Random(0))
    car.pose = m._vehicle_pose(car)
    m.vehicles = [car]
    states, on_road = [], False
    for _ in range(int(40 / DT)):
        m.step(DT)
        if not states or states[-1] != p.jay_state:
            states.append(p.jay_state)
        if p.jay_state == 3:
            assert car.s - car.length / 2 > lane.s[i] + 1.0 or car.lane != lane.id     # the car is past
            on_road = on_road or p.z == 0.0
        assert _box(car).distance(np.array([p.pose[:2]]))[0] > 0.25
    assert states[:4] == [1, 2, 3, 0], states
    assert on_road and p.edge == k2


def test_a_courier_takes_a_parcel_to_a_door_and_comes_back_to_the_standing_vehicle(monkeypatch):
    """Each delivery vehicle has a courier aboard (one of the people). At a kerb stop with a door
    within COURIER_REACH along the sidewalk beside it, the courier gets out, carries the parcel to
    the door (activity 3), is inside for a while, comes back to the kerb and gets in; the vehicle
    stands at the kerb all that time, then drives on."""
    import doraware.simulation.traffic.model as tm
    monkeypatch.setattr(tm, "DELIVERY_STOP_P", 1.0)
    n = _net()
    doors = []
    for e in n.walkways.edges:                                    # a door beside the middle of each sidewalk
        if e["kind"] != "sidewalk" or e["s"][-1] < 20.0:
            continue
        mid = e["points"][len(e["points"]) // 2]
        d = e["points"][-1] - e["points"][0]
        out = np.array([d[1], -d[0]]) / np.hypot(*d)
        door = mid + out * 3.0
        doors.append((float(door[0]), float(door[1]), float(-out[0]), float(-out[1])))
    n.walkways.doors = doors
    m = TrafficModel(n, 40, 60, 2)
    trucks = {v.id: v for v in m.vehicles if v.kind in tm.DELIVERY_KINDS}
    couriers = {p.courier: p for p in m.pedestrians if p.courier >= 0}
    assert trucks and set(couriers) == set(trucks)
    assert all(p.hidden and trucks[c].passenger == p.id for c, p in couriers.items())
    seen: dict = {c: [] for c in couriers}
    for _ in range(int(240 / DT)):
        m.step(DT)
        acts = m.frame(False).pedestrians[:, 5]
        for c, p in couriers.items():
            v = trucks[c]
            phase = ("aboard" if p.aboard == c else "inside" if p.indoor == 2 else
                     "to door" if acts[p.id] == 3 else "back" if p.hail == c else "out")
            if not seen[c] or seen[c][-1] != phase:
                seen[c].append(phase)
            if phase != "aboard" and p.courier == c:
                assert v.v < 0.05 and v.kerb_wait > 0.0               # its vehicle waits at the kerb
    cycles = [s for s in seen.values() if "inside" in s and s.index("to door") < s.index("inside")
              and "aboard" in s[s.index("inside"):]]
    assert cycles, seen


def test_a_vehicle_at_the_kerb_does_not_pull_out_while_one_passes_it(long_net):
    """A taxi whose dwell ends (e.g. its passenger got in early) while a car is out passing it
    stands until the car is back in its lane ahead of it; nothing overlaps."""
    import random as _random
    from doraware.simulation.traffic.model import TAXI_PULL, Vehicle
    net = long_net
    m = TrafficModel(net, 0, 0, 0)
    lid = next(k for k in sorted(m._opposite) if net.lanes[k].length > 70.0)
    ln = net.lanes[lid]
    taxi = Vehicle(1, "taxi", int(ObjectClass.CAR), 4.4, 1.70, 1.55, 0, lid, 26.0, 0.0, 1.0, _random.Random(1))
    taxi.kerb_stop, taxi.kerb_dwell, taxi.kerb_wait = 26.0, 120.0, 0.01
    taxi.pull = max(ln.width / 2 - TAXI_PULL - taxi.width / 2, 0.0)
    car = Vehicle(2, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, lid, 3.0, 5.0, 1.0, _random.Random(2))
    for v in (taxi, car):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [taxi, car]
    cut = False
    for _ in range(int(60 / DT)):
        m.step(DT)
        if car.passing == taxi.id and not cut:
            taxi.kerb_dwell, cut = taxi.kerb_wait, True              # its dwell is up now
        if car.passing == taxi.id:
            assert taxi.v < 0.05 and taxi.kerb_stop is not None
        assert not _box_hits_quad(_box(car), _box(taxi).corners(), -0.05)
    assert cut and car.passing < 0 and car.s > taxi.s or car.lane != lid


def test_in_rain_and_fog_the_drivers_take_more_care_and_people_hurry_in_the_rain(net):
    """The same traffic in rain: every driver's speeds and headway per WEATHER_CARE (wet roads),
    the people on foot (not the cyclists) a little faster; clear and cloudy: unchanged."""
    from doraware.simulation.traffic.model import WEATHER_CARE
    clear, rain, cloudy = (TrafficModel(net, 20, 30, 4, weather=w) for w in ("clear", "rain", "cloudy"))
    speed, headway, pace = WEATHER_CARE["rain"]
    for a, b, c in zip(clear.vehicles, rain.vehicles, cloudy.vehicles):
        assert b.v_factor == pytest.approx(a.v_factor * speed) and b.headway == pytest.approx(a.headway + headway)
        assert (c.v_factor, c.headway) == (a.v_factor, a.headway)
    for a, b in zip(clear.pedestrians, rain.pedestrians):
        assert b.v_des == pytest.approx(a.v_des * (1.0 if a.bike else pace))
    assert speed < 1.0 and headway > 0.0 and WEATHER_CARE["fog"][0] < 1.0


def test_one_passing_goes_back_in_behind_when_oncoming_traffic_comes_after_all(long_net):
    """Out in the oncoming lane but not yet level with the taxi it passes, a car whose oncoming
    traffic turns up close ahead (OVERTAKE_ABORT) goes back in behind the taxi and stops there; the
    oncoming car and it never overlap."""
    import random as _random
    from doraware.simulation.traffic.model import TAXI_PULL, Vehicle
    net = long_net
    m = TrafficModel(net, 0, 0, 0)
    lid = next(k for k in sorted(m._opposite) if net.lanes[k].length > 70.0)
    ln, opp = net.lanes[lid], net.lanes[m._opposite[lid]]
    taxi = Vehicle(1, "taxi", int(ObjectClass.CAR), 4.4, 1.70, 1.55, 0, lid, 26.0, 0.0, 1.0, _random.Random(1))
    taxi.kerb_stop, taxi.kerb_dwell, taxi.kerb_wait = 26.0, 120.0, 0.01
    taxi.pull = max(ln.width / 2 - TAXI_PULL - taxi.width / 2, 0.0)
    car = Vehicle(2, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, lid, 3.0, 5.0, 1.0, _random.Random(2))
    for v in (taxi, car):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [taxi, car]
    other = None
    aborted = False
    for _ in range(int(40 / DT)):
        m.step(DT)
        if car.passing == taxi.id and other is None and car.over > 0.5:   # out: an oncoming car turns up
            x, y, _ = car.pose
            s_opp = float(opp.s[int(np.argmin(np.hypot(*(opp.points - [x, y]).T)))])
            other = Vehicle(3, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, opp.id, max(s_opp - 25.0, 2.0),
                            4.0, 1.0, _random.Random(3))
            other.pose = m._vehicle_pose(other)
            m.vehicles.append(other)
        if other is not None and car.passing < 0 and car.over_goal == 0.0 and car.s < taxi.s:
            aborted = True
        for a, b in ((car, taxi), (car, other)):
            if b is not None:
                assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05), f"{a.id} and {b.id} overlap"
    assert other is not None and aborted


def test_cars_parked_at_the_kerb_keep_clear_of_the_ego_goal():
    """An autonomous drive's goal is never under (or just before) a car parked at the kerb: none
    within 30 m of it (TR-002 had its goal inside one: unreachable)."""
    net = _net(grid_x=[-130, 0, 130], grid_y=[-130, 0, 130])
    free = TrafficModel(net, 30, 40, 1, street_parked=6)
    spots = [v.pose[:2] for v in free.vehicles if v.parked]
    assert spots
    goal = spots[0]                                    # where one would park otherwise
    m = TrafficModel(net, 30, 40, 1, street_parked=6, goal=goal)
    parked = [v for v in m.vehicles if v.parked]
    assert parked and all(math.hypot(v.pose[0] - goal[0], v.pose[1] - goal[1]) >= 30.0 for v in parked)


def test_cars_parked_at_the_kerb_stand_for_good_and_the_traffic_passes_them():
    """Street parking: cars parked at the kerb of two-lane streets, one per lane, PARKED_FROM past
    its start and PARKED_ROOM before its end, PARKED_APART from each other, pulled over, never
    moving and with no lights; the traffic behind passes them in the oncoming lane, without
    overlapping anything; no mid-block crossing runs through one."""
    from doraware.simulation.traffic.model import PARKED_APART, PARKED_FROM, PARKED_ROOM, TAXI_PULL
    net = _net(grid_x=[-130, 0, 130], grid_y=[-130, 0, 130])         # long blocks: room to park
    m = TrafficModel(net, 30, 40, 1, street_parked=6)
    parked = [v for v in m.vehicles if v.parked]
    assert parked and len({v.lane for v in parked}) == len(parked)
    for v in parked:
        ln = net.lanes[v.lane]
        assert v.lane in m._opposite and PARKED_FROM <= v.s <= ln.length - PARKED_ROOM
        assert abs(v.pull - (ln.width / 2 - TAXI_PULL - v.width / 2)) < 1e-9
    for i, a in enumerate(parked):
        for b in parked[i + 1:]:
            assert math.hypot(a.pose[0] - b.pose[0], a.pose[1] - b.pose[1]) >= PARKED_APART
    for k, cs in m._jay.items():                       # crossings clear of them
        for s0, k2, s2 in cs:
            e, e2 = net.walkways.edges[k], net.walkways.edges[k2]
            a = np.array([np.interp(s0, e["s"], e["points"][:, i]) for i in (0, 1)])
            b = np.array([np.interp(s2, e2["s"], e2["points"][:, i]) for i in (0, 1)])
            pts = a + (b - a) * np.linspace(0.0, 1.0, 12)[:, None]
            assert all(_box(v).distance(pts).min() > 1.5 for v in parked)
    poses = {v.id: v.pose for v in parked}
    behind = {v.id: set() for v in parked}
    passed = set()
    for k in range(int(240 / DT)):
        m.step(DT)
        for p in parked:
            for w in m.vehicles:
                if w is p or w.lane != p.lane:
                    continue
                if w.s < p.s - p.length:
                    behind[p.id].add(w.id)
                elif w.s > p.s + p.length and w.id in behind[p.id]:
                    passed.add(p.id)
        if k % 5:
            continue
        rows = m.frame(False).vehicles
        vs = m.vehicles
        for p in parked:
            assert p.pose == poses[p.id] and p.v == 0.0 and rows[p.id][4] == 0.0
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                if abs(a.pose[0] - b.pose[0]) < 12 and abs(a.pose[1] - b.pose[1]) < 12:
                    assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05), f"vehicles {a.id}, {b.id} overlap"
            for q in m.pedestrians:
                if abs(a.pose[0] - q.pose[0]) < 8 and abs(a.pose[1] - q.pose[1]) < 8:
                    assert _box(a).distance(np.array([q.pose[:2]]))[0] > 0.25, f"vehicle {a.id} hits {q.id}"
    assert passed, behind


def _narrow_street():
    """A two-way street (west to east and back) narrowing in its middle (x 45-75: lane centres 2.2 m
    apart, else 3.5 m): buses (2.3 m wide) cannot meet there, cars can."""
    def lane(i, sign):
        xs = [0.0, 40.0, 45.0, 75.0, 80.0, 120.0]
        ys = [1.75, 1.75, 1.1, 1.1, 1.75, 1.75]
        pts = [[x, sign * y] for x, y in zip(xs, ys)]
        return {"id": i, "points": pts if sign < 0 else pts[::-1], "width": 2.2, "speed_limit": 8.0,
                "kind": "road", "group": "", "turn": "", "successors": [], "predecessors": [], "road": 0}
    return parse_network({"drive_side": "left", "lanes": [lane(0, -1.0), lane(1, 1.0)], "conflicts": []})


@pytest.mark.parametrize("kind,dims,meet", [("bus", (9.0, 2.3, 3.0), False), ("sedan", (4.5, 1.76, 1.45), True)])
def test_two_buses_do_not_meet_on_a_narrow_street_one_waits_cars_pass(kind, dims, meet):
    """The oncoming lanes of a narrow street are a pinch for two buses (their bodies would touch side
    by side): the one that reaches it later waits before it until the other is through, the two never
    touching; two cars pass each other without waiting."""
    import random as _random
    from doraware.simulation.traffic.model import Vehicle
    net = _narrow_street()
    m = TrafficModel(net, 0, 0, 0)
    z = dict(m._pinches[0])[1]
    assert (2, 2) in z and (0, 0) not in z and 30.0 < z[(2, 2)][0] < 45.0 and 75.0 < z[(2, 2)][1] < 90.0
    a = Vehicle(1, kind, int(ObjectClass.CAR), *dims, 0, 0, 10.0, 7.0, 1.0, _random.Random(1))
    b = Vehicle(2, kind, int(ObjectClass.CAR), *dims, 0, 1, 20.0, 7.0, 1.0, _random.Random(2))
    for v in (a, b):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [a, b]
    slowest = {1: 9.0, 2: 9.0}
    for _ in range(int(30 / DT)):
        m.step(DT)
        for v in (a, b):
            if v.s < net.lanes[v.lane].length - 15.0:
                slowest[v.id] = min(slowest[v.id], v.v)
        assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05)
    if meet:
        assert min(slowest.values()) > 5.0, slowest
    else:
        assert slowest[1] < 2.0 and slowest[2] > 5.0, slowest      # the later one (a: farther from it) held back
        assert a.s > 60.0 and b.s > 60.0                            # and both got through


def _mouth_junction():
    """Road 0 (from the west, a red light at its end x = -1.5) and a junction movement 2 (south to
    north) passing just beyond that stop line at x = -1.8: a car standing at the red light pokes into
    it."""
    def lane(i, ends, kind="road", succ=(), pred=(), group="", junction=-1):
        pts = np.linspace(ends[0], ends[1], 40).tolist()           # (points every metre or so)
        return {"id": i, "points": pts, "width": 3.0, "speed_limit": 8.0, "kind": kind, "group": group,
                "turn": "straight" if kind == "connector" else "", "successors": list(succ),
                "predecessors": list(pred), "road": i, "junction": junction}
    lanes = [lane(0, [[-60.0, 0.0], [-1.5, 0.0]], succ=[3], group="a"),
             lane(1, [[-1.8, -60.0], [-1.8, -8.0]], succ=[2]),
             lane(2, [[-1.8, -8.0], [-1.8, 8.0]], "connector", succ=[5], pred=[1], junction=0),
             lane(3, [[-1.5, 0.0], [20.0, 0.0]], "connector", succ=[4], pred=[0], junction=0),
             lane(4, [[20.0, 0.0], [60.0, 0.0]], pred=[3]),
             lane(5, [[-1.8, 8.0], [-1.8, 60.0]], pred=[2])]
    return parse_network({"drive_side": "left", "lanes": lanes,
                          "conflicts": [{"a": 2, "b": 3, "a_s": [5.0, 11.0], "b_s": [0.0, 3.0], "merge": False}],
                          "signals": [{"group": "a", "cycle": 200.0, "offset": 0.0, "green": [190.0, 200.0],
                                       "yellow": [200.0, 200.0], "walk": [0.0, 0.0], "flash": [0.0, 0.0]}]})


def test_a_movement_past_a_stop_line_waits_for_a_car_standing_at_it():
    """A junction's movement sweeping over the end of a road it does not come from is a pinch with
    that road (a mouth): a car coming to it while one stands at that red light waits at its own stop
    line (not in the junction), the two never touching."""
    import random as _random
    from doraware.simulation.traffic.model import Vehicle
    net = _mouth_junction()
    m = TrafficModel(net, 0, 0, 0)
    assert (0, 2) in m._mouths and (2, 0) in m._mouths
    dims = (4.5, 1.76, 1.45)
    a = Vehicle(1, "sedan", int(ObjectClass.CAR), *dims, 0, 0, 55.7, 0.0, 1.0, _random.Random(1))   # at its stop line
    b = Vehicle(2, "sedan", int(ObjectClass.CAR), *dims, 0, 1, 5.0, 7.0, 1.0, _random.Random(2))
    for v in (a, b):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [a, b]
    for _ in range(int(40 / DT)):
        m.step(DT)
        assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05)
    assert a.lane == 0 and a.v < 0.1                     # at its red light
    assert b.lane == 1 and b.v < 0.1 and b.s > 40.0      # held at its own stop line



def test_a_movement_past_a_stop_line_waits_for_a_car_about_to_stand_at_it():
    """The same mouth with the car on road 0 still coming to its red light (slowly, far in time): the
    one on lane 1 does not go into the junction where that car will stand in its way; it waits at its
    own stop line, the two never touching."""
    import random as _random
    from doraware.simulation.traffic.model import Vehicle
    net = _mouth_junction()
    m = TrafficModel(net, 0, 0, 0)
    dims = (4.5, 1.76, 1.45)
    a = Vehicle(1, "sedan", int(ObjectClass.CAR), *dims, 0, 0, 48.0, 1.0, 1.0, _random.Random(1))
    b = Vehicle(2, "sedan", int(ObjectClass.CAR), *dims, 0, 1, 30.0, 7.0, 1.0, _random.Random(2))
    for v in (a, b):
        v.pose = m._vehicle_pose(v)
    m.vehicles = [a, b]
    for _ in range(int(40 / DT)):
        m.step(DT)
        assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05)
        assert b.lane == 1                               # never into the junction
    assert a.lane == 0 and a.v < 0.1                     # at its red light
    assert b.v < 0.1 and b.s > 40.0                      # held at its own stop line

def _narrow_dead_end():
    """A two-way street from the west (lane 0 in, lane 2 out) narrowing at x = -15 (lane centres
    1.6 m apart: two cars cannot meet) to a dead end at x = 60 with a turning loop (lane 1) round to
    the lane out: whatever goes in comes back along the same narrow street."""
    def street(i, sign, succ=(), pred=()):
        xs = np.linspace(-60.0, 60.0, 121)                        # (points every metre)
        ys = np.interp(xs, [-60.0, -20.0, -15.0, 60.0], [1.75, 1.75, 0.8, 0.8])
        pts = [[float(x), sign * float(y)] for x, y in zip(xs, ys)]
        return {"id": i, "points": pts if sign < 0 else pts[::-1], "width": 2.2, "speed_limit": 8.0,
                "kind": "road", "group": "", "turn": "", "successors": list(succ), "predecessors": list(pred),
                "road": 0}
    a0, a1 = math.atan2(-0.8, -6.0), math.atan2(0.8, -6.0) + 2.0 * math.pi
    loop = [[66.0 + 6.05 * math.cos(a), 6.05 * math.sin(a)] for a in np.linspace(a0, a1, 80)]
    lanes = [street(0, -1.0, succ=[1]),
             {"id": 1, "points": loop, "width": 2.2, "speed_limit": 4.0, "kind": "connector", "group": "",
              "turn": "far", "successors": [2], "predecessors": [0], "road": 1, "junction": 0},
             street(2, 1.0, pred=[1])]
    return parse_network({"drive_side": "left", "lanes": lanes, "conflicts": []})


def test_a_narrow_dead_end_with_a_turning_loop_takes_one_vehicle_at_a_time():
    """A dead end's turning loop takes one vehicle at a time (its start and its end lie side by side);
    where the street to it is narrow, whatever goes in comes back along it, so the next one waits
    before the narrow part until the one ahead is out of it again: they never touch nor lock up."""
    import random as _random
    from doraware.simulation.traffic.model import Vehicle
    net = _narrow_dead_end()
    m = TrafficModel(net, 0, 0, 0)
    assert m._loops == {1} and m._loop_in == {0: 1}
    assert (0, 0) in dict(m._pinches[0])[2]                  # cars cannot meet in the narrow part
    dims = (4.5, 1.76, 1.45)
    cars = [Vehicle(i, "sedan", int(ObjectClass.CAR), *dims, 0, 0, s, 7.0, 1.0, _random.Random(i))
            for i, s in ((1, 38.0), (2, 25.0), (3, 12.0))]
    for v in cars:
        v.pose = m._vehicle_pose(v)
    m.vehicles = list(cars)
    out, waited = set(), set()
    for _ in range(int(150 / DT)):
        m.step(DT)
        for i, a in enumerate(m.vehicles):
            for b in m.vehicles[i + 1:]:
                assert not _box_hits_quad(_box(a), _box(b).corners(), -0.05), (a.id, a.lane, a.s, b.id, b.lane, b.s)
            if a.lane == 0 and a.v < 0.1 and a.s < 45.0:
                waited.add(a.id)
            if a.lane == 2 and a.s > 80.0:
                out.add(a.id)
        m.vehicles = [v for v in m.vehicles if v.id not in out]   # (off the end of the street)
    assert waited >= {2, 3}                                    # the later ones held before the narrow part
    assert out == {1, 2, 3}                                    # and all came back out of it


def test_traffic_leaves_an_ego_facing_it_in_its_lane_room_to_go_back_in(long_net):
    """An ego out in a lane against its traffic (passing one at the kerb): a car coming in that lane
    stops EGO_PASS_ROOM short of it, leaving it the way back into its own lane (TR-023: the oncoming
    queue stood in front of it, each waiting for the other)."""
    import random as _random
    from doraware.simulation.traffic.model import EGO_PASS_ROOM, Vehicle
    net = long_net
    m = TrafficModel(net, 0, 0, 0)
    lid = next(k for k in sorted(m._opposite) if net.lanes[k].length > 70.0)
    x, y, yaw = net.lanes[lid].pose(60.0)
    ego = Ego(x, y, yaw + math.pi, 4.9, 1.9, 0.0)                    # facing the lane's traffic
    car = Vehicle(2, "sedan", int(ObjectClass.CAR), 4.5, 1.76, 1.45, 0, lid, 3.0, 8.0, 1.0, _random.Random(2))
    car.pose = m._vehicle_pose(car)
    m.vehicles = [car]
    for _ in range(int(20 / DT)):
        m.step(DT, ego)
    assert car.v < 0.05 and car.lane == lid
    gap = 60.0 - ego.length / 2 - (car.s + car.length / 2)
    assert gap > EGO_PASS_ROOM - 1.0, gap
    ego_along = Ego(x, y, yaw, 4.9, 1.9, 0.0)                          # one going its way: the usual gap
    car.s, car.v = 3.0, 8.0
    car.pose = m._vehicle_pose(car)
    for _ in range(int(20 / DT)):
        m.step(DT, ego_along)
    assert 60.0 - ego.length / 2 - (car.s + car.length / 2) < 8.0


def test_people_walk_through_the_parking_lot_only_when_asked_and_mind_the_ego():
    # the walkways through the lot (along its aisles) are left alone by default (the people walk
    # as before: same states); with lot_walk some take them, at road level inside the lot, and
    # stop for an ego standing in an aisle
    n = _net()
    lot = [k for k, e in enumerate(n.walkways.edges) if e["kind"] == "lot"]
    assert lot
    base = TrafficModel(n, 0, 120, 3)
    for _ in range(int(60 / DT)):
        base.step(DT)
        assert all(p.edge not in lot for p in base.pedestrians)
    e = n.walkways.edges[lot[0]]
    k = len(e["points"]) // 2                                   # an ego standing across the aisle's middle
    x, y = e["points"][k]
    d = e["points"][k + 1] - e["points"][k]
    ego = Ego(float(x), float(y), math.atan2(d[1], d[0]) + math.pi / 2, 4.9, 1.9, 0.0)
    m = TrafficModel(n, 0, 120, 3, ego, lot_walk=0.6)
    assert sum(p.edge in lot for p in m.pedestrians) == round(16 * 0.6)       # some start in the lot
    seen = set()
    for _ in range(int(240 / DT)):
        m.step(DT, ego)
        for p in m.pedestrians:
            if p.edge in lot and not p.indoor:
                seen.add(p.id)
                ed = n.walkways.edges[p.edge]
                inside = all(not (a <= p.s <= b) for a, b in ed["raised"])
                if inside:
                    assert p.z == 0.0, "the lot is at road level"
            assert ego.distance(np.array([p.pose[:2]]))[0] > 0.25, f"pedestrian {p.id} walks into the ego"
    assert seen, "nobody walked through the lot"
