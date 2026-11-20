"""Lane map / route interfaces, the road scenario source and the lane_follow trajectory planner."""
import math

import numpy as np
import pytest

from doraware.core.config import load_config
from doraware.evaluation.scenarios.road import RoadScenarios
from doraware.interfaces import (Header, LaneMap, ObjectClass, TrafficLightState, PerceivedObjects, PlanningStatus, Pose, Pose2D, Route,
                                 VehicleState, codec, to_ns)
from doraware.planning.trajectory_planning.plugins.lane_follow.planner import LaneFollow
from doraware.planning.trajectory_planning.plugins.lane_follow.route import RouteError, route_centerline
from doraware.planning.trajectory_planning.registry import make_trajectory_planner
import doraware.simulation.plugins.godot.frame as gf

CFG = load_config()
ROAD = load_config(path="configs/road.yaml")
SRC = RoadScenarios()


def _state(x, y, yaw, t, v=0.0):
    from doraware.interfaces import Twist, Vector3
    return VehicleState(header=Header(stamp=to_ns(t)), pose=Pose.from_xyyaw(x, y, yaw),
                        twist=Twist(linear=Vector3(v, 0, 0)))


def test_lane_map_contract():
    b = SRC.build("R2", 42, CFG)
    lanes = b.request.lanes
    lanes.validate()
    assert len(lanes) == 3 and list(b.request.route.lane_ids) == [100, 101, 102]
    assert lanes.index_of(101) == 1 and lanes.centerline(1).shape[1] == 2
    back = codec.decode(codec.encode(b.request), type(b.request))
    assert codec.to_json_dict(back.lanes) == codec.to_json_dict(lanes)
    bad = LaneMap(lane_id=np.array([1]), speed_limit=np.array([3.0]), point_lane=np.array([5]), x=np.zeros(1),
                  y=np.zeros(1), left_x=np.zeros(1), left_y=np.zeros(1), right_x=np.zeros(1), right_y=np.zeros(1))
    with pytest.raises(ValueError, match="indices outside"):
        bad.validate()
    with pytest.raises(KeyError):
        lanes.index_of(7)


def test_route_centerline_is_exact_at_start_and_goal():
    b = SRC.build("R2", 42, CFG)
    r = b.request
    p = route_centerline(r.lanes, r.route, r.start, r.goal)
    assert (p.x[0], p.y[0]) == pytest.approx((r.start.x, r.start.y), abs=1e-9)
    assert (p.x[-1], p.y[-1]) == pytest.approx((r.goal.x, r.goal.y), abs=1e-9)
    assert p.yaw[-1] == pytest.approx(math.pi / 2, abs=1e-6)
    assert max(p.curvature) == pytest.approx(1 / 15.0, rel=0.05)           # the 15 m curve
    with pytest.raises(RouteError, match="empty route"):
        route_centerline(r.lanes, Route(), r.start, r.goal)
    with pytest.raises(RouteError, match="not on the route"):
        route_centerline(r.lanes, r.route, r.start, Pose2D(0.0, 30.0, 0.0))


def _obj(x, y, vx=0.0, cls=ObjectClass.PEDESTRIAN, size=(0.5, 0.5)):
    return PerceivedObjects(
        header=Header(), object_id=np.array([1]), classification=np.array([cls], np.int8),
        class_probability=np.ones(1), existence_probability=np.ones(1), x=np.array([x]), y=np.array([y]),
        z=np.array([0.85]), yaw=np.zeros(1), length=np.array([size[0]]), width=np.array([size[1]]),
        height=np.array([1.7]), velocity_x=np.array([vx]), velocity_y=np.zeros(1), yaw_rate=np.zeros(1))


def _planner():
    b = SRC.build("R1", 42, ROAD)
    lf = make_trajectory_planner(ROAD)
    assert isinstance(lf, LaneFollow)
    res = lf.plan(b.request, _state(3.0, 0.0, 0.0, 0.0), 0)
    assert res.status == PlanningStatus.SUCCESS and len(res.path) > 10
    return lf, b.request.vehicle


def test_lane_follow_drives_to_the_goal_and_stops_there():
    lf, _ = _planner()
    tr = lf.trajectory_at(_state(3.0, 0.0, 0.0, 0.0), 0)
    assert tr.longitudinal_velocity[0] == 0.0 and tr.longitudinal_velocity[-1] > 2.0     # accelerates
    assert np.all(np.diff(tr.longitudinal_velocity) <= 0.8 * tr.time_step + 1e-9)        # within max_acceleration
    near = lf.trajectory_at(_state(36.0, 0.0, 0.0, 30.0, 1.0), to_ns(30.0))
    assert near.longitudinal_velocity[-1] == 0.0 and near.x[-1] == pytest.approx(38.0, abs=2e-3)   # at the goal


def test_an_object_beyond_the_goal_stops_the_vehicle_only_if_its_front_would_reach_it():
    """Objects ahead of the route's end project onto its last point; measured along the
    route's end direction, one 10 m past where the front stands at the goal does not keep
    the vehicle short of the goal (TR-007 stopped 0.28 m short), one in the front's way does."""
    lf, vp = _planner()
    front = vp.wheel_base + vp.front_overhang
    lf.on_input("objects", _obj(38.0 + front + 2.0 + 10.0, 0.0))
    near = lf.trajectory_at(_state(36.0, 0.0, 0.0, 30.0, 1.0), to_ns(30.0))
    assert near.longitudinal_velocity[-1] == 0.0 and near.x[-1] == pytest.approx(38.0, abs=2e-3)
    lf, vp = _planner()
    lf.on_input("objects", _obj(38.0 + front + 1.0, 0.0))                  # in the front's way at the goal
    near = lf.trajectory_at(_state(36.0, 0.0, 0.0, 30.0, 1.0), to_ns(30.0))
    assert near.x[-1] < 38.0 - 0.5


def test_lane_follow_stops_before_an_object_and_continues_when_clear():
    lf, vp = _planner()
    lf.on_input("objects", _obj(20.0, 0.0))
    tr = lf.trajectory_at(_state(10.0, 0.0, 0.0, 5.0, 2.0), to_ns(5.0))
    assert tr.longitudinal_velocity[-1] == 0.0
    front = tr.x[-1] + vp.wheel_base + vp.front_overhang
    assert 20.0 - 0.25 - front == pytest.approx(2.0, abs=0.05)                             # stop_margin
    lf.on_input("objects", _obj(20.0, 6.0))                                                # it left the lane
    x_stop = float(tr.x[-1])
    lf.window = None
    assert lf.trajectory_at(_state(x_stop, 0.0, 0.0, 9.0), to_ns(9.0)).longitudinal_velocity.max() == 0.0
    assert lf.trajectory_at(_state(x_stop, 0.0, 0.0, 10.1), to_ns(10.1)).longitudinal_velocity.max() > 1.0


def test_an_object_far_behind_on_the_path_line_does_not_stop_the_vehicle():
    """One standing on the path's line far behind the vehicle (people walking the street behind it)
    projects onto the corridor search's first point: it is behind, not ahead (TR-010 stood for ever)."""
    lf, vp = _planner()
    lf.on_input("objects", _obj(-40.0, 0.3))
    lf.trajectory_at(_state(25.0, 0.0, 0.0, 5.0, 2.0), to_ns(5.0))
    s0 = float(lf.path.s[lf.i_now]) - 0.3              # (the plan's continued position: a little behind
    assert lf._corridor_objects(s0, 2.0) == []         # the search's first point, as in TR-010)


def test_lane_follow_follows_a_lead_vehicle():
    lf, vp = _planner()
    # the lead's rear is at the desired gap (stop_margin + time_gap * v = 3.8 m) ahead of our front
    lead_x = 10.0 + vp.wheel_base + vp.front_overhang + 3.8 + 2.25
    lf.on_input("objects", _obj(lead_x, 0.0, vx=1.2, cls=ObjectClass.CAR, size=(4.5, 1.8)))
    tr = lf.trajectory_at(_state(10.0, 0.0, 0.0, 5.0, 1.2), to_ns(5.0))
    assert tr.longitudinal_velocity.max() <= 1.2 + 0.02                                   # keeps the lead's speed
    assert tr.longitudinal_velocity[-1] == pytest.approx(1.2, abs=0.01)
    lf.window = None                                     # further away: it closes in faster, then matches
    lf.on_input("objects", _obj(lead_x + 6.0, 0.0, vx=1.2, cls=ObjectClass.CAR, size=(4.5, 1.8)))
    tr = lf.trajectory_at(_state(10.0, 0.0, 0.0, 5.05, 1.2), to_ns(5.05))
    v = tr.longitudinal_velocity
    assert v.max() > 1.5 and 1.2 - 0.01 <= v[-1] < v.max()           # closes in, then slows towards 1.2 m/s
    lf.on_input("objects", _obj(25.0, 0.0, vx=0.2, cls=ObjectClass.CAR, size=(4.5, 1.8)))   # too slow: a stop
    assert lf.trajectory_at(_state(10.0, 0.0, 0.0, 5.1, 1.2), to_ns(5.1)).longitudinal_velocity[-1] == 0.0


def test_a_vehicle_cutting_in_closer_than_the_standstill_margin_is_not_followed_but_stopped_for():
    """A moving vehicle whose rear is already within the stop margin of our front (TR-058: one
    merging into the same exit lane from a far turn) is not followed at its speed: the
    vehicle stops until it has pulled away."""
    lf, vp = _planner()
    front = vp.wheel_base + vp.front_overhang
    lf.on_input("objects", _obj(10.0 + front + 1.0 + 2.25, 0.0, vx=1.5, cls=ObjectClass.CAR, size=(4.5, 1.8)))
    tr = lf.trajectory_at(_state(10.0, 0.0, 0.0, 5.0, 1.2), to_ns(5.0))
    assert tr.longitudinal_velocity[-1] == 0.0 and tr.longitudinal_velocity.max() <= 1.2 + 1e-6


def test_lane_follow_rejects_requests_without_a_route():
    b = SRC.build("R1", 42, ROAD)
    b.request.route = Route()
    res = make_trajectory_planner(ROAD).plan(b.request, _state(3.0, 0.0, 0.0, 0.0), 0)
    assert res.status == PlanningStatus.INVALID_INPUT and "empty route" in res.message


def test_road_source_and_lane_polylines():
    assert SRC.suite("all") == ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"]
    r5 = SRC.build("R5", 42, CFG)                                            # from the Lanelet2 file
    assert sorted(r5.request.lanes.lane_id.tolist()) == [1001, 1002, 1003, 1004]
    with pytest.raises(ValueError):
        SRC.suite("random", 10)
    b = SRC.build("R4", 42, CFG)
    assert len(b.scene.actor_id) == 1 and b.scene.actor_class[0] == ObjectClass.CAR
    lanes = gf.lane_polylines(b.request.lanes, b.request.route.lane_ids)
    assert [l["route"] for l in lanes] == [True, False]
    assert lanes[0]["left"][0] == pytest.approx([0.0, -1.75])                # map y +1.75 -> Godot z -1.75


# ------------------------------------------------------------------ traffic lights
def _lights(lane_id, state):
    from doraware.interfaces import TrafficLights
    return TrafficLights(lane_id=np.array([lane_id], dtype=np.int64), state=np.array([state], dtype=np.int8))


def _town_planner(turn: str = "straight", start_y: float = 6.5):
    """lane_follow on a route through a signalised junction of a small generated town."""
    from doraware.evaluation.scenarios.town import plan_route
    from doraware.maps.plugins.traffic_lanes import lane_map_from_traffic
    from doraware.worlds.plugins.town.layout import build_layout
    from doraware.worlds.plugins.town.network import build_network, to_json
    from doraware.worlds.plugins.town.params import TownParams
    from doraware.interfaces import PlanningRequest
    p = TownParams.parse({"grid_x": [-120, 0, 120], "grid_y": [-120, 0, 120], "arterial_x": [], "arterial_y": [1],
                          "attribution": ["test"]})
    net = build_network(p)
    traffic = to_json(net, build_layout(net).walkways_json())
    lanes = lane_map_from_traffic(traffic)
    route, start, goal = plan_route(traffic, lanes, (-80.0, start_y), [turn])
    b = SRC.build("R1", 42, ROAD)
    req = PlanningRequest(request_id="t", start=start, goal=goal, map=b.request.map, vehicle=b.request.vehicle,
                          lanes=lanes, route=Route(lane_ids=np.asarray(route, dtype=np.int64)))
    lf = make_trajectory_planner(ROAD)
    assert lf.plan(req, _state(start.x, start.y, start.yaw, 0.0), 0).status == PlanningStatus.SUCCESS
    kinds = {int(ln["id"]): ln["kind"] for ln in traffic["lanes"]}
    first = next(a for a, b in zip(route, route[1:]) if kinds[b] == "connector")   # the lane ending at the stop line
    c = lanes.centerline(lanes.index_of(first))
    return lf, req, first, c[-1]


def test_town_lane_graph_converts_to_a_lane_map():
    from doraware.interfaces import LaneRelation
    lf, req, first, _ = _town_planner()
    lanes = req.lanes
    types = set(lanes.relation_type.tolist())
    assert {int(LaneRelation.SUCCESSOR), int(LaneRelation.LEFT_NEIGHBOR), int(LaneRelation.RIGHT_NEIGHBOR),
            int(LaneRelation.OPPOSITE)} <= types
    for f, t_, ty in zip(lanes.relation_from, lanes.relation_to, lanes.relation_type):
        if ty == int(LaneRelation.OPPOSITE):                                # the other way, beside it
            a, b = lanes.centerline(int(f)), lanes.centerline(int(t_))
            assert float(np.dot(a[-1] - a[0], b[-1] - b[0])) < 0.0
            assert np.min(np.hypot(*(b[:, None, :] - a[len(a) // 2]).T)) < 4.0
    i = lanes.index_of(first)
    left = np.stack([lanes.left_x, lanes.left_y], 1)[lanes.point_lane == i]
    c = lanes.centerline(i)
    assert np.allclose(np.hypot(*(left - c).T), 3.25 / 2, atol=1e-6)        # boundaries half a lane wide


def test_lane_follow_stops_at_a_red_light_and_goes_on_green():
    lf, req, first, line = _town_planner()
    vp = req.vehicle
    front = vp.wheel_base + vp.front_overhang
    x0 = float(line[0]) - front - 6.0                                      # within the 5 s horizon
    lf.on_input("traffic_lights", _lights(first, 3))                       # red
    tr = lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0))
    assert tr.longitudinal_velocity[-1] == 0.0
    assert float(line[0]) - (tr.x[-1] + front) == pytest.approx(0.5, abs=0.05)     # front 0.5 m before the line
    lf.on_input("traffic_lights", _lights(first, 1))                       # green
    lf.window, lf.hold_s = None, None
    assert lf.trajectory_at(_state(x0, line[1], 0.0, 2.0, 2.0), to_ns(2.0)).longitudinal_velocity[-1] > 2.0
    # yellow, far enough to stop: it stops, and keeps that decision while braking (no flip to "go"
    # when the last metres get short), through red, until green
    lf.on_input("traffic_lights", _lights(first, 2))
    lf.window = None
    assert lf.trajectory_at(_state(x0, line[1], 0.0, 3.0, 2.0), to_ns(3.0)).longitudinal_velocity[-1] == 0.0
    near = float(line[0]) - front - 1.9                                     # 1.9 m to the line at 2 m/s
    lf.window = None
    tr = lf.trajectory_at(_state(near, line[1], 0.0, 3.1, 2.0), to_ns(3.1))
    assert tr.longitudinal_velocity[-1] == 0.0 and tr.x[-1] + front <= float(line[0]) - 0.45
    lf.on_input("traffic_lights", _lights(first, 3))
    for t in (3.5, 4.5, 5.5):
        lf.window = None
        tr = lf.trajectory_at(_state(near + 1.0, line[1], 0.0, t, 0.3), to_ns(t))
        assert tr.longitudinal_velocity[-1] == 0.0 and tr.x[-1] + front <= float(line[0]) - 0.45
    # a fresh yellow when too close to stop comfortably: it goes, and passes the line on red
    lf.on_input("traffic_lights", _lights(first, 1))
    lf.trajectory_at(_state(x0, line[1], 0.0, 6.0, 2.0), to_ns(6.0))
    lf.window, lf.hold_s = None, None
    close = float(line[0]) - front - 1.0
    lf.on_input("traffic_lights", _lights(first, 2))
    assert lf.trajectory_at(_state(close, line[1], 0.0, 7.0, 2.5), to_ns(7.0)).longitudinal_velocity[-1] > 2.0
    lf.on_input("traffic_lights", _lights(first, 3))
    lf.window = None
    assert lf.trajectory_at(_state(close + 0.6, line[1], 0.0, 7.2, 2.5), to_ns(7.2)).longitudinal_velocity[-1] > 2.0


def test_lane_follow_queues_behind_a_vehicle_waiting_at_a_light_instead_of_passing():
    lf, req, first, line = _town_planner()
    x0 = float(line[0]) - 45.0
    # stopped 25 m before the line: queuing there at a red light; without one, room to pass and move back
    # before the junction (5 m before the line the way back would be in the junction: no passing at all)
    car = _obj(float(line[0]) - 25.0, line[1], cls=ObjectClass.CAR, size=(4.5, 1.8))
    lf.on_input("objects", car)
    lf.on_input("traffic_lights", _lights(first, 3))
    tr = lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0))
    assert lf.lane_changes == [] and np.allclose(tr.y, line[1], atol=1e-6)            # waits in its lane
    lf2, _, _, _ = _town_planner()                                                     # without lights: passes
    lf2.on_input("objects", car)
    lf2.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0))
    assert len(lf2.lane_changes) == 1


def test_lane_follow_does_not_change_lanes_in_front_of_a_faster_vehicle_behind():
    lf, req, first, line = _town_planner()
    x0 = float(line[0]) - 55.0                                           # 20 m into the route
    side = 3.25                                                          # the inner lane, beside on the right
    obs = PerceivedObjects(
        header=Header(), object_id=np.array([1, 2]), classification=np.array([1, 1], np.int8),
        class_probability=np.ones(2), existence_probability=np.ones(2),
        x=np.array([x0 + 24.0, x0 - 15.0]), y=np.array([line[1], line[1] - side]), z=np.full(2, 0.75),
        yaw=np.zeros(2), length=np.full(2, 4.5), width=np.full(2, 1.8), height=np.full(2, 1.5),
        velocity_x=np.array([0.0, 10.0]), velocity_y=np.zeros(2), yaw_rate=np.zeros(2))
    lf.on_input("objects", obs)
    lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0))
    assert lf.lane_changes == []                                       # a car at 10 m/s 15 m behind in that lane
    obs.velocity_x[1] = 2.0
    lf.trajectory_at(_state(x0, line[1], 0.0, 1.1, 2.0), to_ns(1.1))
    assert len(lf.lane_changes) == 1                                   # a slow one: room enough


def test_lane_follow_waits_to_move_back_while_a_faster_vehicle_comes_up_in_its_lane():
    """Passing a stopped car: about to move back into its lane with a car closing in from
    behind there (TR-014: moved back in front of one at 8 m/s), it stays beside until that
    lane is clear behind, then moves back."""
    lf, req, first, line = _town_planner()
    x0 = float(line[0]) - 60.0
    stopped = _obj(x0 + 20.0, line[1], cls=ObjectClass.CAR, size=(4.5, 1.8))
    lf.on_input("objects", stopped)
    lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0))
    assert len(lf.lane_changes) == 1
    lc = lf.lane_changes[-1]
    s_back = float(lc["s_back"])
    sb = s_back - 2.0                                                   # just before moving back
    bx, by, byaw, _ = lf.path.interp(np.array([sb]))
    side_y = float(by[0])
    assert abs(side_y - line[1]) > 2.0                                  # beside, in the other lane
    fast = PerceivedObjects(
        header=Header(), object_id=np.array([1, 2]), classification=np.array([1, 1], np.int8),
        class_probability=np.ones(2), existence_probability=np.ones(2),
        x=np.array([x0 + 20.0, float(bx[0]) - 9.0]), y=np.array([line[1], line[1]]), z=np.full(2, 0.75),
        yaw=np.zeros(2), length=np.full(2, 4.5), width=np.full(2, 1.8), height=np.full(2, 1.5),
        velocity_x=np.array([0.0, 8.0]), velocity_y=np.zeros(2), yaw_rate=np.zeros(2))
    lf.on_input("objects", fast)
    lf.trajectory_at(_state(float(bx[0]), side_y, float(byaw[0]), 9.0, 2.5), to_ns(9.0))
    assert float(lf.lane_changes[-1]["s_back"]) > s_back                # the return waits
    _, y_ret, _, _ = lf.path.interp(np.array([s_back + 2.0]))
    assert abs(float(y_ret[0]) - side_y) < 0.2                          # still beside there
    s_back = float(lf.lane_changes[-1]["s_back"])                       # it came level: still not back
    bx, by, byaw, _ = lf.path.interp(np.array([s_back - 2.0]))
    fast.x[1], fast.velocity_x[1] = float(bx[0]) - 0.5, 3.0
    lf.on_input("objects", fast)
    lf.trajectory_at(_state(float(bx[0]), float(by[0]), float(byaw[0]), 10.0, 2.5), to_ns(10.0))
    assert float(lf.lane_changes[-1]["s_back"]) > s_back
    # where the lane beside ends (a junction ahead) it cannot move back later: it waits instead
    s_back = float(lf.lane_changes[-1]["s_back"])
    for side in lf.neighbors:
        lf.neighbors[side][lf.base.s > s_back + 5.0] = np.inf
    bx, by, byaw, _ = lf.path.interp(np.array([s_back - 2.0]))
    fast.x[1] = float(bx[0]) - 0.5
    lf.on_input("objects", fast)
    lf.window = None
    tr = lf.trajectory_at(_state(float(bx[0]), float(by[0]), float(byaw[0]), 11.0, 1.0), to_ns(11.0))
    assert float(lf.lane_changes[-1]["s_back"]) == s_back and lf.return_stop == s_back
    assert tr.longitudinal_velocity[-1] == 0.0                         # stops before moving back
    fast.x[1] = float(bx[0]) + 40.0                                    # it has gone by
    lf.on_input("objects", fast)
    lf.trajectory_at(_state(float(bx[0]), float(by[0]), float(byaw[0]), 11.1, 0.0), to_ns(11.1))
    assert lf.return_stop is None


def _cars(xs, ys, vxs):
    n = len(xs)
    return PerceivedObjects(
        header=Header(), object_id=np.arange(1, n + 1), classification=np.ones(n, np.int8),
        class_probability=np.ones(n), existence_probability=np.ones(n), x=np.asarray(xs, float),
        y=np.asarray(ys, float), z=np.full(n, 0.75), yaw=np.where(np.asarray(vxs) < 0, math.pi, 0.0),
        length=np.full(n, 4.5), width=np.full(n, 1.8), height=np.full(n, 1.5), velocity_x=np.asarray(vxs, float),
        velocity_y=np.zeros(n), yaw_rate=np.zeros(n))


def test_lane_follow_passes_a_parked_car_through_the_oncoming_lane_when_it_is_clear():
    """A local street with one lane each way (OPPOSITE in the lane map): a car standing in
    the lane is passed through the oncoming lane once it has stood PARKED_TIME and no
    oncoming traffic reaches the pass before it ends; until then the vehicle waits where it
    can still move out (not 2 m behind it, where it could never pass)."""
    from doraware.interfaces import LaneRelation
    from doraware.planning.trajectory_planning.plugins.lane_follow import planner as P
    lf, req, first, line = _town_planner(start_y=-118.4)
    y, y_on = float(line[1]), float(line[1]) - 3.3                     # own lane, the oncoming lane (right)
    assert np.isfinite(lf.neighbors[LaneRelation.OPPOSITE]).any()
    x0 = float(req.start.x)
    parked = _cars([x0 + 35.0], [y], [0.0])
    lf.on_input("objects", parked)
    tr = lf.trajectory_at(_state(x0, y, 0.0, 1.0, 3.0), to_ns(1.0))
    assert lf.lane_changes == [] and lf.pass_wait is not None             # it has only just been seen standing
    vp = req.vehicle
    s_stop = float(np.interp(tr.x[-1], lf.base.x, lf.base.s))           # (its trajectory ends short of it)
    assert s_stop <= lf.pass_wait + 1e-3 < float(np.interp(x0 + 35.0 - 2.25, lf.base.x, lf.base.s)) - \
        vp.wheel_base - vp.front_overhang - 2.0 - 5.0                   # well short of the car's stop margin
    # stood long enough, but a car comes the other way: still waiting
    busy = _cars([x0 + 35.0, x0 + 60.0], [y, y_on], [0.0, -8.0])
    lf.on_input("objects", busy)
    lf.trajectory_at(_state(x0, y, 0.0, 1.0 + P.PARKED_TIME + 0.5, 0.0), to_ns(1.0 + P.PARKED_TIME + 0.5))
    assert lf.lane_changes == [] and lf.pass_wait is not None
    # it has gone by: out into the oncoming lane, past the car and back
    gone = _cars([x0 + 35.0, x0 - 60.0], [y, y_on], [0.0, -8.0])
    lf.on_input("objects", gone)
    lf.trajectory_at(_state(x0, y, 0.0, 1.0 + P.PARKED_TIME + 1.0, 0.0), to_ns(1.0 + P.PARKED_TIME + 1.0))
    assert len(lf.lane_changes) == 1 and lf.lane_changes[0]["side"] == "OPPOSITE" and lf.pass_wait is None
    _, py, _, _ = lf.path.interp(np.array([float(np.interp(x0 + 35.0, lf.base.x, lf.base.s))]))
    assert float(py[0]) == pytest.approx(y_on, abs=0.1)                     # beside it, in the oncoming lane


def test_lane_follow_does_not_pass_a_queue_at_a_junction_through_the_oncoming_lane():
    """Cars standing one behind the other up to the stop line: going back in after them would
    be in the junction, so they are not passed (and the vehicle does not hold back for it)."""
    from doraware.planning.trajectory_planning.plugins.lane_follow import planner as P
    lf, req, first, line = _town_planner(start_y=-118.4)
    y, x_line = float(line[1]), float(line[0])
    queue = _cars([x_line - 3.0, x_line - 9.5, x_line - 16.0], [y, y, y], [0.0, 0.0, 0.0])
    lf.on_input("objects", queue)
    x0 = x_line - 45.0
    lf.trajectory_at(_state(x0, y, 0.0, 1.0, 3.0), to_ns(1.0))
    lf.trajectory_at(_state(x0, y, 0.0, 2.0 + P.PARKED_TIME, 0.0), to_ns(2.0 + P.PARKED_TIME))
    assert lf.lane_changes == [] and lf.pass_wait is None


def test_lane_follow_does_not_pass_through_the_oncoming_lane_where_a_lane_beside_goes_its_way():
    """On the avenue (two lanes each way) a stopped car is passed through the lane beside,
    never through the oncoming one."""
    lf, req, first, line = _town_planner()
    assert all(lc["side"] != "OPPOSITE" for lc in lf.lane_changes)
    lf.on_input("objects", _cars([float(line[0]) - 25.0], [float(line[1])], [0.0]))
    lf.trajectory_at(_state(float(line[0]) - 45.0, float(line[1]), 0.0, 1.0, 2.0), to_ns(1.0))
    assert len(lf.lane_changes) == 1 and lf.lane_changes[0]["side"] != "OPPOSITE"


def test_a_turn_keeps_clear_of_people_its_front_swings_out_to():
    """In a turn the front corners sweep outside the rear axle's track: a person standing
    there or just past the turn while the vehicle still turns (TR-019: on the crosswalk at the
    end of a near turn) stops the vehicle; one beyond the swing, or as far on the inside, does not."""
    lf, req, first, line = _town_planner("near")
    path = lf.path
    k = int(np.argmax(np.abs(path.curvature)))                         # the middle of the turn
    vp = req.vehicle
    front = vp.wheel_base + vp.front_overhang
    swing = 0.5 * front * front * abs(float(path.curvature[k]))
    outer = -np.sign(path.curvature[k])                                # the outside of the turn
    nx, ny = -math.sin(path.yaw[k]), math.cos(path.yaw[k])
    i0 = max(int(np.searchsorted(path.s, path.s[k] - 12.0)), 0)

    def plan_with(lateral):
        lf2, _, _, _ = _town_planner("near")
        lf2.on_input("objects", _obj(path.x[k] + outer * nx * lateral, path.y[k] + outer * ny * lateral))
        return lf2.trajectory_at(_state(path.x[i0], path.y[i0], path.yaw[i0], 5.0, 1.5), to_ns(5.0))
    edge = vp.vehicle_width / 2 + 0.25 + 0.4                            # half width, the person, corridor margin
    assert swing > 0.3
    assert plan_with(edge + 0.6 * swing).longitudinal_velocity[-1] == 0.0
    assert plan_with(edge + min(swing, 1.2) + 0.5).longitudinal_velocity[-1] > 0.5
    assert plan_with(-(edge + 0.6 * swing)).longitudinal_velocity[-1] > 0.5   # the inside: no swing there
    # just past the turn, on the straight: the front still swings out while it finishes turning
    j = k + int(np.argmax(np.abs(path.curvature[k:]) < 1e-3)) + 4
    lf3, _, _, _ = _town_planner("near")
    nxj, nyj = -math.sin(path.yaw[j]), math.cos(path.yaw[j])
    lat = edge + 0.6 * swing
    lf3.on_input("objects", _obj(path.x[j] + outer * nxj * lat, path.y[j] + outer * nyj * lat))
    i1 = int(np.searchsorted(path.s, path.s[k] - 3.0))                # in the turn, the person within reach
    assert lf3.trajectory_at(_state(path.x[i1], path.y[i1], path.yaw[i1], 5.0, 1.5),
                             to_ns(5.0)).longitudinal_velocity[-1] == 0.0
    # well past the turn (the front past it too): no swing any more, as on any straight (TR-004 stood
    # for ever after a turn for a bus at its stop in the oncoming lane 13 m on)
    turn_end = float(path.s[k + int(np.argmax(np.abs(path.curvature[k:]) < 1e-3))])
    m = int(np.searchsorted(path.s, turn_end + front + 3.0))
    lf4, _, _, _ = _town_planner("near")
    nxm, nym = -math.sin(path.yaw[m]), math.cos(path.yaw[m])
    lf4.on_input("objects", _obj(path.x[m] + outer * nxm * lat, path.y[m] + outer * nym * lat))
    assert any(ob["k"] == 0 for ob in lf3._corridor_objects(float(path.s[i1]), 1.5))   # (the one just past: in it)
    lf4.trajectory_at(_state(path.x[i1], path.y[i1], path.yaw[i1], 5.0, 1.5), to_ns(5.0))
    assert lf4._corridor_objects(float(path.s[i1]), 1.5, reach=float(path.s[m]) + 5.0) == []


def _car(x, y, vx, vy, yaw):
    return PerceivedObjects(
        header=Header(), object_id=np.array([3]), classification=np.array([1], np.int8),
        class_probability=np.ones(1), existence_probability=np.ones(1), x=np.array([x]), y=np.array([y]),
        z=np.array([0.75]), yaw=np.array([yaw]), length=np.array([4.5]), width=np.array([1.8]),
        height=np.array([1.5]), velocity_x=np.array([vx]), velocity_y=np.array([vy]), yaw_rate=np.zeros(1))


def test_lane_follow_yields_to_traffic_crossing_its_path_but_not_to_oncoming_traffic_beside_it():
    lf, req, first, line = _town_planner()
    vp = req.vehicle
    front = vp.wheel_base + vp.front_overhang
    x0 = float(line[0]) - front + 9.0                         # the front 9 m past the stop line, in the junction
    lf.on_input("objects", _car(4.0, -20.0, 0.0, 8.0, math.pi / 2))   # crossing northwards through the junction
    tr = lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0))
    assert tr.longitudinal_velocity[-1] == 0.0
    assert tr.x[-1] + front < 4.0 - 2.0                        # stops short of where it crosses
    lf, req, first, line = _town_planner()
    lf.on_input("objects", _car(float(line[0]) + 30.0, line[1] - 3.25, -8.0, 0.0, math.pi))   # oncoming, beside
    assert lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0)).longitudinal_velocity[-1] > 2.0
    lf.on_input("objects", _car(4.0, -60.0, 0.0, 8.0, math.pi / 2))   # crossing, but far later than the ego
    lf.window = None
    assert lf.trajectory_at(_state(x0, line[1], 0.0, 1.1, 2.0), to_ns(1.1)).longitudinal_velocity[-1] > 2.0


def test_lane_follow_turning_across_oncoming_traffic_yields_to_it():
    # left-hand traffic: the far (right) turn crosses the oncoming lane; where the turn
    # starts the ego still heads nearly against the oncoming car, which must not make it
    # count as traffic along the path
    lf, req, first, line = _town_planner("far", 3.25)          # the inner lane turns far, from its pocket
    onc = -3.25                                                # the inner oncoming lane (beyond the median)
    vp = req.vehicle
    front = vp.wheel_base + vp.front_overhang
    x0 = float(line[0]) - front - 1.0                          # the front 1 m before the stop line
    lf.on_input("objects", _car(float(line[0]) + 30.0, onc, -8.0, 0.0, math.pi))   # inner oncoming lane
    tr = lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 3.0), to_ns(1.0))
    stops = lf._crossing_stops(lf.path.project_s(x0, float(line[1])), 3.0)
    assert stops and tr.longitudinal_velocity[-1] < 3.0         # it slows for a stop before the crossing
    ys = tr.y + np.sin(tr.yaw) * front                           # its front stays out of the oncoming lane
    assert np.all(ys - onc > 0.9 + 0.4)
    lf, req, first, line = _town_planner("far", 3.25)
    lf.on_input("objects", _car(float(line[0]) + 120.0, onc, -8.0, 0.0, math.pi))   # far away
    assert lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 3.0), to_ns(1.0)).longitudinal_velocity[-1] > 1.0



def test_lane_follow_stays_at_its_stop_point_for_crossing_traffic_once_it_crept_up_to_it():
    # crept slowly up to its stop point for a crossing car: it stays there (the stop is no
    # longer ahead of it); fast, it is past stopping and goes on
    lf, req, first, line = _town_planner()
    vp = req.vehicle
    front = vp.wheel_base + vp.front_overhang
    x0 = float(line[0]) - front + 9.0
    lf.on_input("objects", _car(4.0, -20.0, 0.0, 8.0, math.pi / 2))
    lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 2.0), to_ns(1.0))
    stop = min(s for s, _ in lf._crossing_stops(lf.path.project_s(x0, float(line[1])), 2.0))
    xs = x0 + stop - lf.path.project_s(x0, float(line[1])) + 0.2         # 0.2 m past it
    tr = lf.trajectory_at(_state(xs, line[1], 0.0, 1.1, 1.0), to_ns(1.1))
    s0 = lf.path.project_s(xs, float(line[1]))
    assert any(abs(s - s0) < 1e-6 for s, _ in lf._crossing_stops(s0, 1.0))
    assert tr.longitudinal_velocity[-1] == 0.0 and tr.x[-1] - xs < 0.5   # stops there, does not creep on
    assert lf._crossing_stops(s0, 3.0) == []
    xi = xs + 3.0                                              # already in its way: it goes on through
    lf.window = None
    lf.trajectory_at(_state(xi, line[1], 0.0, 1.2, 1.0), to_ns(1.2))
    assert lf._crossing_stops(lf.path.project_s(xi, float(line[1])), 1.0) == []


def test_lane_follow_does_not_yield_to_a_vehicle_following_it():
    # turning far, 6 m into the turn: a car close behind it may turn the same way (its
    # predicted lane runs through this vehicle), but it follows and yields
    lf, req, first, line = _town_planner("far", 3.25)
    vp = req.vehicle
    s_line = lf.path.project_s(float(line[0]), float(line[1]))
    x, y, yaw, _ = lf.path.interp(np.array([s_line + 6.0]))
    lf.trajectory_at(_state(float(x[0]), float(y[0]), float(yaw[0]), 1.0, 1.0), to_ns(1.0))
    s0 = lf.path.project_s(float(x[0]), float(y[0]))
    bx, by, byaw, _ = lf.path.interp(np.array([s_line + 6.0 - vp.rear_overhang - 2.0 - 2.25]))   # 2 m behind
    lf.on_input("objects", _car(float(bx[0]), float(by[0]), 3.0 * math.cos(byaw[0]), 3.0 * math.sin(byaw[0]),
                                float(byaw[0])))
    assert lf._crossing_stops(s0, 1.0) == []


def test_lane_follow_does_not_yield_to_a_vehicle_stopping_at_its_red_light():
    # turning far from its pocket; a car comes up the crossing street towards its stop line:
    # waited for on green, not on red (it can stop there comfortably, so it will not cross)
    def run(state):
        lf, req, first, line = _town_planner("far", 3.25)
        front = req.vehicle.wheel_base + req.vehicle.front_overhang
        c = req.lanes
        ends = [(i, c.centerline(i)) for i in range(len(c.lane_id))]
        i, cl = next((i, cl) for i, cl in ends if abs(cl[-1][0] + 1.65) < 0.1 and -30.0 < cl[-1][1] < -10.0
                     and cl[-1][1] > cl[0][1])                  # northbound, ending at its stop line
        lf.on_input("traffic_lights", _lights(int(c.lane_id[i]), state))
        lf.on_input("objects", _car(-1.65, float(cl[-1][1]) - 25.0 - 2.25, 0.0, 8.0, math.pi / 2))
        x0 = float(line[0]) - front - 1.0
        lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 3.0), to_ns(1.0))
        return lf._crossing_stops(lf.path.project_s(x0, float(line[1])), 3.0)    # stop points for crossings
    assert len(run(int(TrafficLightState.GREEN))) == 1
    assert run(int(TrafficLightState.RED)) == []


def test_lane_follow_yields_to_a_vehicle_clearing_the_junction_on_red():
    # green for this vehicle; a car of the crossing street stands with its front over its
    # stop line, its light red: it entered before the change (a far turner that waited for
    # the oncoming traffic) and clears the junction first, by any of its movements (the lane
    # map's successors of its lane). One standing before its line waits.
    def run(turn, sign, front_over):
        lf, req, first, line = _town_planner(turn)
        front = req.vehicle.wheel_base + req.vehicle.front_overhang
        c = req.lanes
        ends = [(i, c.centerline(i)) for i in range(len(c.lane_id))]
        i, cl = next((i, cl) for i, cl in ends if abs(cl[-1][0] + sign * 1.65) < 0.1
                     and 10.0 < sign * -cl[-1][1] < 30.0 and sign * (cl[-1][1] - cl[0][1]) > 0)  # ends at its line
        lf.on_input("traffic_lights", _lights(int(c.lane_id[i]), int(TrafficLightState.RED)))
        lf.on_input("objects", _car(-sign * 1.65, float(cl[-1][1]) + sign * (front_over - 2.25), 0.0, 0.0,
                                    sign * math.pi / 2))
        x0 = float(line[0]) - front - 1.0
        lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 3.0), to_ns(1.0))
        return lf._crossing_stops(lf.path.project_s(x0, float(line[1])), 3.0)    # stop points for crossings
    assert len(run("straight", 1, 1.5)) == 1                    # northbound, going straight across
    assert run("straight", 1, -2.0) == []


def test_lane_follow_predicts_a_turning_vehicle_along_its_lane():
    # a car moving on a far turn connector is predicted along it (where it will cross),
    # not straight on along its heading; one on a straight lane is left to the straight line
    from doraware.interfaces import LaneRelation
    lf, req, first, line = _town_planner("near")
    c = req.lanes
    ends = [(i, c.centerline(i)) for i in range(len(c.lane_id))]
    i, cl = next((i, cl) for i, cl in ends if abs(cl[-1][0] - 1.65) < 0.1 and 10.0 < cl[-1][1] < 30.0
                 and cl[-1][1] < cl[0][1])                      # southbound, ending at its stop line
    sel = (np.asarray(c.relation_from) == i) & (np.asarray(c.relation_type) == int(LaneRelation.SUCCESSOR))
    far = None
    for j in np.asarray(c.relation_to)[sel]:
        cc = c.centerline(int(j))
        d = np.diff(cc, axis=0)
        h = np.arctan2(d[:, 1], d[:, 0])
        if math.remainder(h[-1] - h[0], 2 * math.pi) < -0.5:
            far = cc                                            # the right (far) turn, clockwise
    assert far is not None
    m = len(far) // 2                                           # into the turn, past the split
    x, y = far[m]
    yaw = math.atan2(*(far[m + 1] - far[m])[::-1])
    lf.trajectory_at(_state(float(line[0]) - 10.0, line[1], 0.0, 1.0, 3.0), to_ns(1.0))
    sweeps, straight = lf._turning(float(x), float(y), yaw, 3.0, 4.5)
    assert sweeps and not straight
    pts = sweeps[0][0]
    off = np.abs(-math.sin(yaw) * (pts[:, 0] - x) + math.cos(yaw) * (pts[:, 1] - y))
    assert off.max() > 3.0                                      # it bends away from the heading line
    assert lf._turning(float(cl[0][0]), float(cl[0][1]) - 1.0, -math.pi / 2, 8.0, 4.5) == ([], True)
    # at the stop line the lane splits: it may turn or go straight on, so both are predicted
    yaw0 = math.atan2(*(far[1] - far[0])[::-1])
    sweeps, straight = lf._turning(float(far[0][0]), float(far[0][1]), yaw0, 3.0, 4.5)
    assert sweeps and straight


def test_lane_follow_counts_a_vehicle_standing_in_the_junction_on_red_as_clearing_it():
    # a car standing on a lane through the junction (a connector) whose entry light is red is
    # about to clear the junction (predicted along that lane); on green it is not
    from doraware.interfaces import LaneRelation
    lf, req, first, line = _town_planner()
    c = req.lanes
    ends = [(i, c.centerline(i)) for i in range(len(c.lane_id))]
    i, cl = next((i, cl) for i, cl in ends if abs(cl[-1][0] + 1.65) < 0.1 and -30.0 < cl[-1][1] < -10.0
                 and cl[-1][1] > cl[0][1])                      # northbound, ending at its stop line
    sel = (np.asarray(c.relation_from) == i) & (np.asarray(c.relation_type) == int(LaneRelation.SUCCESSOR))
    conn = c.centerline(int(np.asarray(c.relation_to)[sel][0]))
    x, y = conn[8]
    yaw = math.atan2(*(conn[9] - conn[8])[::-1])
    lf.trajectory_at(_state(float(line[0]) - 10.0, line[1], 0.0, 1.0, 3.0), to_ns(1.0))
    lf.on_input("traffic_lights", _lights(int(c.lane_id[i]), int(TrafficLightState.RED)))
    assert lf._clearing_inside(float(x), float(y), yaw, 4.5)
    lf.on_input("traffic_lights", _lights(int(c.lane_id[i]), int(TrafficLightState.GREEN)))
    assert lf._clearing_inside(float(x), float(y), yaw, 4.5) == []


def test_lane_follow_keeps_the_junction_clear():
    # green light; a car standing on the way through the junction: it waits at its stop line
    # instead of driving in and standing in the crossing traffic's way; one standing far enough
    # past the junction leaves room to clear it
    def furthest_front(car_x):
        lf, req, first, line = _town_planner()
        front = req.vehicle.wheel_base + req.vehicle.front_overhang
        lf.on_input("traffic_lights", _lights(first, int(TrafficLightState.GREEN)))
        lf.on_input("objects", _car(car_x, float(line[1]), 0.0, 0.0, 0.0))
        tr = lf.trajectory_at(_state(float(line[0]) - front - 10.0, line[1], 0.0, 1.0, 5.0), to_ns(1.0))
        return float(np.max(tr.x + np.cos(tr.yaw) * front)), float(line[0])
    reach, line_x = furthest_front(5.0)                         # in the junction
    assert reach <= line_x
    reach, line_x = furthest_front(60.0)                        # well past it
    assert reach > line_x + 1.0


def test_lane_follow_leaves_room_to_one_coming_the_other_way_in_its_lane():
    """A car facing it in its own lane (passing one parked on the other side): the vehicle stops
    ONCOMING_ROOM further back than behind a car going its way, so that one can go back into its lane
    (stopping close in front of it, each waited for the other: TR-023)."""
    from doraware.planning.trajectory_planning.plugins.lane_follow import planner as P
    lf, req, first, line = _town_planner(start_y=-118.4)
    y, x0 = float(line[1]), float(req.start.x)
    ahead = _cars([x0 + 18.0], [y], [0.0])
    facing = _cars([x0 + 18.0], [y], [-0.0])
    facing.yaw[0] = math.pi
    lf.on_input("objects", ahead)
    lf.trajectory_at(_state(x0, y, 0.0, 1.0, 0.0), to_ns(1.0))
    same = {round(s_, 6) for s_, _ in lf._blockers(0.0, 0.0, 1.0)}
    assert not lf._corridor_objects(0.0, 0.0)[0]["against"]
    lf.on_input("objects", facing)
    assert lf._corridor_objects(0.0, 0.0)[0]["against"]
    other = {round(s_, 6) for s_, _ in lf._blockers(0.0, 0.0, 1.0)}
    moved = same - other, other - same                                     # the car's stop point only
    assert len(moved[0]) == len(moved[1]) == 1
    assert next(iter(moved[0])) - next(iter(moved[1])) == pytest.approx(P.ONCOMING_ROOM, abs=1e-5)
