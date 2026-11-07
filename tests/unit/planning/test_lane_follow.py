"""Lane map / route interfaces, the road scenario source and the lane_follow trajectory planner."""
import math

import numpy as np
import pytest

from doraware.core.config import load_config
from doraware.evaluation.scenarios.road import RoadScenarios
from doraware.interfaces import (Header, LaneMap, ObjectClass, PerceivedObjects, PlanningStatus, Pose, Pose2D, Route,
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
    assert SRC.suite("all") == ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]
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


def _town_planner(turn: str = "straight", start_y: float = 5.375):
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
    c = lanes.centerline(lanes.index_of(route[0]))
    return lf, req, route[0], c[-1]


def test_town_lane_graph_converts_to_a_lane_map():
    from doraware.interfaces import LaneRelation
    lf, req, first, _ = _town_planner()
    lanes = req.lanes
    types = set(lanes.relation_type.tolist())
    assert {int(LaneRelation.SUCCESSOR), int(LaneRelation.LEFT_NEIGHBOR), int(LaneRelation.RIGHT_NEIGHBOR)} <= types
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
    lf, req, first, line = _town_planner("far", 2.125)          # the inner lane turns far
    vp = req.vehicle
    front = vp.wheel_base + vp.front_overhang
    x0 = float(line[0]) - front - 1.0                          # the front 1 m before the stop line
    lf.on_input("objects", _car(float(line[0]) + 30.0, -line[1], -8.0, 0.0, math.pi))   # inner oncoming lane
    tr = lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 3.0), to_ns(1.0))
    assert tr.longitudinal_velocity[-1] == 0.0
    ys = tr.y + np.sin(tr.yaw) * front                           # its front stays out of the oncoming lane
    assert np.all(ys - (-line[1]) > 0.9 + 0.4)
    lf, req, first, line = _town_planner("far", 2.125)
    lf.on_input("objects", _car(float(line[0]) + 120.0, -line[1], -8.0, 0.0, math.pi))   # far away
    assert lf.trajectory_at(_state(x0, line[1], 0.0, 1.0, 3.0), to_ns(1.0)).longitudinal_velocity[-1] > 1.0
