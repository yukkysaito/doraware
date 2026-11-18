"""The e2e trajectory planner: observations, the trajectory from policy positions, the knn baseline."""
import json
import math

import numpy as np
import pytest

from doraware.core.config import load_config
from doraware.interfaces import (Header, PlanningStatus, PointCloud, Pose, TrafficLights, Twist, Vector3, VehicleState,
                                 to_ns)
from doraware.planning.trajectory_planning.plugins.e2e.knn import FreeRate, KnnPolicy, features, keep_clear, progress
from doraware.planning.trajectory_planning.plugins.e2e.observation import Observation, route_ahead
from doraware.planning.trajectory_planning.plugins.e2e.planner import E2EPlanner, to_trajectory

CFG = load_config(overrides=["simulation.sensors.lidar.enabled=true"])
TIMING = CFG["timing"]


def _state(x, y, yaw, t, v=0.0):
    return VehicleState(header=Header(stamp=to_ns(t)), pose=Pose.from_xyyaw(x, y, yaw), twist=Twist(linear=Vector3(v, 0, 0)))


def test_trajectory_moves_through_the_positions_at_their_times_and_holds_the_last():
    pts = np.array([[1.0 * k, 0.0] for k in range(1, 11)])          # 2 m/s straight ahead, 0.5 s apart
    tr = to_trajectory(_state(5.0, 3.0, math.pi / 2, 1.0), pts, 0.5, to_ns(1.0), TIMING, 2.7)
    assert tr.start_time == to_ns(1.0) and len(tr) == int(round(TIMING["trajectory_horizon"] / tr.time_step)) + 1
    assert np.allclose(tr.longitudinal_velocity[1:-1], 2.0, atol=1e-6)
    assert np.allclose(tr.x, 5.0, atol=1e-9) and abs(tr.y[-1] - 13.0) < 1e-9     # north in the map: ego x
    assert np.allclose(tr.yaw, math.pi / 2) and np.allclose(tr.curvature, 0.0)
    standing = to_trajectory(_state(5.0, 3.0, 0.3, 1.0), np.zeros((10, 2)), 0.5, to_ns(1.0), TIMING, 2.7)
    assert np.all(standing.longitudinal_velocity == 0.0) and np.allclose(standing.yaw, 0.3)
    assert np.allclose(standing.x, 5.0) and np.allclose(standing.y, 3.0)


def test_a_stop_ahead_slows_down_smoothly_to_the_last_position():
    s = np.array([1.0, 1.9, 2.6, 3.1, 3.4, 3.5, 3.5, 3.5, 3.5, 3.5])
    tr = to_trajectory(_state(0.0, 0.0, 0.0, 0.0), np.stack([s, 0 * s], 1), 0.5, 0, TIMING, 2.7)
    assert tr.longitudinal_velocity[-1] == 0.0 and abs(tr.x[-1] - 3.5) < 1e-9
    assert np.all(np.diff(tr.x) >= -1e-12)                              # never backwards
    assert np.all(tr.longitudinal_velocity >= 0.0)


def test_a_route_point_beside_a_standing_vehicle_does_not_turn_it():
    # the route 0.1 m to the left, the policy standing on it (T2: the yaw swung by 80 degrees and the
    # curvature reached 150 1/m from 2 cm pieces, the controller steered fully and crept forward)
    beside = np.tile([[0.01, 0.1]], (10, 1))
    tr = to_trajectory(_state(0.0, 0.0, 0.4, 0.0), beside, 0.5, 0, TIMING, 2.7)
    assert np.all(tr.longitudinal_velocity == 0.0) and np.allclose(tr.yaw, 0.4) and np.allclose(tr.curvature, 0.0)
    # creeping along it: the heading comes from pieces of at least MIN_PIECE, the curvature stays drivable
    s = 0.06 * np.arange(1, 11)
    tr = to_trajectory(_state(0.0, 0.0, 0.0, 0.0), np.stack([s, np.full(10, 0.1)], 1), 0.5, 0, TIMING, 2.7)
    assert np.max(np.abs(tr.yaw)) < 0.5 and np.max(np.abs(tr.curvature)) < 5.0
    assert abs(tr.x[-1] - 0.6) < 1e-9 and abs(tr.y[-1] - 0.1) < 1e-9


def test_radar_detections_go_to_the_ego_frame_with_their_range_rate():
    from doraware.planning.trajectory_planning.plugins.e2e.observation import radar_to_ego
    d = radar_to_ego([10.0, 5.0], [0.0, math.pi / 2], [0.0, 0.0], [-3.0, 0.5], [3.6, 0.0, 0.5])
    assert d.shape == (2, 4) and d.dtype == np.float32
    assert np.allclose(d[0], [13.6, 0.0, 0.5, -3.0]) and np.allclose(d[1], [3.6, 5.0, 0.5, 0.5], atol=1e-6)


def _obs(speed=2.0, lidar=None, lights=(), goal=100.0, t=0.0):
    n = int(min(goal, 60.0)) + 1                      # the route ends at the goal
    route = np.stack([np.linspace(0.0, min(goal, 60.0), n), np.zeros(n)], 1)
    return Observation(t=t, speed=speed, steering=0.0, acceleration=0.0, route=route, goal=goal,
                       lights=np.asarray(lights, float).reshape(-1, 2), lidar=lidar)


def test_knn_features_see_returns_in_the_route_corridor_only():
    pts = np.array([[12.3, 0.5, 1.0],     # in the corridor
                    [6.0, 3.0, 1.0],      # beside it (a parked car, a pedestrian on the sidewalk)
                    [4.0, 0.0, 0.05],     # the road
                    [8.0, 0.0, 3.5]],     # above it (a signal arm)
                   np.float32)
    f = features(_obs(lidar=pts, lights=[[-2.0, 3], [20.0, 1], [25.0, 3]], goal=50.0))
    assert f[1] * 2.0 == pytest.approx(12.3) and f[2] == 0.0                # no history: rate 0
    assert f[3] * 2.0 == pytest.approx(25.0) and f[4] * 2.0 == 30.0
    assert f[5] * 2.0 == pytest.approx(20.0)                                  # the next stop line, any light


def test_the_free_distance_rate_tells_a_standing_obstacle_from_one_clearing_the_corridor():
    standing, clearing = FreeRate(), FreeRate()
    for k in range(8):                     # 10 Hz: the ego at 2 m/s towards a pedestrian / a car leaving
        r_stand = standing.update(0.1 * k, 20.0 - 0.2 * k)
        r_clear = clearing.update(0.1 * k, 5.0 + 0.8 * k)
    assert r_stand == pytest.approx(-2.0) and r_clear == pytest.approx(8.0)
    ego = FreeRate()                       # the ego speeding up from 0 towards a standing pedestrian:
    for k in range(6):                     # its speed comes from the free distance and the mean ego speed
        ego.update(0.1 * k, 5.0 - 2.0 * (0.1 * k) ** 2, 4.0 * 0.1 * k)       # 4 m/s^2: 2 t^2 travelled
    assert abs(ego.object_speed) < 1e-9
    assert standing.update(5.0, 10.0) == 0.0                           # after a gap: starts over


def test_a_long_wait_for_something_unseen_is_one_sample_not_hundreds():
    """Standing on with the same features (an expert yielding to what the features do not show,
    e.g. inside a junction): one sample for the wait, so it does not outvote the starts from rest
    (T2-T4 never moved off with 300 such samples of one run)."""
    empty = np.zeros((0, 3), np.float32)
    go = np.stack([np.arange(1, 11) * 0.3, np.zeros(10)], 1)
    stand = np.zeros((10, 2))
    samples = [(_obs(0.0, empty, t=0.1 * k), stand) for k in range(300)]           # the wait
    samples += [(_obs(0.0, empty, t=40.0 + 0.1 * k), go) for k in range(20)]        # moving off
    pol = KnnPolicy.train(samples)
    assert len(pol.X) == 21
    assert pol.predict(_obs(0.0, empty))[-1, 0] > 1.0


def test_knn_policy_imitates_its_samples_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(300):                   # an expert at 2.5 m/s that stops 2 m before what is in its corridor
        free = rng.uniform(3.0, 40.0)
        go = np.minimum(2.5 * 0.5 * np.arange(1, 11), max(free - 2.0 - 3.8, 0.0) if free < 15 else 99.0)
        samples.append((_obs(2.5, np.array([[free, 0.0, 1.0]], np.float32)), np.stack([go, 0 * go], 1)))
    pol = KnnPolicy.train(samples)
    far = pol.predict(_obs(2.5, np.array([[38.0, 0.0, 1.0]], np.float32)))
    near = KnnPolicy.train(samples).predict(_obs(2.5, np.array([[7.0, 0.0, 1.0]], np.float32)))
    assert far[-1, 0] > 10.0 and near[-1, 0] < 2.0 and np.allclose(near[:, 1], 0.0)
    pol.save(tmp_path / "m.npz")
    again = KnnPolicy.load(tmp_path / "m.npz").predict(_obs(2.5, np.array([[7.0, 0, 1.0]], np.float32)))
    assert np.allclose(again, near)
    assert progress(np.array([[1.0, 0.0], [2.0, 0.0]]), 4).tolist() == [1.0, 2.0, 2.0, 2.0]


class _Straight:
    step, needs = 0.5, {"lidar", "traffic_lights"}

    def __init__(self):
        self.seen = []

    def predict(self, obs):
        self.seen.append(obs)
        return np.stack([np.arange(1, 11) * 1.0, np.zeros(10)], 1)


def test_e2e_planner_observes_the_route_lights_and_lidar_and_drives_the_policy():
    from test_lane_follow import _town_planner      # same directory (pytest's rootdir-relative import)
    _, req, first, line = _town_planner()
    pol = _Straight()
    pl = E2EPlanner({"policy": "test", "model": None}, CFG, policy=pol)
    assert set(pl.inputs) == {"lidar_points", "traffic_lights"}
    st = _state(req.start.x, req.start.y, req.start.yaw, 1.0, 2.0)
    assert pl.plan(req, st, to_ns(1.0)).status == PlanningStatus.SUCCESS
    pl.on_input("traffic_lights", TrafficLights(header=Header(stamp=to_ns(1.0)), lane_id=np.array([first]),
                                                state=np.array([3], np.int8)))
    pl.on_input("lidar_points", PointCloud(header=Header(stamp=to_ns(1.0)), x=np.array([10.0], np.float32),
                                           y=np.zeros(1, np.float32), z=np.zeros(1, np.float32),
                                           ring=np.zeros(1, np.uint8), label=np.zeros(1, np.uint8)))
    tr = pl.trajectory_at(st, to_ns(1.0))
    obs = pol.seen[-1]
    assert obs.lidar[0].tolist() == pytest.approx([10.0 + 1.4, 0.0, 1.9])       # sensor -> ego frame (mount)
    assert obs.lights[0, 1] == 3 and obs.lights[0, 0] == pytest.approx(line[0] - req.start.x, abs=0.3)
    route, goal = route_ahead(pl.path, req.start.x, req.start.y, req.start.yaw)
    assert np.allclose(obs.route, route) and obs.goal == goal
    assert abs(tr.x[-1] - (req.start.x + 10.0)) < 1e-6           # the policy's positions (the route runs east)
    assert json.loads(json.dumps(obs.to_json()))["route"][0] == pytest.approx(route[0].tolist(), abs=1e-3)


def test_e2e_planner_refuses_a_policy_whose_sensor_is_off():
    cfg = load_config()
    with pytest.raises(ValueError, match="simulation.sensors.lidar.enabled"):
        E2EPlanner({"policy": "test", "model": None}, cfg, policy=_Straight())


def test_knn_policy_stops_at_its_own_goal_not_at_its_neighbours():
    samples = []
    for g in np.arange(2.0, 30.0, 0.37):   # an expert slowing down to stop exactly at each goal
        go = np.minimum(np.cumsum(np.full(10, 1.0)) * np.clip(g / 10.0, 0.2, 1.0), g)
        samples.append((_obs(min(2.5, g / 4.0), np.zeros((0, 3), np.float32), goal=g), np.stack([go, 0 * go], 1)))
    pol = KnnPolicy.train(samples, {"k": 4})
    for goal in (3.1, 5.55, 8.2):
        end = pol.predict(_obs(min(2.5, goal / 4.0), np.zeros((0, 3), np.float32), goal=goal))[-1, 0]
        assert end == pytest.approx(goal, abs=1e-6)


def test_the_knn_clamp_keeps_the_front_clear_of_a_return_in_the_vehicle_corridor():
    size = {"front": 3.8, "rear": 1.0, "width": 1.9, "wheel_base": 2.8}
    ped = _obs(2.5, np.array([[7.0, 0.5, 1.0]], np.float32))
    ped.vehicle = size
    assert np.allclose(keep_clear(ped, 7.0, 0.0), 7.0 - 3.8 - 1.0)              # standing
    lead = _obs(2.5, np.array([[12.0, 0.0, 1.0]], np.float32))
    lead.vehicle = size
    assert np.allclose(keep_clear(lead, 12.0, 2.5), 12.0 + 2.5 * 0.5 * np.arange(1, 11) - 4.8)   # moving on
    assert np.allclose(keep_clear(lead, 12.0, 0.6), 12.0 - 4.8)                # creeping: counts as standing
    beside = _obs(2.5, np.array([[7.0, 1.4, 1.0]], np.float32))               # outside the vehicle's corridor
    beside.vehicle = size
    assert np.all(np.isinf(keep_clear(beside, 7.0, 0.0)))
    mixed = _obs(2.5, np.array([[7.0, 0.5, 1.0], [5.0, 1.4, 1.0]], np.float32))
    mixed.vehicle = size                    # the rate belongs to another return (the wide corridor's at 5 m)
    assert np.allclose(keep_clear(mixed, 5.0, 3.0), 7.0 - 4.8)
    unknown = _obs(2.5, np.array([[7.0, 0.5, 1.0]], np.float32))               # no vehicle size: no clamp
    assert np.all(np.isinf(keep_clear(unknown, 7.0, 0.0)))


def _objects(*rows):
    """PerceivedObjects (map frame) from (x, y, yaw, length, width, vx, vy) rows."""
    from doraware.interfaces import PerceivedObjects
    a = np.array(rows, float).reshape(-1, 7)
    n = len(a)
    return PerceivedObjects(header=Header(stamp=to_ns(1.0)), object_id=np.arange(n, dtype=np.int64),
                            classification=np.ones(n, np.int8), x=a[:, 0], y=a[:, 1], z=np.full(n, 0.75),
                            yaw=a[:, 2], length=a[:, 3], width=a[:, 4], height=np.full(n, 1.5),
                            velocity_x=a[:, 5], velocity_y=a[:, 6])


def test_the_safety_guard_stops_short_of_an_object_ahead_and_leaves_the_rest_alone():
    """``safety_guard``: the policy's trajectory (8 m/s east) slowed to stand ``gap`` short of a
    car standing in the way (braking at most ``decel``), unchanged with nothing ahead, and a car
    closing from behind is not braked for."""
    from doraware.planning.trajectory_planning.plugins.e2e.guard import GuardParams, apply
    p = GuardParams()
    pts = np.array([[4.0 * k, 0.0] for k in range(1, 11)])                  # 8 m/s straight ahead
    tr = to_trajectory(_state(0.0, 0.0, 0.0, 1.0, 8.0), pts, 0.5, to_ns(1.0), TIMING, 2.7)
    L, W, ahead = 4.6, 1.8, 1.35                                             # its box: centre 1.35 m ahead of base_link
    same, hit = apply(tr, _objects(), L, W, ahead, p)
    assert hit is None and same is tr
    car = (25.0, 0.3, 0.0, 4.5, 1.8, 0.0, 0.0)                               # standing 25 m ahead
    out, hit = apply(tr, _objects(car), L, W, ahead, p)
    assert hit is not None and out.longitudinal_velocity[-1] == pytest.approx(0.0, abs=1e-6)
    front = out.x + math.cos(0.0) * (ahead + L / 2)
    assert front.max() <= 25.0 - 4.5 / 2 - p.margin - p.gap / 2              # stands short of it (with the gap)
    assert np.all(np.diff(out.longitudinal_velocity) >= -p.decel * out.time_step - 1e-6)
    assert np.allclose(out.y, 0.0) and np.all(np.diff(out.x) >= -1e-9)      # the same path, never backwards
    behind = (-8.0, 0.0, 0.0, 4.5, 1.8, 12.0, 0.0)                           # faster, from behind
    same, hit = apply(tr, _objects(behind), L, W, ahead, p)
    assert hit is None


def test_the_e2e_planner_with_the_guard_takes_the_objects():
    pl = E2EPlanner({"policy": "test", "model": None, "safety_guard": True}, CFG, policy=_Straight())
    assert set(pl.inputs) == {"lidar_points", "traffic_lights", "objects"} and pl.diagnostics() == {"guard_stops": 0}
    off = E2EPlanner({"policy": "test", "model": None}, CFG, policy=_Straight())
    assert "objects" not in off.inputs and off.diagnostics() == {}


def test_the_safety_guard_does_not_brake_for_an_object_beyond_the_goal():
    from doraware.planning.trajectory_planning.plugins.e2e.guard import GuardParams, apply
    pts = np.array([[4.0 * k, 0.0] for k in range(1, 11)])
    tr = to_trajectory(_state(0.0, 0.0, 0.0, 1.0, 8.0), pts, 0.5, to_ns(1.0), TIMING, 2.7)
    car = (25.0, 0.3, 0.0, 4.5, 1.8, 0.0, 0.0)
    _, hit = apply(tr, _objects(car), 4.6, 1.8, 1.35, GuardParams(), until=12.0)     # the goal 12 m on
    assert hit is None
