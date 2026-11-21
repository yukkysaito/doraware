"""Godot vehicle simulator driven through GodotSimulator (no Dora).

All checks are made in the map frame through godot_frame conversions.
"""
import math
import os
from pathlib import Path

import numpy as np
import pytest

from doraware.core.config import REPO_ROOT, load_config
from doraware.interfaces import (Gear, Pose2D, SimulationScene, TurnIndicator, VehicleParameters,
                                 VehicleSignalCommand)
import doraware.simulation.plugins.godot.frame as gf
from doraware.simulation.plugins.godot.client import GodotSimulator

pytestmark = pytest.mark.godot

CFG = load_config()
HZ = 100.0
DT = 1.0 / HZ
VP = VehicleParameters()
LOG_DIR = Path(os.environ.get("DORAWARE_TEST_LOG_DIR", REPO_ROOT / "results" / "test_logs"))


def actuator(**over):
    a = dict(CFG["vehicle"]["actuator"])
    a.update(over)
    return a


def scene(x=0.0, y=0.0, yaw=0.0, obstacles=()):
    obs = np.array(obstacles, dtype=float).reshape(-1, 5)
    return SimulationScene(
        map_xmin=-30, map_xmax=30, map_ymin=-30, map_ymax=30,
        obstacles_cx=obs[:, 0], obstacles_cy=obs[:, 1], obstacles_yaw=obs[:, 2],
        obstacles_length=obs[:, 3], obstacles_width=obs[:, 4], obstacle_height=1.5,
        initial_pose=Pose2D(x, y, yaw), goal_pose=Pose2D(x, y, yaw), vehicle=VP)


def make_sim(name, headless=True):
    return GodotSimulator(CFG["simulation"]["godot"], str(LOG_DIR / f"{name}.log"), physics_hz=HZ, headless=headless)


def assert_clean_log(name):
    """Godot keeps running after a GDScript error; the log is the only witness."""
    log = (LOG_DIR / f"{name}.log").read_text(errors="ignore")
    errors = [line for line in log.splitlines() if "SCRIPT ERROR" in line or line.startswith("ERROR:")]
    assert not errors, "\n".join(errors[:20])


@pytest.fixture(scope="module")
def sim():
    s = make_sim("test_godot_vehicle")
    yield s
    s.close()
    assert s.returncode == 0
    assert_clean_log("test_godot_vehicle")


def pose(state):
    return gf.state_pose_map(state)


def vstate(state):
    return gf.state_to_vehicle_state(state)


def run(sim, seconds, accel, steer=0.0, gear=Gear.NONE, n=2, emergency=False):
    out = []
    for _ in range(int(round(seconds * HZ / n))):
        out.append(sim.step(n, accel, steer, int(gear), emergency))
    return out


def speed_control(sim, seconds, v_ref, steer=0.0, gear=Gear.NONE, n=2):
    s, out = None, []
    v = 0.0
    for _ in range(int(round(seconds * HZ / n))):
        s = sim.step(n, 1.5 * (v_ref - v), steer, int(gear))
        v = vstate(s).twist.linear.x
        out.append(s)
    return out


# ------------------------------------------------------------------ basics
def test_reset_reports_initial_pose(sim):
    s = sim.reset(scene(2.0, -3.0, 0.4), actuator(), HZ, 0)
    assert s["step"] == 0 and s["time"] == 0.0
    assert pose(s) == pytest.approx((2.0, -3.0, 0.4), abs=1e-6)
    assert s["gear"] == int(Gear.PARK)


def test_park_holds_and_initial_gear_shift_takes_shift_time(sim):
    sim.reset(scene(), actuator(), HZ, 0)
    states = run(sim, 0.5, 1.5, n=1)             # PARK: accel request must not move the car
    assert abs(pose(states[-1])[0]) < 1e-6
    shift_steps = int(round(CFG["vehicle"]["actuator"]["gear_shift_time"] / DT))
    states = [sim.step(1, 0.0, 0.0, int(Gear.DRIVE)) for _ in range(shift_steps + 2)]
    gears = [s["gear"] for s in states]
    assert gears[shift_steps - 2] == int(Gear.PARK)
    assert gears[shift_steps - 1] == int(Gear.DRIVE)   # engaged after exactly gear_shift_time


def test_forward_accel_at_yaw0_moves_plus_x(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    s = run(sim, 2.0, 1.0)[-1]
    x, y, yaw = pose(s)
    assert x > 1.5 and abs(y) < 1e-4 and abs(yaw) < 1e-6
    assert vstate(s).twist.linear.x > 1.5
    assert vstate(s).acceleration.x == pytest.approx(1.0, abs=0.05)


def test_forward_at_yaw_90_moves_plus_y(sim):
    sim.reset(scene(yaw=math.pi / 2), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    x, y, yaw = pose(run(sim, 2.0, 1.0)[-1])
    assert y > 1.5 and abs(x) < 1e-4 and yaw == pytest.approx(math.pi / 2, abs=1e-6)


def test_left_steer_forward_turns_left(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    states = speed_control(sim, 4.0, 1.0, steer=0.3)
    x, y, yaw = pose(states[-1])
    assert yaw > 0.3 and y > 0.3 and x > 1.0
    assert vstate(states[-1]).twist.angular.z > 0
    assert states[-1]["steer"] == pytest.approx(0.3, abs=1e-6)


def test_right_steer_forward_turns_right(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    x, y, yaw = pose(speed_control(sim, 4.0, 1.0, steer=-0.3)[-1])
    assert yaw < -0.3 and y < -0.3


def test_reverse_gear_negative_accel_moves_backwards(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.REVERSE)
    s = run(sim, 2.0, -0.8)[-1]
    x, y, yaw = pose(s)
    assert x < -1.0 and abs(y) < 1e-4
    assert vstate(s).twist.linear.x < -1.0
    assert s["gear"] == int(Gear.REVERSE)


def test_reverse_with_left_steer_yaw_decreases(sim):
    # backing up with the wheels turned left: yaw decreases, the rear axle moves
    # back along a circle whose center is on the left (+y)
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.REVERSE)
    x, y, yaw = pose(speed_control(sim, 4.0, -1.0, steer=0.3)[-1])
    assert x < -1.0 and yaw < -0.3 and y > 0.3


# ------------------------------------------------------------------ kinematics
def _fit_circle(xy):
    x, y = xy[:, 0], xy[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    c = np.linalg.lstsq(a, b, rcond=None)[0]
    cx, cy = c[0] / 2, c[1] / 2
    return cx, cy, math.sqrt(c[2] + cx * cx + cy * cy)


@pytest.mark.parametrize("steer_sign", [1.0, -1.0])
def test_full_lock_circle_radius_matches_kinematics(sim, steer_sign):
    delta = steer_sign * VP.max_steer_angle
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    speed_control(sim, 6.0, 0.5, steer=delta)       # settle
    pts = np.array([pose(s)[:2] for s in speed_control(sim, 30.0, 0.5, steer=delta)])
    _, _, r = _fit_circle(pts)
    r_kin = VP.wheel_base / math.tan(VP.max_steer_angle)
    assert r == pytest.approx(r_kin, rel=0.02)


# ------------------------------------------------------------------ actuators
def test_steering_step_response_dead_time_and_lag(sim):
    td, tau, cmd = 0.1, 0.2, 0.1
    sim.reset(scene(), actuator(steering_dead_time=td, steering_time_constant=tau,
                                steering_rate_limit=100.0), HZ, 0)
    nd = int(round(td / DT))
    alpha = 1.0 - math.exp(-DT / tau)
    for k in range(1, 80):
        s = sim.step(1, 0.0, cmd, int(Gear.NONE))
        expected = 0.0 if k <= nd else cmd * (1.0 - (1.0 - alpha) ** (k - nd))
        assert s["steer"] == pytest.approx(expected, abs=1e-12), k
        if k == nd + int(round(tau / DT)):   # 63 % of the step at dead time + time constant
            assert s["steer"] == pytest.approx(cmd * (1 - math.exp(-1)), rel=1e-9)


def test_steering_rate_and_angle_limit(sim):
    sim.reset(scene(), actuator(steering_time_constant=0.0, steering_rate_limit=0.5,
                                steering_angle_limit=0.4), HZ, 0)
    s = sim.step(10, 0.0, 1.0, int(Gear.NONE))
    assert s["steer"] == pytest.approx(0.05, abs=1e-12)
    s = sim.step(100, 0.0, 1.0, int(Gear.NONE))
    assert s["steer"] == pytest.approx(0.4, abs=1e-12)


def test_acceleration_step_response_dead_time_and_lag(sim):
    td, tau, cmd = 0.05, 0.1, 0.5
    sim.reset(scene(), actuator(acceleration_dead_time=td, acceleration_time_constant=tau,
                                jerk_limit=1000.0), HZ, 0, initial_gear=Gear.DRIVE)
    nd = int(round(td / DT))
    alpha = 1.0 - math.exp(-DT / tau)
    for k in range(1, 60):
        s = sim.step(1, cmd, 0.0, int(Gear.NONE))
        expected = 0.0 if k <= nd else cmd * (1.0 - (1.0 - alpha) ** (k - nd))
        assert s["accel_actual"] == pytest.approx(expected, abs=1e-12), k
    # the vehicle follows the actuator output
    assert vstate(s).acceleration.x == pytest.approx(s["accel_actual"], abs=0.02)


def test_jerk_and_acceleration_limits(sim):
    sim.reset(scene(), actuator(acceleration_time_constant=0.0, jerk_limit=2.0,
                                acceleration_limit=1.0), HZ, 0, initial_gear=Gear.DRIVE)
    s = sim.step(10, 5.0, 0.0, int(Gear.NONE))
    assert s["accel_actual"] == pytest.approx(0.2, abs=1e-12)    # jerk 2 m/s^3 * 0.1 s
    s = sim.step(100, 5.0, 0.0, int(Gear.NONE))
    assert s["accel_actual"] == pytest.approx(1.0, abs=1e-12)    # acceleration_limit


# ------------------------------------------------------------------ brake / gear
def test_braking_stops_and_holds_never_reverses(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    speed_control(sim, 3.0, 1.0)
    states = run(sim, 4.0, -2.0, n=1)
    v = np.array([vstate(s).twist.linear.x for s in states])
    x = np.array([pose(s)[0] for s in states])
    assert v.min() >= -1e-6
    assert abs(v[-1]) < 1e-6
    assert np.all(np.diff(x) >= -1e-6)
    # standing still with a braking request: no motion at all
    x_stop = x[-1]
    states = run(sim, 2.0, -3.0, n=2)
    assert abs(pose(states[-1])[0] - x_stop) < 1e-5


def test_brake_request_against_gear_at_standstill_does_not_push(sim):
    for gear, accel in [(Gear.DRIVE, -1.5), (Gear.REVERSE, +1.5)]:
        sim.reset(scene(), actuator(), HZ, 0, initial_gear=gear)
        s = run(sim, 2.0, accel)[-1]
        assert abs(pose(s)[0]) < 1e-6 and abs(vstate(s).twist.linear.x) < 1e-6


def test_reverse_brake_while_moving_backwards(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.REVERSE)
    speed_control(sim, 3.0, -1.0)
    v = np.array([vstate(s).twist.linear.x for s in run(sim, 3.0, +2.0, n=1)])
    assert v.max() <= 1e-6 and abs(v[-1]) < 1e-6


def test_emergency_brake(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    speed_control(sim, 4.0, 1.5)
    states = run(sim, 3.0, 1.0, emergency=True, n=1)
    v = np.array([vstate(s).twist.linear.x for s in states])
    assert v.min() >= -1e-6 and abs(v[-1]) < 1e-6
    assert min(s["accel_actual"] for s in states) == pytest.approx(-CFG["vehicle"]["actuator"]["deceleration_limit"])


def test_gear_change_refused_while_moving(sim):
    sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)
    speed_control(sim, 3.0, 1.0)
    states = [sim.step(2, 0.0, 0.0, int(Gear.REVERSE)) for _ in range(50)]
    assert all(s["gear"] == int(Gear.DRIVE) for s in states)
    assert states[-1]["gear_refusals"] > 0
    assert vstate(states[-1]).twist.linear.x > 0.5          # still rolling forward
    # stop, then the same request is executed
    run(sim, 3.0, -2.0)
    states = [sim.step(2, 0.0, 0.0, int(Gear.REVERSE)) for _ in range(30)]
    assert states[-1]["gear"] == int(Gear.REVERSE)


# ------------------------------------------------------------------ collisions
def test_collision_with_box_is_reported(sim):
    # 1 m x 3 m box centered 8 m ahead
    s0 = sim.reset(scene(obstacles=[(8.0, 0.0, 0.0, 1.0, 3.0)]), actuator(), HZ, 0,
                   initial_gear=Gear.DRIVE)
    assert s0["contacts"] == 0
    states = speed_control(sim, 10.0, 1.5)
    assert states[-1]["contacts"] >= 1
    assert states[-1]["contact_names"] == ["obstacle_0"]
    # the front bumper stopped at the box face (7.5 m) and did not pass through
    x = pose(states[-1])[0]
    assert x + VP.wheel_base + VP.front_overhang == pytest.approx(7.5, abs=0.1)


def test_world_walls_are_static_obstacles_and_reset_cleanly(sim):
    # a world with one 4 m x 6 m building footprint whose wall is 8 m ahead (map frame -> Godot)
    fp = [[8.0, -3.0], [12.0, -3.0], [12.0, 3.0], [8.0, 3.0]]
    world = {"name": "test", "title": "test", "layers": [], "attribution": ["test"],
             "walls": [{"points": gf.map_to_godot_polyline(fp), "bottom": [-1.0] * 4, "top": [3.0] * 4,
                        "closed": True}]}
    req = gf.reset_request(scene(), actuator(), HZ, 0, Gear.DRIVE, world=world)
    s0 = sim.request(req)
    assert s0["contacts"] == 0
    s = s0
    for _ in range(500):
        s = sim.step(2, 1.0 if vstate(s).twist.linear.x < 1.5 else 0.0, 0.0, int(Gear.DRIVE))
    assert s["contacts"] >= 1 and s["contact_names"] == ["building"]
    x = pose(s)[0]
    assert x + VP.wheel_base + VP.front_overhang == pytest.approx(8.0, abs=0.1)   # stopped at the wall
    s = sim.reset(scene(), actuator(), HZ, 0, initial_gear=Gear.DRIVE)          # no world: no walls
    for _ in range(500):
        s = sim.step(2, 1.0 if vstate(s).twist.linear.x < 1.5 else 0.0, 0.0, int(Gear.DRIVE))
    assert s["contacts"] == 0 and pose(s)[0] > 12.0


def _ramp(x):
    """Test ground: level to x = 10 m, then 6 % up to x = 60 m (3 m), then level."""
    return 0.06 * np.clip(np.asarray(x, float) - 10.0, 0.0, 50.0)


@pytest.fixture(scope="module")
def ramp_world(tmp_path_factory):
    from doraware.worlds.mesh import map_to_godot
    from doraware.worlds.plugins.plateau.terrain import flat_field
    f = flat_field((-40.0, 100.0, -20.0, 20.0), 2.0, margin=0.0)
    ny, nx = f.z.shape
    f.z = np.tile(_ramp(f.x0 + np.arange(nx) * f.res), (ny, 1))
    v, t = f.mesh(slice(0, ny - 1), slice(0, nx - 1))
    path = tmp_path_factory.mktemp("ramp") / "ground.bin"
    map_to_godot(v)[t].astype("<f4").tofile(path)
    # an overhead barrier 4 m above the road at x = 30 m (a deck edge with room below) and,
    # across the road at x = 80 m, a barrier down to the ground
    over = {"points": gf.map_to_godot_polyline([[30.0, -5.0], [30.0, 5.0]]), "bottom": [5.2, 5.2],
            "top": [6.3, 6.3], "closed": False}
    low = {"points": gf.map_to_godot_polyline([[80.0, -5.0], [80.0, 5.0]]), "bottom": [2.5, 2.5],
           "top": [4.1, 4.1], "closed": False}
    return {"name": "ramp", "title": "ramp", "layers": [], "attribution": ["test"], "ground": str(path),
            "walls": [over, low]}


def test_vehicle_follows_the_ground_holds_on_a_grade_and_rolls_down_in_neutral(sim, ramp_world):
    s = sim.request(gf.reset_request(scene(30.0, 0.0, 0.0), actuator(), HZ, 0, Gear.PARK, world=ramp_world))
    assert s["y"] == pytest.approx(_ramp(30.0), abs=1e-3) and s["pitch"] == pytest.approx(math.atan(0.06), abs=1e-3)
    assert vstate(s).pose.position.z == pytest.approx(_ramp(30.0), abs=1e-3)
    s = run(sim, 2.0, 0.0)[-1]                                       # parked on 6 %: held
    assert pose(s)[0] == pytest.approx(30.0, abs=1e-3) and s["ground_misses"] == 0
    s = run(sim, 0.5, 0.0, gear=Gear.NEUTRAL)[-1]
    assert s["gear"] == int(Gear.NEUTRAL)
    v0 = vstate(s).twist.linear.x
    s = run(sim, 1.0, 0.0)[-1]                                       # rolls back down the grade
    v1 = vstate(s).twist.linear.x
    roll = CFG["vehicle"]["actuator"].get("rolling_resistance") or 0.0
    assert (v1 - v0) == pytest.approx(-9.81 * (math.sin(math.atan(0.06)) - roll), rel=0.05)
    x = pose(s)[0]
    assert s["y"] == pytest.approx(_ramp(x), abs=0.01)
    assert s["contacts"] == 0


def test_a_world_without_ground_under_the_start_or_an_unreadable_ground_fails_the_reset(ramp_world, tmp_path):
    with make_sim("test_godot_ground_errors") as sim:                 # its own log: these errors are expected
        _ground_errors(sim, ramp_world, tmp_path)
    log = (LOG_DIR / "test_godot_ground_errors.log").read_text(errors="ignore")
    assert "SCRIPT ERROR" not in log


def _ground_errors(sim, ramp_world, tmp_path):
    with pytest.raises(RuntimeError, match="no world ground below the start pose"):
        sim.reset(scene(200.0, 0.0, 0.0), actuator(), HZ, 0, world=ramp_world)
    bad = tmp_path / "ground.bin"
    bad.write_bytes(b"\0" * 10)
    with pytest.raises(RuntimeError, match="could not be read"):
        sim.reset(scene(), actuator(), HZ, 0, world=dict(ramp_world, ground=str(bad)))
    with pytest.raises(RuntimeError, match="do not follow a world's ground"):    # they would stand at 0
        sim.reset(scene(obstacles=[(20.0, 8.0, 0.0, 2.0, 2.0)]), actuator(), HZ, 0, world=ramp_world)
    s = sim.reset(scene(), actuator(), HZ, 0, world=ramp_world)          # and the next reset is clean
    assert "error" not in s and s["y"] == pytest.approx(0.0, abs=1e-3)


def test_vehicle_drives_up_under_a_high_deck_edge_and_stops_at_a_low_one(sim, ramp_world):
    s = sim.request(gf.reset_request(scene(0.0, 0.0, 0.0), actuator(), HZ, 0, Gear.DRIVE, world=ramp_world))
    assert s["y"] == pytest.approx(0.0, abs=1e-3)
    err = 0.0
    for _ in range(2000):
        s = sim.step(2, 1.0 if vstate(s).twist.linear.x < 4.0 else 0.0, 0.0, int(Gear.DRIVE))
        err = max(err, abs(s["y"] - float(_ramp(pose(s)[0]))))
        if s["contacts"]:
            break
    assert err < 0.01 and s["ground_misses"] == 0
    assert s["contact_names"] == ["building"]                         # not the high one at x = 30 m
    x = pose(s)[0]
    assert x + VP.wheel_base + VP.front_overhang == pytest.approx(80.0, abs=0.2)


# ------------------------------------------------------------------ determinism
def _scripted_run(sim, seed=3):
    sim.reset(scene(1.0, 2.0, 0.3, obstacles=[(9.0, 6.0, 0.4, 2.0, 2.0)]),
              actuator(steering_noise_std=0.002, acceleration_noise_std=0.05,
                       steering_dead_time=0.04, acceleration_dead_time=0.02), HZ, seed)
    out = []
    for k in range(600):
        t = k * 2 * DT
        gear = Gear.DRIVE if t < 6.0 else Gear.REVERSE
        accel = 1.0 if t < 3.0 else (-2.0 if t < 6.0 else -0.8)
        steer = 0.4 * math.sin(0.7 * t)
        s = sim.step(2, accel, steer, int(gear))
        s.pop("step_wall_time")
        out.append(s)
    return out


# ------------------------------------------------------------------ signal lamps
def _sig(turn=TurnIndicator.OFF, hazard=False):
    return VehicleSignalCommand(turn_indicator=turn, hazard_lights=hazard)


def _lamps(sim, seconds, signals=None):
    """Step one physics tick at a time; signals are sent with the first step only."""
    out = []
    for i in range(int(round(seconds * HZ))):
        out.append(gf.state_to_signal_status(sim.step(1, 0.0, 0.0, 0, False, signals if i == 0 else None)))
    return out


def test_signals_off_after_reset_and_latched(sim):
    s = gf.state_to_signal_status(sim.reset(scene(), actuator(), HZ, 0))
    assert (s.turn_indicator, s.hazard_lights, s.left_lamp_on, s.right_lamp_on) == (TurnIndicator.OFF, False,
                                                                                   False, False)
    st = _lamps(sim, 2.0, _sig(TurnIndicator.LEFT))
    assert all(x.turn_indicator == TurnIndicator.LEFT and not x.hazard_lights for x in st)   # latched
    assert not any(x.right_lamp_on for x in st)
    s = gf.state_to_signal_status(sim.reset(scene(), actuator(), HZ, 0))
    assert s.turn_indicator == TurnIndicator.OFF            # a reset clears the latched signals


def test_flasher_frequency_and_phase(sim):
    sim.reset(scene(), actuator(flasher_frequency=1.5), HZ, 0)
    lamp = np.array([x.left_lamp_on for x in _lamps(sim, 4.0, _sig(TurnIndicator.LEFT))])
    assert lamp[0]                                          # starts on
    edges = np.nonzero(lamp[1:] != lamp[:-1])[0] + 1        # step index of every switch
    half = 1.0 / (2 * 1.5)
    assert len(edges) == 11                                 # 4 s at 3 switches per second (minus the start)
    assert np.allclose(np.diff(edges) * DT, half, atol=DT)
    assert abs(lamp.mean() - 0.5) < 0.02


def test_hazard_has_priority_and_turn_resumes(sim):
    sim.reset(scene(), actuator(), HZ, 0)
    st = _lamps(sim, 1.0, _sig(TurnIndicator.RIGHT, hazard=True))
    assert all(x.left_lamp_on == x.right_lamp_on for x in st)          # both sides flash in sync
    assert any(x.left_lamp_on for x in st) and st[0].turn_indicator == TurnIndicator.RIGHT
    st = _lamps(sim, 1.0, _sig(TurnIndicator.RIGHT))
    assert not any(x.left_lamp_on for x in st) and any(x.right_lamp_on for x in st)
    st = _lamps(sim, 0.5, _sig())
    assert not any(x.left_lamp_on or x.right_lamp_on for x in st)


def test_invalid_turn_indicator_is_off(sim):
    sim.reset(scene(), actuator(), HZ, 0)
    raw = sim.request({"type": "step", "n": 1, "command": {"accel": 0.0, "steer": 0.0, "gear": 0,
                                                           "signals": {"turn_indicator": 7}}})
    s = gf.state_to_signal_status(raw)
    assert s.turn_indicator == TurnIndicator.OFF and not s.left_lamp_on and not s.right_lamp_on


def test_signals_do_not_affect_motion(sim):
    def drive(with_signals):
        sim.reset(scene(), actuator(), HZ, 0)
        out = []
        for k in range(300):
            sig = _sig(TurnIndicator.LEFT if k < 150 else TurnIndicator.RIGHT, hazard=k >= 200) \
                if with_signals and k % 25 == 0 else None
            out.append(pose(sim.step(2, 1.0 if k < 150 else -1.0, 0.3, int(Gear.DRIVE), False, sig)))
        return out
    assert drive(False) == drive(True)


# ------------------------------------------------------------------ actors
def _actor_scene():
    """The ego parked at the origin; a car actor (id 7) drives through it from the
    left between t = 1 s and 4 s; a pedestrian (id 9) stands aside."""
    from doraware.interfaces import ObjectClass
    s = scene()
    s.actor_id = np.array([7, 9])
    s.actor_class = np.array([ObjectClass.CAR, ObjectClass.PEDESTRIAN], np.int8)
    s.actor_length, s.actor_width, s.actor_height = np.array([4.5, 0.5]), np.array([1.8, 0.5]), np.array([1.5, 1.7])
    s.waypoint_actor = np.array([0, 0, 1])
    s.waypoint_time = np.array([1.0, 4.0, 0.0])
    s.waypoint_x, s.waypoint_y = np.array([1.5, 1.5, -6.0]), np.array([12.0, -12.0, 6.0])
    s.waypoint_yaw = np.array([-math.pi / 2, -math.pi / 2, 0.0])
    return s


def test_actors_follow_the_scene_script_and_collide(sim):
    from doraware.simulation.actors import actor_states
    s = _actor_scene()
    sim.reset(s, actuator(), HZ, 0)
    hits = None
    for _ in range(250):
        st = sim.step(2, 0.0, 0.0, 0)
        t = st["time"]
        ref = actor_states(s, t)
        for (aid, gx, gz, rot), r in zip(st["actors"], ref):
            assert aid == int(s.actor_id[ref.index(r)])
            x, y, yaw = gf.godot_to_map_pose(gx, gz, rot)
            # Godot node transforms are single precision: equal up to float32 rounding
            assert (x, y) == pytest.approx((r.x, r.y), abs=1e-5) and yaw == pytest.approx(r.yaw, abs=1e-5)
        if hits is None and st["contacts"] > 0:
            hits = (t, list(st["contact_names"]))
    assert hits is not None and hits[1] == ["actor_7"]
    assert 2.0 < hits[0] < 3.0                                          # when the car reaches the ego


def test_actors_are_deterministic(sim):
    def run():
        sim.reset(_actor_scene(), actuator(), HZ, 0)
        out = [sim.step(2, 0.0, 0.0, 0) for _ in range(200)]
        for o in out:
            o.pop("step_wall_time")
        return out
    assert run() == run()


def test_determinism_same_process_and_new_process(sim):
    a = _scripted_run(sim)
    b = _scripted_run(sim)
    assert a == b                                   # bit-identical (exact float equality)
    other = make_sim("test_godot_vehicle_determinism")
    try:
        c = _scripted_run(other)
    finally:
        other.close()
    assert a == c
    assert pose(a[-1]) != pose(_scripted_run(sim, seed=4)[-1])   # the seed matters (noise)


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GUI mode needs $DISPLAY")
def test_gui_matches_headless(sim):
    a = _scripted_run(sim)
    gui = make_sim("test_godot_vehicle_gui", headless=False)
    try:
        gui.send_viz(planned=[(0, 0), (5, 1)], predicted=[(0, 0), (2, 0.5)], path=[(0, 0), (9, 9)],
                     info={"scenario": "gui test"})
        import time
        from doraware.interfaces import Header
        from doraware.simulation.ground_truth import scene_objects
        boxes = scene(-6.0, 0.0, 0.0, obstacles=[[4.0, 2.0, 0.3, 4.5, 1.8], [-1.0, -3.0, 0.0, 0.6, 0.6]])
        act = _actor_scene()                                             # plus scripted actors
        for f in ("actor_id", "actor_class", "actor_length", "actor_width", "actor_height", "waypoint_actor",
                  "waypoint_time", "waypoint_x", "waypoint_y", "waypoint_yaw"):
            setattr(boxes, f, getattr(act, f))
        boxes.waypoint_y = np.array([5.0, 5.0, 4.0])                     # keep the car in view
        boxes.waypoint_x = np.array([-2.0, 8.0, -9.0])
        boxes.waypoint_yaw = np.array([0.0, 0.0, 0.0])
        gui.reset(boxes, actuator(), HZ, 0)
        gui.send_viz(objects=scene_objects(boxes, Header()))            # perception overlay (GUI only)
        for cam in range(4):
            gui.screenshot(str(LOG_DIR / f"test_godot_gui_camera{cam}.png"), cam)
        time.sleep(2.0)                                                  # the GUI renders while idle
        c = _scripted_run(gui)
    finally:
        gui.close()
    assert a == c
    assert_clean_log("test_godot_vehicle_gui")


def test_disconnect_raises_clear_error():
    from doraware.simulation.plugins.godot.client import SimulatorDisconnected
    s = make_sim("test_godot_vehicle_kill")
    s.reset(scene(), actuator(), HZ, 0)
    s._proc.kill()
    s._proc.wait()
    with pytest.raises(SimulatorDisconnected):
        for _ in range(3):
            s.step(1, 0.0, 0.0, 0)
    s.close()


# ------------------------------------------------------------------ traffic
def _traffic(rows_v, rows_p=()):
    from doraware.simulation.backend import TrafficAgents, TrafficFrame
    v = np.array(rows_v, float).reshape(-1, 6)       # (x, y, yaw, speed, lights, z)
    p = np.array(rows_p, float).reshape(-1, 5)
    agents = TrafficAgents([{"id": k, "kind": "sedan", "cls": 1, "length": 4.5, "width": 1.8, "height": 1.5,
                             "color": 0} for k in range(len(v))],
                           [{"id": k, "height": 1.7, "look": 0} for k in range(len(p))], TrafficFrame(v, p, {}))
    return agents


def test_traffic_bodies_move_to_the_given_poses_and_collide(sim):
    """The traffic's kinematic bodies follow the poses of each step (linearly within it);
    one driven into the ego vehicle is a reported contact, by name."""
    from doraware.simulation.backend import TrafficFrame
    s = scene(0.0, 0.0, 0.0)
    agents = _traffic([[-20.0, 0.0, 0.0, 5.0, 0, 0.0]], [[0.0, 8.0, 0.0, 0.0, 0.15]])
    sim.reset(s, actuator(), HZ, 0, traffic=agents)
    contact = None
    for k in range(200):                        # the car drives at 5 m/s along +x through the ego (at the origin)
        x = -20.0 + 5.0 * (k + 1) * 2 * DT
        st = sim.step(2, 0.0, 0.0, 0, traffic=gf.traffic_poses(TrafficFrame(
            np.array([[x, 0.0, 0.0, 5.0, 0, 0.0]]), np.array([[0.0, 8.0, 0.0, 0.0, 0.15]]), {})))
        if contact is None and st["contacts"]:
            contact = (st["time"], list(st["contact_names"]))
    assert contact is not None and contact[1] == ["npc_sedan_0"]
    # its front (x + 2.25) meets the ego's rear (-rear_overhang) at about t = (20 - 2.25 - 1.0) / 5
    assert contact[0] == pytest.approx((20.0 - 2.25 - VP.rear_overhang) / 5.0, abs=0.15)


def test_traffic_is_deterministic_in_the_simulator(sim):
    from doraware.simulation.backend import TrafficFrame

    def run():
        sim.reset(scene(0.0, 0.0, 0.0), actuator(), HZ, 0, traffic=_traffic([[-15.0, 0.4, 0.1, 4.0, 0, 0.0]]))
        out = []
        for k in range(100):
            x = -15.0 + 4.0 * (k + 1) * 2 * DT
            o = sim.step(2, 0.0, 0.0, 0, traffic=gf.traffic_poses(TrafficFrame(
                np.array([[x, 0.4, 0.1, 4.0, 1, 0.0]]), np.zeros((0, 5)), {"J0x": (0, 2)})))
            o.pop("step_wall_time")
            out.append(o)
        return out
    assert run() == run()


# ------------------------------------------------------------------ LiDAR
LIDAR = {"channels": 16, "fov_up": 10.0, "fov_down": -25.0, "azimuth_step": 1.0, "range": 60.0,
         "mount": [1.4, 0.0, 1.9]}


def test_lidar_scans_hit_the_ground_and_boxes_where_the_geometry_says(sim):
    """A box 10 m ahead of the sensor and the level ground: the lowest beam meets the ground
    at height / tan(25 deg), the box's face is 10 m ahead, labels say what was hit, and
    only steps that ask for a scan get one (deterministically)."""
    from doraware.interfaces import PointLabel
    # box centre 10 m + 0.5 m ahead of the sensor (base_link x 1.4), 1 m deep, 6 m wide
    s = scene(0.0, 0.0, 0.0, obstacles=[[1.4 + 10.5, 0.0, 0.0, 1.0, 6.0]])
    sim.reset(s, actuator(), HZ, 0, lidar=LIDAR)
    first = sim.step(0, 0.0, 0.0, 0, sense=True)             # the first tick's scan, at the reset pose (t = 0)
    assert first["time"] == 0.0 and gf.state_to_point_cloud(first) is not None
    assert "lidar" not in sim.step(2, 0.0, 0.0, 0)
    a = gf.state_to_point_cloud(sim.step(2, 0.0, 0.0, 0, sense=True))
    assert np.array_equal(gf.state_to_point_cloud(first).x, a.x)    # standing: the same scan
    b = gf.state_to_point_cloud(sim.step(2, 0.0, 0.0, 0, sense=True))
    assert a is not None and np.array_equal(a.x, b.x) and np.array_equal(a.label, b.label)
    assert a.header.frame_id == "lidar" and a.sensor_pose.position.x == pytest.approx(1.4, abs=1e-4)
    assert a.sensor_pose.position.z == pytest.approx(1.9, abs=1e-4)
    ground = a.label == int(PointLabel.GROUND)
    assert np.allclose(a.z[ground], -1.9, atol=1e-3)
    ring0 = ground & (a.ring == 0)
    r0 = np.hypot(a.x[ring0], a.y[ring0])
    assert np.allclose(r0, 1.9 / math.tan(math.radians(25.0)), atol=0.01)
    box = a.label == int(PointLabel.OBSTACLE)
    ahead = box & (np.abs(a.y) < 0.5)
    assert ahead.sum() > 3 and np.allclose(a.x[ahead], 10.0, atol=0.02)
    assert np.all(a.z[box] <= -1.9 + 1.5 + 1e-3)          # not above the box (1.5 m high)
    assert np.all(np.sqrt(a.x ** 2 + a.y ** 2 + a.z ** 2) <= 60.0 + 1e-3)


def test_lidar_labels_traffic(sim):
    from doraware.interfaces import PointLabel
    from doraware.simulation.backend import TrafficFrame
    sim.reset(scene(0.0, 0.0, 0.0), actuator(), HZ, 0, lidar=LIDAR,
              traffic=_traffic([[15.0, 0.0, 0.0, 0.0, 0, 0.0]], [[8.0, 4.0, 0.0, 0.0, 0.0]]))
    pc = gf.state_to_point_cloud(sim.step(2, 0.0, 0.0, 0, sense=True, traffic=gf.traffic_poses(TrafficFrame(
        np.array([[15.0, 0.0, 0.0, 0.0, 0, 0.0]]), np.array([[8.0, 4.0, 0.0, 0.0, 0.0]]), {}))))
    labels = set(np.unique(pc.label).tolist())
    assert {int(PointLabel.VEHICLE), int(PointLabel.PEDESTRIAN), int(PointLabel.GROUND)} <= labels


CAMERA = {"width": 320, "height": 180, "fov_deg": 75.0, "mount": [1.8, 0.0, 1.45], "quality": 0.9}


def test_the_camera_needs_the_gui():
    s = make_sim("test_godot_camera_headless")        # its own process: the refusal is logged as an error
    try:
        with pytest.raises(RuntimeError, match="camera needs the GUI"):
            s.reset(scene(), actuator(), HZ, 0, camera=CAMERA)
    finally:
        s.close()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GUI mode needs $DISPLAY")
def test_the_camera_renders_the_scene_at_the_step_that_asks_for_it():
    """A frame per asking step, of the given size, at the camera's pose; a box straight
    ahead fills the image's centre (and the frame without it differs there)."""
    import io
    from PIL import Image
    gui = make_sim("test_godot_camera", headless=False)
    try:
        def centre(obstacles):
            gui.reset(scene(0.0, 0.0, 0.0, obstacles=obstacles), actuator(), HZ, 0, camera=CAMERA)
            first = gui.step(0, 0.0, 0.0, 0, sense=True)            # the first tick's frame (t = 0)
            assert first["time"] == 0.0 and gf.state_to_camera_image(first) is not None
            assert "camera" not in gui.step(2, 0.0, 0.0, 0)
            im = gf.state_to_camera_image(gui.step(2, 0.0, 0.0, 0, sense=True))
            assert (im.width, im.height, im.encoding) == (320, 180, "jpeg")
            assert im.sensor_pose.position.x == pytest.approx(1.8, abs=1e-4)
            assert im.sensor_pose.position.z == pytest.approx(1.45, abs=1e-4)
            px = np.asarray(Image.open(io.BytesIO(im.data.tobytes())).convert("RGB"), float)
            assert px.shape == (180, 320, 3)
            return px[80:100, 150:170].mean(axis=(0, 1))
        free = centre([])
        box = centre([[8.0, 0.0, 0.0, 1.0, 6.0]])                  # a 1.5 m high box 6 m ahead of the camera
        assert np.abs(box - free).max() > 20.0
        gui.reset(scene(0.0, 0.0, 0.0), actuator(), HZ, 0, Gear.DRIVE, camera=CAMERA)   # moving: the frame's pose
        for k in range(150):                                       # is the step's end pose (not a stale one)
            st = gui.step(2, 1.0, 0.0, 0, sense=(k % 5 == 4))
            if k % 5 == 4:
                im = gf.state_to_camera_image(st)
                assert im.sensor_pose.position.x == pytest.approx(pose(st)[0] + 1.8, abs=1e-3)
    finally:
        gui.close()
    assert_clean_log("test_godot_camera")


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GUI mode needs $DISPLAY")
def test_the_depth_camera_measures_the_distance_along_its_axis():
    """With ``depth``, each frame comes with its depth image from the same pose: a box face
    5.7 m ahead of the camera reads 5.70 m wherever it is seen (a plane square to the axis),
    the ground below it is nearer towards the bottom, the sky is out of range (NaN)."""
    from doraware.interfaces.sensing import DEPTH_ENCODING, depth_m
    gui = make_sim("test_godot_depth", headless=False)
    try:
        gui.reset(scene(0.0, 0.0, 0.0, obstacles=[[8.0, 0.0, 0.0, 1.0, 6.0]]), actuator(), HZ, 0,
                  camera=dict(CAMERA, depth=True))
        st = gui.step(2, 0.0, 0.0, 0, sense=True)
        im, dm = gf.state_to_camera_image(st), gf.state_to_depth_image(st)
        assert dm.encoding == DEPTH_ENCODING and (dm.width, dm.height) == (320, 180)
        assert dm.sensor_pose.position.x == pytest.approx(im.sensor_pose.position.x)
        d = depth_m(dm)
        face = d[85:95, 140:180]                                   # the box's face round the centre
        assert np.nanmax(np.abs(face - 5.70)) <= 0.02, face
        assert np.isnan(d[:5]).all()                               # the sky
        col = d[100:, 160]                                         # the ground, nearer towards the bottom
        assert np.all(np.isfinite(col)) and np.all(np.diff(col) <= 0.01)
        assert "depth" not in st["camera"] or gf.state_to_depth_image(gui.step(2, 0.0, 0.0, 0)) is None
    finally:
        gui.close()
    assert_clean_log("test_godot_depth")


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GUI mode needs $DISPLAY")
def test_the_segmentation_camera_classes_every_pixel():
    """With ``segmentation``, each frame comes with its classes from the same pose: the box
    ahead is a static obstacle, the sky above it SKY, the lot ROAD, and the classes are only known ones."""
    from doraware.interfaces.sensing import INSTANCE_EGO, LABEL_ENCODING, SemanticClass, instances, labels
    gui = make_sim("test_godot_segmentation", headless=False)
    try:
        gui.reset(scene(0.0, 0.0, 0.0, obstacles=[[8.0, 0.0, 0.0, 1.0, 6.0]]), actuator(), HZ, 0,
                  camera=dict(CAMERA, segmentation=True))
        st = gui.step(2, 0.0, 0.0, 0, sense=True)
        seg = gf.state_to_segmentation_image(st)
        assert seg.encoding == LABEL_ENCODING and (seg.width, seg.height) == (320, 180)
        lab = labels(seg)
        assert set(np.unique(lab).tolist()) <= {int(c) for c in SemanticClass}
        assert (lab[95:130, 140:180] == int(SemanticClass.STATIC)).all()     # the box's face below the horizon
        assert (lab[:5] == int(SemanticClass.SKY)).all()
        assert int(SemanticClass.ROAD) in lab[150:, :40]                       # the lot's asphalt beside the bonnet
        inst = instances(gf.state_to_instance_image(st))
        assert (inst[lab == int(SemanticClass.EGO)] == INSTANCE_EGO).all() and (lab == int(SemanticClass.EGO)).any()
        assert (inst[lab != int(SemanticClass.EGO)] == 0).all()                # (no traffic or actors here)
    finally:
        gui.close()
    assert_clean_log("test_godot_segmentation")


def test_lidar_in_a_world_with_its_own_ground_sees_only_that_ground(sim, ramp_world):
    """No level plane is invented where a world has its ground: rays beyond the ramp's ground
    (40 m wide, from x = -40 to 100) return nothing."""
    from doraware.interfaces import PointLabel
    sim.request(gf.reset_request(scene(30.0, 0.0, 0.0), actuator(), HZ, 0, Gear.PARK, world=ramp_world,
                                 lidar=dict(LIDAR, range=60.0)))
    pc = gf.state_to_point_cloud(sim.step(2, 0.0, 0.0, 0, sense=True))
    ground = pc.label == int(PointLabel.GROUND)
    yaw = pc.sensor_pose.yaw
    p = pc.sensor_pose.position
    gx = p.x + np.cos(yaw) * pc.x[ground] - np.sin(yaw) * pc.y[ground]
    gy = p.y + np.sin(yaw) * pc.x[ground] + np.cos(yaw) * pc.y[ground]
    assert ground.sum() > 100
    assert np.all(np.abs(gy) <= 20.0 + 0.05) and np.all((gx >= -40.05) & (gx <= 100.05))


def test_a_lidar_scan_is_taken_at_the_pose_of_the_step_end_while_driving(sim):
    sim.reset(scene(0.0, 0.0, 0.0), actuator(), HZ, 0, Gear.DRIVE, lidar=LIDAR)
    for k in range(150):
        st = sim.step(2, 1.0, 0.0, 0, sense=(k % 5 == 4))
        if k % 5 == 4:
            pc = gf.state_to_point_cloud(st)
            assert pc.sensor_pose.position.x == pytest.approx(pose(st)[0] + 1.4, abs=1e-4)


RADAR = {"fov_azimuth": 90.0, "fov_elevation": 10.0, "azimuth_step": 1.0, "elevation_rows": 3, "range": 150.0,
         "mount": [3.6, 0.0, 0.5], "range_noise": 0.0, "azimuth_noise": 0.0, "elevation_noise": 0.0,
         "range_rate_noise": 0.0, "dropout": 0.0}


def test_radar_measures_range_and_range_rate_of_what_it_hits(sim):
    """A box 20 m ahead of the sensor: detections at 20 m straight ahead, standing still
    (range rate 0), no ground returns; a traffic vehicle driving towards the ego: the range
    rate is its closing speed; driving towards the box: minus the ego's speed."""
    from doraware.interfaces import PointLabel
    from doraware.simulation.backend import TrafficFrame
    sim.reset(scene(0.0, 0.0, 0.0, obstacles=[[3.6 + 20.5, 0.0, 0.0, 1.0, 6.0]]), actuator(), HZ, 0, radar=RADAR)
    first = sim.step(0, 0.0, 0.0, 0, sense=True)
    assert first["time"] == 0.0 and gf.state_to_radar_scan(first) is not None
    assert "radar" not in sim.step(2, 0.0, 0.0, 0)
    r = gf.state_to_radar_scan(sim.step(2, 0.0, 0.0, 0, sense=True))
    assert r.header.frame_id == "radar" and r.sensor_pose.position.x == pytest.approx(3.6, abs=1e-4)
    assert r.sensor_pose.position.z == pytest.approx(0.5, abs=1e-4)
    assert int(PointLabel.GROUND) not in set(r.label.tolist())
    box = r.label == int(PointLabel.OBSTACLE)
    ahead = box & (np.abs(r.azimuth) < 1e-6) & (np.abs(r.elevation) < 1e-6)
    assert ahead.sum() == 1 and r.range[ahead][0] == pytest.approx(20.0, abs=0.02)
    assert np.allclose(r.range_rate[box], 0.0, atol=1e-3)
    assert np.all(np.abs(r.azimuth) <= math.radians(45.0) + 1e-6)
    # a traffic vehicle 30 m ahead closing at 5 m/s (0.1 m per 2 steps of 10 ms)
    v0 = [[3.6 + 30.0 + 2.25, 0.0, math.pi, 5.0, 0, 0.0]]
    sim.reset(scene(0.0, 0.0, 0.0), actuator(), HZ, 0, radar=RADAR, traffic=_traffic(v0))
    sim.step(0, 0.0, 0.0, 0, sense=True)
    v1 = np.array([[3.6 + 30.0 + 2.25 - 0.1, 0.0, math.pi, 5.0, 0, 0.0]])
    r = gf.state_to_radar_scan(sim.step(2, 0.0, 0.0, 0, sense=True,
                                        traffic=gf.traffic_poses(TrafficFrame(v1, np.zeros((0, 5)), {}))))
    car = r.label == int(PointLabel.VEHICLE)
    assert car.sum() >= 3                  # 1.8 m wide at 30 m: ~3.4 deg, three 1 deg rays on the horizon row
    ahead = car & (np.abs(r.azimuth) < 1e-6) & (np.abs(r.elevation) < 1e-6)
    assert r.range[ahead][0] == pytest.approx(29.9, abs=0.02)
    assert np.allclose(r.range_rate[ahead], -5.0, atol=1e-3)
    assert np.allclose(r.range_rate[car], -5.0 * np.cos(r.azimuth[car]) * np.cos(r.elevation[car]), atol=0.05)
    # the ego driving towards the box: the box closes at the ego's speed
    sim.reset(scene(0.0, 0.0, 0.0, obstacles=[[3.6 + 40.5, 0.0, 0.0, 1.0, 6.0]]), actuator(), HZ, 0, Gear.DRIVE,
              radar=RADAR)
    for _ in range(100):
        st = sim.step(2, 1.0, 0.0, 0)
    st = sim.step(2, 1.0, 0.0, 0, sense=True)
    r = gf.state_to_radar_scan(st)
    v = gf.state_to_vehicle_state(st).speed
    ahead = (r.label == int(PointLabel.OBSTACLE)) & (np.abs(r.azimuth) < 1e-6) & (np.abs(r.elevation) < 1e-6)
    assert v > 1.0 and r.range_rate[ahead][0] == pytest.approx(-v, abs=0.02)


def test_radar_noise_and_dropout_are_seeded():
    s = make_sim("test_godot_radar_noise")
    try:
        noisy = dict(RADAR, range_noise=0.15, azimuth_noise=0.3, range_rate_noise=0.1, dropout=0.2)

        def scan(cfg, seed):
            s.reset(scene(0.0, 0.0, 0.0, obstacles=[[3.6 + 20.5, 0.0, 0.0, 1.0, 12.0]]), actuator(), HZ, seed,
                    radar=cfg)
            return gf.state_to_radar_scan(s.step(2, 0.0, 0.0, 0, sense=True))
        clean, a, b, c = scan(RADAR, 1), scan(noisy, 1), scan(noisy, 1), scan(noisy, 2)
        assert np.array_equal(a.range, b.range) and not np.array_equal(a.range, c.range)     # seeded
        assert 0.7 < len(a.range) / len(clean.range) < 0.9                                 # ~20 % dropped
        assert 0.05 < float(np.std(a.range_rate)) < 0.2                                    # ~0.1 m/s
    finally:
        s.close()


def test_lidar_noise_and_dropout_are_seeded():
    s = make_sim("test_godot_lidar_noise")
    try:
        noisy = dict(LIDAR, range_noise=0.05, dropout=0.2)

        def scan(cfg, seed):
            s.reset(scene(0.0, 0.0, 0.0, obstacles=[[11.9, 0.0, 0.0, 1.0, 6.0]]), actuator(), HZ, seed, lidar=cfg)
            return gf.state_to_point_cloud(s.step(2, 0.0, 0.0, 0, sense=True))
        clean, a, b, c = scan(LIDAR, 1), scan(noisy, 1), scan(noisy, 1), scan(noisy, 2)
        assert np.array_equal(a.x, b.x) and not np.array_equal(a.x, c.x)        # seeded
        assert 0.7 < len(a.x) / len(clean.x) < 0.9                                 # ~20 % dropped
        box = (a.label == 5) & (np.abs(a.y) < 0.5)
        assert 0.02 < float(np.std(a.x[box] - 10.0)) < 0.1                       # ~5 cm range noise
    finally:
        s.close()


def test_lidar_weather_attenuates_and_scatters_seeded():
    """Fog leaves few returns from a wall 40 m ahead (two-way extinction against the range's
    budget) and adds near false returns (UNKNOWN) from the droplets; rain thins less and loses
    grazing returns from the wet ground; clear weather draws nothing (the same scan)."""
    from doraware.interfaces import PointLabel
    s = make_sim("test_godot_lidar_weather")
    try:
        def scan(weather, seed=1):
            cfg = dict(LIDAR) if weather is None else dict(LIDAR, weather=weather)
            s.reset(scene(0.0, 0.0, 0.0, obstacles=[[1.4 + 40.5, 0.0, 0.0, 1.0, 40.0]]), actuator(), HZ, seed,
                    lidar=cfg)
            return gf.state_to_point_cloud(s.step(2, 0.0, 0.0, 0, sense=True))
        plain, clear, fog, fog2, rain = scan(None), scan("clear"), scan("fog"), scan("fog", 2), scan("rain")
        assert np.array_equal(plain.x, clear.x) and np.array_equal(plain.label, clear.label)
        assert not np.any(clear.label == int(PointLabel.UNKNOWN))

        def wall(pc):
            return int(np.sum(pc.label == int(PointLabel.OBSTACLE)))
        assert wall(fog) < 0.25 * wall(clear)                                    # ~10 % survive at 40 m
        assert 0.6 * wall(clear) < wall(rain) < wall(clear)
        near = fog.label == int(PointLabel.UNKNOWN)
        r = np.sqrt(fog.x[near] ** 2 + fog.y[near] ** 2 + fog.z[near] ** 2)
        assert near.sum() > 0 and np.all((r >= 1.0 - 1e-3) & (r <= 12.0 + 1e-3))
        ground = int(PointLabel.GROUND)
        assert np.sum(rain.label == ground) < np.sum(clear.label == ground)      # wet, grazing: lost
        assert not np.array_equal(fog.x, fog2.x)                                 # seeded by the run
    finally:
        s.close()
