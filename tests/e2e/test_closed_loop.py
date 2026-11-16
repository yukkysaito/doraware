"""End-to-end closed-loop tests: full Dora dataflow + MPC + Godot physics.

Slow (each case is a complete simulation). Run with ``pytest tests/e2e -m e2e``.
Results are kept under results/runs/e2e/<test>/ for inspection.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from doraware.core.config import REPO_ROOT
from doraware.evaluation.suite.runner import run_scenario

pytestmark = pytest.mark.e2e
OUT = REPO_ROOT / "results" / "runs" / "e2e"


def _run(name, sid="B2", overrides=(), record=True, seed=42):
    r = run_scenario(sid, OUT / name, list(overrides), False, seed, record)
    return r, r.get("metrics") or {}


def _assert_goal(r, m):
    assert r["passed"], r.get("reasons")
    assert r["outcome"] == "goal_reached"
    assert m["final_position_error"] <= 0.10 and m["final_yaw_error_deg"] <= 2.0 and m["final_speed"] <= 0.02
    assert m["collision_count"] == 0 and m["out_of_bounds_events"] == 0


def test_b2_default_rates():
    """Planner 10 Hz, controller 50 Hz, physics 100 Hz; reverse parking with a gear change."""
    r, m = _run("b2_default")
    _assert_goal(r, m)
    assert m["gear_changes"] >= 1 and m["gear_changes_while_moving"] == 0
    assert 49.0 <= m["controller_frequency"] <= 51.0
    assert (Path(r["run_dir"]) / "recording.mcap").stat().st_size > 0
    # default signal policy (maneuver_hazard): hazard lights for the whole manoeuvre, off once parked
    assert m["signal_hazard_activations"] == 1 and m["signal_first_hazard_time"] <= 0.1
    assert m["signal_final_hazard_lights"] is False
    assert m["signal_left_activations"] == 0 and m["signal_right_activations"] == 0
    assert m["signal_lamp_inconsistencies"] == 0


def test_turn_indicator_policy():
    """turn_indicators policy: the turns are indicated; a plan that is followed needs no hazard lights."""
    r, m = _run("b2_turn_indicators", overrides=["planning.signals.policy=turn_indicators"], record=False)
    _assert_goal(r, m)
    assert m["signal_left_activations"] >= 1 and m["signal_right_activations"] >= 1
    assert m["signal_hazard_activations"] == 0 and m["signal_final_turn_indicator"] == "OFF"
    assert m["signal_lamp_inconsistencies"] == 0


@pytest.mark.parametrize("dt", [0.02, 0.1])
def test_trajectory_time_step(dt):
    r, m = _run(f"b2_dt_{dt}", overrides=[f"timing.trajectory_time_step={dt}"], record=False)
    _assert_goal(r, m)


@pytest.mark.parametrize("horizon", [2.0, 10.0])
def test_trajectory_horizon(horizon):
    r, m = _run(f"b2_h_{horizon}", overrides=[f"timing.trajectory_horizon={horizon}"], record=False)
    _assert_goal(r, m)


@pytest.mark.parametrize("rates", [(20, 5), (100, 20), (30, 10)])
def test_independent_rates(rates):
    ctrl, plan = rates
    r, m = _run(f"b2_rates_{ctrl}_{plan}", overrides=[f"timing.controller_hz={ctrl}", f"timing.planner_hz={plan}",
                                                      f"timing.state_hz={ctrl}"], record=False)
    _assert_goal(r, m)


def test_actuator_delays():
    r, m = _run("b2_delays", overrides=["vehicle.actuator.steering_dead_time=0.1", "vehicle.actuator.steering_time_constant=0.2",
                                        "vehicle.actuator.acceleration_dead_time=0.1",
                                        "vehicle.actuator.acceleration_time_constant=0.3"], record=False)
    _assert_goal(r, m)


def _states(run_dir):
    from mcap.reader import make_reader
    out = []
    with open(Path(run_dir) / "recording.mcap", "rb") as f:
        for _, _ch, msg in make_reader(f).iter_messages(topics=["vehicle_state"]):
            d = json.loads(msg.data)
            p = d["pose"]["position"]
            out.append((d["header"]["stamp"], p["x"], p["y"], d["twist"]["linear"]["x"], d["steering_angle"]))
    return np.array(out)


def _signals(run_dir):
    from mcap.reader import make_reader
    out = []
    with open(Path(run_dir) / "recording.mcap", "rb") as f:
        for _, _ch, msg in make_reader(f).iter_messages(topics=["vehicle_signal_status"]):
            d = json.loads(msg.data)
            out.append((d["header"]["stamp"], d["turn_indicator"], d["hazard_lights"], d["left_lamp_on"],
                        d["right_lamp_on"]))
    return np.array(out, dtype=np.int64)


def test_determinism():
    """Same scenario and seed twice -> identical vehicle state sequences, also when the
    simulator starts late (the plan is then ready before the first vehicle state)."""
    states = _states
    r1, m1 = _run("det_1")
    r2, m2 = _run("det_2", overrides=["fault_injection.simulator_start_delay=5.0"])
    a, b = states(r1["run_dir"]), states(r2["run_dir"])
    # the evaluator's verdict time is deterministic; after it the bridge may run a few
    # extra (asynchronous) ticks before it receives scenario_done, so compare up to it
    assert r1["end_sim_time"] == r2["end_sim_time"]
    t_end = int(round(r1["end_sim_time"] * 1e9))
    a, b = a[a[:, 0] <= t_end], b[b[:, 0] <= t_end]
    assert len(a) == len(b) and len(a) > 100
    assert np.array_equal(a, b)
    sa, sb = _signals(r1["run_dir"]), _signals(r2["run_dir"])
    sa, sb = sa[sa[:, 0] <= t_end], sb[sb[:, 0] <= t_end]
    assert len(sa) > 100 and np.array_equal(sa, sb)      # signal decisions are part of the lockstep
    for k in ("final_position_error", "final_yaw_error_deg", "lateral_error_max", "min_clearance_actual"):
        assert m1[k] == m2[k]


def test_trajectory_planner_dataflow_matches_the_default_pipeline():
    """A trajectory planner node (path_pipeline plugin, dataflows/trajectory_planner.yml) in
    place of planner + trajectory_generator gives the same closed loop, bit for bit."""
    r1, m1 = _run("pipeline_default")
    r2 = run_scenario("B2", OUT / "pipeline_trajectory_planner", [], False, 42, True,
                      dataflow=REPO_ROOT / "dataflows" / "trajectory_planner.yml")
    _assert_goal(r2, r2["metrics"])
    t_end = int(round(r1["end_sim_time"] * 1e9))
    a, b = _states(r1["run_dir"]), _states(r2["run_dir"])
    a, b = a[a[:, 0] <= t_end], b[b[:, 0] <= t_end]
    assert r1["end_sim_time"] == r2["end_sim_time"] and len(a) > 100 and np.array_equal(a, b)


def test_trajectory_planner_extra_inputs_arrive_in_lockstep():
    """A trajectory planner plugin (loaded by file path) that declares an `objects` input gets the
    simulator's ground-truth objects of every planner tick before it computes that tick."""
    probe = Path(__file__).parent / "plugins" / "objects_probe.py"
    r = run_scenario("B2", OUT / "objects_probe", [f"planning.trajectory_planner.type={probe}:ObjectsProbe"],
                     False, 42, False, dataflow=REPO_ROOT / "dataflows" / "trajectory_planner.yml")
    _assert_goal(r, r["metrics"])
    log = json.loads((Path(r["run_dir"]) / "objects_probe.json").read_text())
    scene = json.loads((Path(r["run_dir"]) / "scenario.json").read_text())
    assert len(log) > 100 and scene["scenario_id"] == "B2"
    assert all(stamp == t and n > 0 for t, stamp, n in log), log[:5]


@pytest.mark.parametrize("sid", ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"])
def test_road_lane_following(sid):
    """Lanes, route and objects end to end: the lane_follow trajectory planner (configs/road.yaml)
    reaches the goal on every road scenario; in R3 it stops for the crossing pedestrian."""
    r = run_scenario(sid, OUT / f"road_{sid}", [], False, 42, True, config=REPO_ROOT / "configs" / "road.yaml")
    m = r["metrics"]
    _assert_goal(r, m)
    if sid == "R3":
        v, x = _states(r["run_dir"])[:, 3], _states(r["run_dir"])[:, 1]
        waiting = (np.abs(v) < 0.01) & (x > 10.0) & (x < 30.0)
        assert waiting.sum() > 50                                   # stood > 1 s before the crossing
    if sid == "R8":                                                   # passed the stopped car in the other lane
        assert m["collision_count"] == 0
        y = _states(r["run_dir"])[:, 2]
        assert y.max() > 3.0 and abs(y[-1]) < 0.05                    # moved over (3.5 m) and came back
    if sid == "R9":                                                   # let the oncoming car by, then passed
        assert m["collision_count"] == 0
        st = _states(r["run_dir"])
        t, x, y = st[:, 0], st[:, 1], st[:, 2]
        out = np.nonzero(y > 1.0)[0]
        assert len(out) and y.max() > 3.0 and abs(y[-1]) < 0.05       # out into the oncoming lane and back
        assert t[out[0]] > 9e9 and x[out[0]] < 30.0 - 2.25 - 3.0      # after the oncoming car had gone by (ns)
    if sid == "R7":                                                   # followed, never touched the lead car
        assert m["collision_count"] == 0
        x = _states(r["run_dir"])[:, 1]
        v = _states(r["run_dir"])[:, 3]
        assert ((np.abs(v) < 0.01) & (x > 15.0) & (x < 30.0)).sum() > 50   # stood behind it while it stopped


def test_trajectory_planner_plugin_failure_stops_safely():
    """A plugin that raises is reported as a planning ERROR; the node keeps publishing stop
    trajectories, the vehicle stays still and the run ends with a verdict (no crash, no hang)."""
    plugin = Path(__file__).parent / "plugins" / "broken_planner.py"
    r = run_scenario("B2", OUT / "broken_planner", [f"planning.trajectory_planner.type={plugin}:BrokenPlanner"],
                     False, 42, False, dataflow=REPO_ROOT / "dataflows" / "trajectory_planner.yml")
    m = r["metrics"]
    assert r["outcome"] == "rejected" and r["planning_status"] == "ERROR"
    assert "model checkpoint missing" in r["planning_message"]
    assert m["collision_count"] == 0 and m["max_speed"] < 0.01 and r["dora_exit"] in (0, "0")


def test_solver_failure_safe_stop():
    r, m = _run("fault_solver", overrides=["fault_injection.solver_failure_after=6.0"], record=False)
    assert r["outcome"] in ("timeout", "stopped") and m["collision_count"] == 0
    assert m.get("controller_modes", {}).get("fallback", 0) > 0
    assert m["final_speed"] <= 0.02


def test_planner_silence_safe_stop():
    r, m = _run("fault_planner", overrides=["fault_injection.planner_silence_after=6.0",
                                            "timing.lockstep_wall_timeout=2.0",
                                            "planning.signals.policy=turn_indicators"], record=False)
    assert m["collision_count"] == 0 and m["final_speed"] <= 0.02
    assert m.get("controller_modes", {}).get("fallback", 0) > 0
    # trajectories expired: hazard lights from then on
    assert m["signal_first_hazard_time"] is not None and m["signal_first_hazard_time"] > 6.0
    assert m["signal_final_hazard_lights"] is True


def test_controller_silence_emergency_brake():
    r, m = _run("fault_controller", overrides=["fault_injection.controller_silence_after=6.0",
                                               "timing.lockstep_wall_timeout=1.0", "evaluation.max_sim_time=20.0"],
                record=False)
    assert m["command_timeouts"] >= 1 and m["collision_count"] == 0 and m["final_speed"] <= 0.02


def test_infeasible_scenario_rejected():
    r, m = _run("g1", sid="G1", record=False)
    assert r["passed"] and r["outcome"] == "rejected", r.get("reasons")
    # no plan: hazard lights from the first tick, no turn indicator
    assert m["signal_first_hazard_time"] is not None and m["signal_first_hazard_time"] <= 0.1
    assert m["signal_final_hazard_lights"] is True
    assert m["signal_left_activations"] == 0 and m["signal_right_activations"] == 0


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="GUI needs a display")
def test_gui_matches_headless():
    """Rendering (GUI, real-time pacing) must not change the physics."""
    rh = run_scenario("B2", OUT / "gui_vs_headless" / "headless", [], False, 42, True)
    rg = run_scenario("B2", OUT / "gui_vs_headless" / "gui", ["timing.realtime_factor=4.0"], True, 42, True)
    a, b = _states(rh["run_dir"]), _states(rg["run_dir"])
    n = min(len(a), len(b))
    assert n > 100 and rh["passed"] and rg["passed"]
    assert np.array_equal(a[:n], b[:n])


def test_replay_state_playback_and_command_resimulation():
    """Recording/replay: (a) state playback reproduces the online metrics without physics;
    (b) re-injecting the recorded commands into fresh physics reproduces the recorded states."""
    from doraware.recording.replay import replay_commands, replay_states
    r, m = _run("replay_src")
    run_dir = Path(r["run_dir"])
    s = replay_states(run_dir, plot=True)
    for k in ("final_position_error", "final_yaw_error_deg", "lateral_error_max", "min_clearance_actual"):
        assert s[k] == pytest.approx(m[k], abs=1e-9), k
    c = replay_commands(run_dir)
    assert c["compared_states"] > 100 and c["compared_signal_states"] > 100 and c["identical"], c


def test_planner_crash_restart_recovers():
    """Dora restarts the crashed planner; the scenario manager re-sends the request; the run succeeds."""
    r, m = _run("fault_planner_crash", overrides=["fault_injection.planner_crash_once=true"], record=False)
    _assert_goal(r, m)
    log = (Path(r["run_dir"]) / "dora.log").read_text()
    assert "restarting node after failure" in log and "re-sending the outstanding planning request" in log


def test_manual_drive_in_a_world(tmp_path, monkeypatch):
    """Manual driving end to end, headless: a scripted operator (OperatorInput) drives through the
    teleop node in a prepared world (hand-written CityGML): the vehicle starts in PARK, shifts to
    DRIVE, accelerates along the road, turns, indicates, and ends against a building wall, which the
    free-drive verdict reports. A second run with the same script is identical (lockstep)."""
    import sys
    import yaml
    sys.path.insert(0, str(REPO_ROOT / "tests" / "unit" / "worlds"))
    import plateau_fixture as fx
    from doraware.worlds.cli import prepare
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DORAWARE_WORLDS_PATH", str(tmp_path / "defs"))
    d = fx.definition(fx.make_archive(tmp_path))
    (tmp_path / "defs").mkdir()
    (tmp_path / "defs" / "testworld.yaml").write_text(yaml.safe_dump({k: v for k, v in d.items() if k != "name"}))
    assert prepare("testworld") == 0
    script = ("teleop.script=[{t: 0.0, gear: DRIVE}, {t: 0.5, accelerator: 0.6}, "
              "{t: 3.0, accelerator: 0.3, steering: 0.6, turn_indicator: LEFT}, {t: 12.0, accelerator: 0.0}]")
    runs = []
    for k in range(2):
        r = run_scenario("testworld", OUT / f"manual_world_{k}",
                         [script, "evaluation.max_sim_time=14.0", "simulation.keyboard_operator=false",
                          "timing.realtime_factor=0.0"], False, 42,
                         True, config=REPO_ROOT / "configs" / "drive.yaml",
                         dataflow=REPO_ROOT / "dataflows" / "manual_scripted.yml")
        runs.append(r)
    r, m = runs[0], runs[0]["metrics"]
    assert r["scenario_class"] == "free_drive" and r["outcome"] == "time_limit", r
    assert not r["passed"] and any("building" in x for x in r["reasons"]), r["reasons"]
    assert m["gear_changes"] >= 1 and m["max_speed"] > 1.0
    s = _states(r["run_dir"])
    assert s[:, 1].max() > 3.0 and s[:, 2].max() > 1.0             # drove forward and turned left
    assert r["dora_exit"] in (0, "0")
    s2 = _states(runs[1]["run_dir"])
    end = int(round(r["end_sim_time"] * 1e9))                       # states after the verdict depend on shutdown
    assert runs[1]["end_sim_time"] == r["end_sim_time"]
    assert np.array_equal(s[s[:, 0] <= end], s2[s2[:, 0] <= end])    # deterministic from its inputs


@pytest.mark.parametrize("sid", ["T2", "T4"])
def test_town_drive_among_traffic_and_signals(sid, tmp_path, monkeypatch):
    """The generated town end to end (configs/town.yaml): the lane_follow planner drives a
    route among the town's traffic (a turn; a street through two signalised junctions),
    reaches the goal without a collision, and never crosses a stop line on red (green, or yellow
    when it was too close to stop)."""
    from doraware.interfaces import PlanningRequest, TrafficLights, VehicleState, to_sec
    from doraware.recording.replay import read_topics
    from doraware.worlds.cli import prepare
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    r = run_scenario(sid, OUT / f"town_{sid}", [], False, 42, True, config=REPO_ROOT / "configs" / "town.yaml")
    m = r["metrics"]
    assert r["passed"], r.get("reasons")
    assert r["outcome"] == "goal_reached" and m["collision_count"] == 0
    d = read_topics(Path(r["run_dir"]), {"vehicle_state": VehicleState, "traffic_lights": TrafficLights,
                                         "planning_request": PlanningRequest})
    req = d["planning_request"][0]
    front = req.vehicle.wheel_base + req.vehicle.front_overhang
    lights = {round(to_sec(x.header.stamp), 1): dict(zip(x.lane_id.tolist(), x.state.tolist()))
              for x in d["traffic_lights"]}
    lines = []
    for lid in req.route.lane_ids.tolist():
        c = req.lanes.centerline(req.lanes.index_of(lid))
        u = (c[-1] - c[-2]) / np.linalg.norm(c[-1] - c[-2])
        lines.append((lid, c[-1], u))
    last, cur, crossed = {}, None, {}
    for v in d["vehicle_state"]:
        t = to_sec(v.header.stamp)
        cur = lights.get(round(math.floor(t * 10) / 10, 1), cur)
        x, y, yaw = v.pose.xyyaw()
        f = np.array([x + front * math.cos(yaw), y + front * math.sin(yaw)])
        for lid, p, u in lines:
            if cur is None or lid not in cur:
                continue
            rel = f - p
            ahead = float(rel @ u)
            if abs(u[0] * rel[1] - u[1] * rel[0]) < 3.0 and abs(ahead) < 15.0:
                if lid in last and last[lid] < 0.0 <= ahead:
                    crossed[lid] = cur[lid]
                last[lid] = ahead
    assert crossed and all(s != 3 for s in crossed.values()), crossed     # never on red


def test_town_parking_among_parked_cars(tmp_path, monkeypatch):
    """Parking in the town's lot (configs/town_parking.yaml): the parking pipeline reverses into the
    tight gap of P3 (both neighbouring bays taken) with the town's traffic around the lot."""
    from doraware.worlds.cli import prepare
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    r = run_scenario("P3", OUT / "town_P3", [], False, 42, True, config=REPO_ROOT / "configs" / "town_parking.yaml")
    _assert_goal(r, r["metrics"])
