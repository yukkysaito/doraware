"""Dora node: MPC trajectory follower at controller_hz (sim clock).

Lockstep barrier: before computing the command of tick t it waits for the
trajectory of the latest planner tick <= t, so the result does not depend on
message arrival order."""
from __future__ import annotations

import time

from doraware.core.clock import TickSchedule, ns_to_step, step_to_ns
from doraware.control.follower import TrajectoryFollower
from doraware.interfaces import (DiagnosticLevel, SimulationScene, Trajectory, VehicleState, to_sec)
from doraware.core.node import NodeRuntime

INPUTS = {"scene": SimulationScene, "vehicle_state": VehicleState, "trajectory": Trajectory}


def main() -> None:
    rt = NodeRuntime("controller", INPUTS)
    timing = rt.cfg["timing"]
    physics_hz = float(timing["physics_hz"])
    ctrl_ticks = TickSchedule(physics_hz, float(timing["controller_hz"]))
    plan_ticks = TickSchedule(physics_hz, float(timing["planner_hz"]))
    lockstep = bool(timing["lockstep"])
    wall_timeout = float(timing["lockstep_wall_timeout"])
    silence_after = rt.cfg["fault_injection"].get("controller_silence_after")
    follower = None
    latest_traj_stamp = -1
    starved = False

    def take(ev):
        nonlocal follower, latest_traj_stamp
        msg = rt.decode(ev)
        if ev["id"] == "scene":
            follower = TrajectoryFollower(rt.cfg, msg.vehicle)
        elif ev["id"] == "trajectory":
            latest_traj_stamp = max(latest_traj_stamp, msg.header.stamp)
            if follower is not None:
                follower.on_trajectory(msg)
        return msg

    for ev in rt.events():
        if ev["type"] != "INPUT":
            continue
        if ev["id"] != "vehicle_state":
            take(ev)
            continue
        state: VehicleState = rt.decode(ev)
        t_ns = state.header.stamp
        step = ns_to_step(t_ns, physics_hz)
        if not ctrl_ticks.is_tick(step):
            continue
        if follower is None:
            got, _ = rt.wait_for(lambda e: e["id"] == "scene", wall_timeout)
            if got is None:
                rt.diagnose(t_ns, DiagnosticLevel.ERROR, "no scene / vehicle parameters")
                continue
            take(got)
        need = step_to_ns(plan_ticks.last_tick(step), physics_hz)
        if lockstep and not starved:
            while latest_traj_stamp < need:
                first = latest_traj_stamp < 0   # the first trajectory waits for planning (wall time)
                got, timed_out = rt.wait_for(lambda e: e["id"] == "trajectory",
                                             float(timing["planning_wall_timeout"]) if first else wall_timeout)
                if got is None:
                    starved = True   # planner silent: stop waiting, trajectories will expire -> safe stop
                    rt.diagnose(t_ns, DiagnosticLevel.ERROR, "trajectory barrier timeout: planner silent",
                                required_stamp=need)
                    break
                take(got)
        if silence_after is not None and to_sec(t_ns) >= float(silence_after):
            continue  # fault injection: controller silent
        w0 = time.perf_counter()
        cmd, dbg = follower.step(state, t_ns)
        wall = time.perf_counter() - w0
        cmd.header = rt.header(t_ns, "control_command", frame_id="base_link")
        dbg.header = rt.header(t_ns, "control_debug")
        dbg.compute_time = wall
        rt.send("control_command", cmd)
        rt.send("control_debug", dbg)
        if wall > 1.0 / float(timing["controller_hz"]):
            rt.diagnose(t_ns, DiagnosticLevel.WARN, "controller step exceeded its period (wall)", wall_time=wall)


if __name__ == "__main__":
    main()
