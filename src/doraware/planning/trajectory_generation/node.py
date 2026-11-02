"""Dora node: GeometricPath -> time-based Trajectory windows at planner_hz.

Lockstep: on every planner tick (sim clock, derived from VehicleState
stamps) it publishes the window starting at that tick. At the first tick it
waits for the PlanningResult (planning is not sim time)."""
from __future__ import annotations


from doraware.core.clock import TickSchedule, ns_to_step
from doraware.interfaces import (DiagnosticLevel, PlanningRequest, PlanningResult, Trajectory, VehicleState,
                                   to_ns, to_sec)
from doraware.planning.trajectory_generation.generator import TrajectoryGenerator
from doraware.core.node import NodeRuntime

INPUTS = {"planning_request": PlanningRequest, "planning_result": PlanningResult, "vehicle_state": VehicleState}


def main() -> None:
    rt = NodeRuntime("trajectory_generator", INPUTS)
    timing = rt.cfg["timing"]
    physics_hz = float(timing["physics_hz"])
    ticks = TickSchedule(physics_hz, float(timing["planner_hz"]))
    silence_after = rt.cfg["fault_injection"].get("planner_silence_after")
    plan_wait = float(timing["planning_wall_timeout"])
    request = None
    gen = None
    have_result = False
    status_sent = False
    current_t = [0]
    current_steer = [None]   # measured steering: the start hold rotates the wheels from here
    gave_up = False

    def on_event(ev):
        nonlocal request, gen, have_result
        msg = rt.decode(ev)
        if ev["id"] == "planning_request":
            request = msg
            gen = TrajectoryGenerator(rt.cfg["planning"]["trajectory_generation"], timing, msg.vehicle)
        elif ev["id"] == "planning_result":
            if gen is None:
                rt.log.error("planning result before request")
                return
            gen.on_planning_result(msg, request.map, plan_start_ns=current_t[0], initial_steering=current_steer[0])
            have_result = True
        return msg

    for ev in rt.events():
        if ev["type"] != "INPUT":
            continue
        if ev["id"] != "vehicle_state":
            on_event(ev)
            continue
        state: VehicleState = rt.decode(ev)
        t_ns = state.header.stamp
        current_t[0] = t_ns
        current_steer[0] = float(state.steering_angle)
        if not ticks.is_tick(ns_to_step(t_ns, physics_hz)):
            continue
        if silence_after is not None and to_sec(t_ns) >= float(silence_after):
            continue  # fault injection: the planning pipeline went silent
        while not have_result and not gave_up:
            got, timed_out = rt.wait_for(lambda e: e["id"] in ("planning_request", "planning_result"), plan_wait)
            if got is None:
                rt.diagnose(t_ns, DiagnosticLevel.ERROR, "no planning result (timeout)" if timed_out else "closed",
                            output="trajectory_status")
                gave_up = True   # do not block every later tick; the controller stops safely
                break
            on_event(got)
        if gen is None:
            continue
        traj = gen.trajectory_at(t_ns)
        if traj is None:
            traj = Trajectory(start_time=t_ns, time_step=float(timing["trajectory_time_step"]),
                              valid_until=t_ns + to_ns(float(timing["trajectory_validity"])))
        traj.header = rt.header(t_ns, "trajectory")
        rt.send("trajectory", traj)
        if not status_sent:
            info = gen.diagnostics()
            info["trajectory_ok"] = gen.ok
            if gen.profile is not None:
                info["plan_start_time"] = gen.plan_start_ns * 1e-9
                info["plan_duration"] = gen.profile.duration
            level = DiagnosticLevel.OK if gen.ok or not gen.planning_status == 1 else DiagnosticLevel.ERROR
            rt.diagnose(t_ns, level, str(info.get("message", "")), output="trajectory_status",
                        **{k: v for k, v in info.items() if k != "message"})
            status_sent = True


if __name__ == "__main__":
    main()
