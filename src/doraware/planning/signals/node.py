"""Dora node: VehicleSignalCommand (turn indicators, hazard lights) at planner_hz.

It runs on the planner ticks of the sim clock (derived from VehicleState
stamps). Lockstep: like the controller, it first waits for the trajectory of
the latest planner tick at or before t, so the decision does not depend on
message arrival order. The sim bridge waits for this command in turn."""
from __future__ import annotations

from doraware.core.clock import TickSchedule, ns_to_step, step_to_ns
from doraware.core.node import NodeRuntime
from doraware.interfaces import DiagnosticLevel, Trajectory, VehicleSignalCommand, VehicleState
from doraware.planning.signals.decider import SignalDecider, SignalParams

INPUTS = {"vehicle_state": VehicleState, "trajectory": Trajectory}


def main() -> None:
    rt = NodeRuntime("signal_decider", INPUTS)
    timing = rt.cfg["timing"]
    physics_hz = float(timing["physics_hz"])
    ticks = TickSchedule(physics_hz, float(timing["planner_hz"]))
    lockstep = bool(timing["lockstep"])
    wall_timeout = float(timing["lockstep_wall_timeout"])
    decider = SignalDecider(SignalParams.from_config(rt.cfg))
    latest_traj_stamp = -1
    starved = False
    last = None

    def take(ev) -> None:
        nonlocal latest_traj_stamp
        traj = rt.decode(ev)
        latest_traj_stamp = max(latest_traj_stamp, traj.header.stamp)
        decider.on_trajectory(traj)

    for ev in rt.events():
        if ev["type"] != "INPUT":
            continue
        if ev["id"] == "trajectory":
            take(ev)
            continue
        state: VehicleState = rt.decode(ev)
        t_ns = state.header.stamp
        step = ns_to_step(t_ns, physics_hz)
        if not ticks.is_tick(step):
            continue
        need = step_to_ns(step, physics_hz)
        if lockstep and not starved:
            while latest_traj_stamp < need:
                first = latest_traj_stamp < 0   # the first trajectory waits for planning (wall time)
                got, _ = rt.wait_for(lambda e: e["id"] == "trajectory",
                                     float(timing["planning_wall_timeout"]) if first else wall_timeout)
                if got is None:
                    starved = True   # trajectories stopped: decide from what we have (expired -> hazard)
                    rt.diagnose(t_ns, DiagnosticLevel.ERROR, "trajectory barrier timeout: planning silent",
                                required_stamp=need)
                    break
                take(got)
        d = decider.step(state, t_ns)
        rt.send("vehicle_signal_command", VehicleSignalCommand(
            header=rt.header(t_ns, "vehicle_signal_command", frame_id="base_link"),
            turn_indicator=d.turn_indicator, hazard_lights=d.hazard_lights))
        if (d.turn_indicator, d.hazard_lights) != last:
            last = (d.turn_indicator, d.hazard_lights)
            rt.diagnose(t_ns, DiagnosticLevel.OK,
                        f"signals: turn {d.turn_indicator.name}, hazard {'on' if d.hazard_lights else 'off'}",
                        turn_indicator=d.turn_indicator.name, hazard_lights=d.hazard_lights,
                        hazard_reason=d.hazard_reason, lateral_offset=d.lateral_offset)


if __name__ == "__main__":
    main()
