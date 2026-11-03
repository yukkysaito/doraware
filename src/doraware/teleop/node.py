"""Dora node: manual driving. ``OperatorInput`` -> ``ControlCommand`` + ``VehicleSignalCommand``.

Takes the place of the planning and control nodes (``dataflows/manual.yml``):
the vehicle gets the same commands, on the same ticks, as from the controller
and the signal decider, so the simulator, the recording and the evaluation are
unchanged. The operator input comes from any device node publishing
``OperatorInput`` (the simulator GUI's keyboard on ``sim_bridge/operator_input``,
or a script: ``doraware.teleop.scripted``).

Lockstep: before each controller tick ``t`` the node waits for the operator
input stamped ``t`` (``InputBarrier``), so a recorded run replays exactly from
its inputs. Control commands (with a ``ControlDebug`` of mode ``manual``) are
published at ``controller_hz``, signal commands at ``planner_hz``.
"""
from __future__ import annotations

from typing import Optional

from doraware.core.clock import RateClock
from doraware.core.lockstep import InputBarrier
from doraware.core.node import NodeRuntime
from doraware.interfaces import (ControlDebug, DiagnosticLevel, OperatorInput, SimulationScene, VehicleSignalCommand,
                                 VehicleState)
from doraware.teleop.driver import TeleopDriver, TeleopParams

INPUTS = {"scene": SimulationScene, "vehicle_state": VehicleState, "operator_input": OperatorInput}


def main() -> None:
    rt = NodeRuntime("teleop", INPUTS)
    timing = rt.cfg["timing"]
    if not rt.input_connected("operator_input"):
        raise ValueError("teleop: no operator_input is connected in the dataflow")
    control_ticks = RateClock(timing, "controller_hz")
    signal_ticks = RateClock(timing, "planner_hz")
    params = TeleopParams.from_config(rt.cfg["teleop"]["driver"])
    validity = float(timing["command_validity"])
    act = rt.cfg["vehicle"]["actuator"]
    if act.get("jerk_limit") is not None and float(act["jerk_limit"]) <= 0.0:   # fail at start-up, not at the scene
        raise ValueError(f"vehicle.actuator.jerk_limit must be > 0 (or null for none), got {act['jerk_limit']}")
    shift_timing = dict(actuator_dead_time=float(act.get("acceleration_dead_time") or 0.0),
                        actuator_time_constant=float(act.get("acceleration_time_constant") or 0.0),
                        gear_shift_time=float(act.get("gear_shift_time") or 0.0),
                        actuator_jerk_limit=act.get("jerk_limit"))     # null: no jerk limit
    driver: Optional[TeleopDriver] = None
    latest: Optional[OperatorInput] = None
    active = None

    def on_operator(msg: OperatorInput) -> None:
        nonlocal latest
        latest = msg

    # no planning before the first operator input: a silent device is a fault after the normal timeout
    operator = InputBarrier(rt, "operator_input", on_operator, timing,
                            first_timeout=float(timing["lockstep_wall_timeout"]))

    for ev in rt.events():
        if ev["type"] != "INPUT":
            continue
        if operator.accepts(ev):
            operator.take(ev)
            continue
        if ev["id"] == "scene":
            driver = TeleopDriver(params, rt.decode(ev).vehicle, **shift_timing)
            continue
        state: VehicleState = rt.decode(ev)
        t_ns = state.header.stamp
        if not control_ticks.is_tick(t_ns):
            continue
        if driver is None:
            got, _ = rt.wait_for(lambda e: e["id"] == "scene", float(timing["lockstep_wall_timeout"]))
            if got is None:
                rt.diagnose(t_ns, DiagnosticLevel.ERROR, "no scene / vehicle parameters")
                continue
            driver = TeleopDriver(params, rt.decode(got).vehicle, **shift_timing)
        operator.wait(t_ns, t_ns)       # starved: the input goes stale and the driver brakes to a stop
        cmd, sig = driver.command(latest, state, t_ns, validity)
        cmd.header = rt.header(t_ns, "control_command", frame_id="base_link")
        rt.send("control_command", cmd)
        rt.send("control_debug", ControlDebug(header=rt.header(t_ns, "control_debug"), mode="manual",
                                              solver_status="operator" if latest is not None and latest.active
                                              else "no operator"))
        if signal_ticks.is_tick(t_ns):
            sig = sig or VehicleSignalCommand()
            sig.header = rt.header(t_ns, "vehicle_signal_command", frame_id="base_link")
            rt.send("vehicle_signal_command", sig)
        now_active = bool(latest is not None and latest.active)
        if now_active != active:
            active = now_active
            rt.diagnose(t_ns, DiagnosticLevel.OK if active else DiagnosticLevel.WARN,
                        f"operator {'in control' if active else 'not in control: braking to a stop'}"
                        + (f" ({latest.device})" if latest is not None and latest.device else ""))


if __name__ == "__main__":
    main()
