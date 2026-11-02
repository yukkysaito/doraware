"""Dora node: simulation coordinator + Godot bridge (architecture §6/§7).

Owns the sim clock. In lockstep mode it waits for the control command of each
controller tick before advancing physics, which makes closed-loop runs
deterministic and independent of host load and rendering."""
from __future__ import annotations

import os
import time
from typing import Optional

from doraware.interfaces import (ControlCommand, ControlDebug, DiagnosticLevel, Gear, PlanningResult,
                                   ScenarioDone, SimulationScene, SimulationState, SimulationStatus, Trajectory,
                                   VehicleSignalCommand)
from doraware.simulation.coordinator import StepCoordinator
from doraware.simulation.godot.frame import state_to_signal_status, state_to_vehicle_state
from doraware.simulation.godot.client import GodotSimulator
from doraware.core.node import NodeRuntime

INPUTS = {"scene": SimulationScene, "control_command": ControlCommand, "scenario_done": ScenarioDone,
          "trajectory": Trajectory, "control_debug": ControlDebug, "planning_result": PlanningResult,
          "vehicle_signal_command": VehicleSignalCommand}


class Bridge:
    def __init__(self, rt: NodeRuntime):
        self.rt = rt
        cfg = rt.cfg
        self.timing = cfg["timing"]
        self.coord = StepCoordinator(self.timing)
        self.lockstep = bool(self.timing["lockstep"])
        self.wall_timeout = float(self.timing["lockstep_wall_timeout"])
        self.rtf = float(self.timing.get("realtime_factor") or 0.0)
        self.max_sim_time = float(cfg["evaluation"]["max_sim_time"]) + 5.0
        self.sim_cfg = dict(cfg["simulator"])
        if os.environ.get("DORAWARE_GUI") == "1":
            self.sim_cfg["headless"] = False
        self.actuator = dict(cfg["actuator"])
        self.seed = int(os.environ.get("DORAWARE_SEED", "0") or 0)
        self.sim: Optional[GodotSimulator] = None
        self.step = 0
        self.cmd: Optional[ControlCommand] = None
        self.commands = {}
        self.done = False
        self.traj: Optional[Trajectory] = None
        self.debug: Optional[ControlDebug] = None
        self.path = None
        self.timeouts = 0
        self.contacts = 0
        self.last_state = None
        self.scene: Optional[SimulationScene] = None
        self.controller_silent = False
        # vehicle signals: latched like on a real vehicle; in lockstep the command of every
        # planner tick is awaited (only if a signal source is wired into this dataflow)
        self.signals_wired = rt.input_connected("vehicle_signal_command")
        self.signal_cmds = {}
        self.signal: Optional[VehicleSignalCommand] = None
        self.signals_silent = False
        self.shots = sorted(float(x) for x in (self.sim_cfg.get("screenshot_times") or []))
        self.shots_done = []

    # ---------------------------------------------------------- events
    def handle(self, ev) -> None:
        if ev["type"] != "INPUT":
            if ev["type"] == "STOP":
                self.done = True
            return
        iid = ev["id"]
        msg = self.rt.decode(ev)
        if iid == "control_command":
            self.commands[msg.header.stamp] = msg
        elif iid == "scenario_done":
            self.done = True
        elif iid == "trajectory":
            self.traj = msg
        elif iid == "control_debug":
            self.debug = msg
        elif iid == "planning_result":
            self.path = msg.path if msg.success else None
        elif iid == "scene":
            self.scene = msg
        elif iid == "vehicle_signal_command":
            self.signal_cmds[msg.header.stamp] = msg

    def pump(self, until, timeout: float) -> bool:
        """Process events until ``until()`` is true. False on wall timeout."""
        deadline = time.monotonic() + timeout
        while not until() and not self.done:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            ev = self.rt.next(timeout=remaining)
            if ev is None:
                self.done = True
                break
            if ev["type"] == "TIMEOUT":
                return False
            self.handle(ev)
        return True

    def drain(self) -> None:
        while True:
            ev = self.rt.next(timeout=0.0)
            if ev is None or ev["type"] == "TIMEOUT":
                return
            self.handle(ev)

    # ---------------------------------------------------------- stepping
    def publish(self) -> None:
        t = self.coord.time_ns(self.step)
        vs = state_to_vehicle_state(self.last_state, self.rt.header(t, "vehicle_state"))
        self.rt.send("vehicle_state", vs)
        self.rt.send("vehicle_signal_status", state_to_signal_status(
            self.last_state, self.rt.header(t, "vehicle_signal_status", frame_id="base_link")))
        self.contacts = int(self.last_state.get("contacts", 0))
        self.rt.send("sim_status", SimulationStatus(
            header=self.rt.header(t, "sim_status"), state=SimulationState.RUNNING, step_count=self.step,
            physics_dt=self.coord.dt, collision_count=self.contacts,
            collision_objects=",".join(self.last_state.get("contact_names", [])),
            step_wall_time=float(self.last_state.get("step_wall_time", 0.0)), command_timeouts=self.timeouts))

    def select_command(self) -> ControlCommand:
        t = self.coord.time_ns(self.step)
        if self.coord.needs_command(self.step):
            if self.lockstep:
                # the first command waits for planning (wall time, not sim time)
                limit = float(self.timing["planning_wall_timeout"]) if self.cmd is None else self.wall_timeout
                if self.controller_silent:
                    limit = 0.05   # controller already declared unresponsive: do not stall the simulation
                ok = self.pump(lambda: t in self.commands, limit)
                if not ok:
                    self.timeouts += 1   # any late/missing command breaks lockstep: reported, fails nominal runs
                if not ok and not self.controller_silent:
                    self.rt.diagnose(t, DiagnosticLevel.ERROR, "control command timeout (lockstep)", step=self.step)
                self.controller_silent = not ok
            else:
                self.drain()
            if t in self.commands:
                self.cmd = self.commands.pop(t)
            elif not self.lockstep and self.commands:
                self.cmd = self.commands.pop(max(self.commands))
            self.commands = {k: v for k, v in self.commands.items() if k > t}
        if self.cmd is None or t > self.cmd.valid_until:
            if self.cmd is not None and not getattr(self, "_expired", False):
                self.timeouts += 1
                self.rt.diagnose(t, DiagnosticLevel.ERROR, "control command expired: emergency braking")
            self._expired = True
            return ControlCommand(target_acceleration=0.0, target_steering_angle=float(
                self.last_state.get("steer", 0.0)), gear_request=Gear.NONE, emergency_stop=True)
        self._expired = False
        return self.cmd

    def select_signals(self) -> Optional[VehicleSignalCommand]:
        """Signal command to latch before stepping (None = keep). In lockstep, the
        command of each planner tick is awaited like a control command."""
        t = self.coord.time_ns(self.step)
        if self.signals_wired and self.lockstep and self.coord.planner.is_tick(self.step):
            limit = float(self.timing["planning_wall_timeout"]) if self.signal is None else self.wall_timeout
            if self.signals_silent:
                limit = 0.05   # already declared unresponsive: do not stall the simulation
            ok = self.pump(lambda: t in self.signal_cmds, limit)
            if not ok and not self.signals_silent:
                self.rt.diagnose(t, DiagnosticLevel.ERROR, "vehicle signal command timeout (lockstep)", step=self.step)
            self.signals_silent = not ok
        due = [k for k in self.signal_cmds if k <= t or not self.lockstep]
        if not due:
            return None
        cmd = self.signal_cmds[max(due)]
        self.signal_cmds = {k: v for k, v in self.signal_cmds.items() if k not in due}
        changed = self.signal is None or (cmd.turn_indicator, cmd.hazard_lights) != (
            self.signal.turn_indicator, self.signal.hazard_lights)
        self.signal = cmd
        return cmd if changed else None

    def send_viz(self) -> None:
        if self.sim_cfg.get("headless", True):
            return
        planned = list(zip(self.traj.x.tolist(), self.traj.y.tolist())) if self.traj is not None else []
        predicted = list(zip(self.debug.predicted_x.tolist(), self.debug.predicted_y.tolist())) \
            if self.debug is not None else []
        path = list(zip(self.path.x.tolist(), self.path.y.tolist())) if self.path is not None else []
        c = self.cmd
        text = (f"t={self.step * self.coord.dt:6.2f}s  cmd a={c.target_acceleration:+.2f} "
                f"steer={c.target_steering_angle:+.3f} gear={Gear(c.gear_request).name}" if c else "no command")
        if self.debug is not None:
            text += f"\nmpc {self.debug.mode} {self.debug.solver_status} {self.debug.solve_time * 1e3:.1f} ms " \
                    f"lat={self.debug.lateral_error:+.3f} head={self.debug.heading_error:+.3f}"
        self.sim.send_viz(planned=planned, predicted=predicted, path=path, text=text)

    def maybe_screenshot(self) -> None:
        if self.sim_cfg.get("headless", True):
            return
        t = self.step * self.coord.dt
        for ts in list(self.shots):
            if t >= ts:
                self.shots.remove(ts)
                cam = len(self.shots_done) % 2
                path = os.path.join(self.rt.run_dir or ".", f"screenshot_{ts:05.1f}s_{'top' if cam == 0 else 'chase'}.png")
                self.sim.screenshot(path, cam)
                self.shots_done.append(path)

    def run(self) -> None:
        self.pump(lambda: self.scene is not None, 600.0)
        if self.scene is None:
            self.rt.log.error("no scene received")
            return
        log_path = os.path.join(self.rt.run_dir or ".", "godot.log")
        self.sim = GodotSimulator(self.sim_cfg, log_path=log_path, physics_hz=self.coord.physics_hz)
        try:
            self.last_state = self.sim.reset(self.scene, self.actuator, self.coord.physics_hz, self.seed)
            self.publish()
            wall0 = time.monotonic()
            while not self.done:
                cmd = self.select_command()
                signals = self.select_signals()
                if self.done:
                    break
                n = self.coord.chunk(self.step)
                self.last_state = self.sim.step(n, cmd.target_acceleration, cmd.target_steering_angle,
                                                int(cmd.gear_request), bool(cmd.emergency_stop), signals)
                self.step += n
                if self.coord.publishes_state(self.step):
                    self.publish()
                if self.coord.sends_viz(self.step):
                    self.send_viz()
                    self.maybe_screenshot()
                if self.rtf > 0:
                    lag = self.step * self.coord.dt / self.rtf - (time.monotonic() - wall0)
                    if lag > 0:
                        time.sleep(lag)
                if self.step * self.coord.dt > self.max_sim_time:
                    self.rt.diagnose(self.coord.time_ns(self.step), DiagnosticLevel.ERROR, "max sim time reached")
                    break
        finally:
            self.sim.close()
            self.rt.log.info("simulation stopped at step %d (t=%.2f s)", self.step, self.step * self.coord.dt)


def main() -> None:
    rt = NodeRuntime("sim_bridge", INPUTS)
    Bridge(rt).run()


if __name__ == "__main__":
    main()
