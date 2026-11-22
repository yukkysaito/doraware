"""Dora node: the sim bridge, i.e. simulation coordinator + simulator backend
(docs/architecture.md §6/§7).

Owns the sim clock. In lockstep mode it waits for the control command of each
controller tick (and the vehicle signal command of each planner tick) before
advancing physics, which makes closed-loop runs deterministic and independent
of host load and rendering. The backend (``simulation.backend``) only advances
the world; it is created through simulation/registry.py. The scene's traffic
(simulation/traffic) is stepped here between chunks, seeing the ego vehicle at
each chunk's start, and handed to the backend as poses."""
from __future__ import annotations

import dataclasses
import math
import os
import time
from typing import Callable, Dict, Optional

import numpy as np

from doraware.core.node import NodeRuntime
from doraware.interfaces import (ControlCommand, ControlDebug, DiagnosticLevel, Gear, PlanningResult,
                                 ScenarioDone, SimulationScene, SimulationState, SimulationStatus, Trajectory,
                                 PerceivedObjects, PlanningRequest, TrafficLights, VehicleSignalCommand)
from doraware.simulation.backend import SimFrame, SimulatorBackend, SimulatorDisconnected, VizFrame
from doraware.simulation.traffic import ego_box, make_traffic
from doraware.simulation.coordinator import StepCoordinator
from doraware.simulation.ground_truth import scene_objects
from doraware.simulation.registry import make_simulator
from doraware.interfaces.sensing import flow_px
from doraware.simulation.sensor_flow import motion_blurred
from doraware.simulation.sensor_lens import lens_camera_image, lens_depth_image
from doraware.simulation.sensor_noise import noisy_camera_image
from doraware.simulation.sensor_optics import LensSurface

INPUTS = {"scene": SimulationScene, "control_command": ControlCommand, "scenario_done": ScenarioDone,
          "trajectory": Trajectory, "control_debug": ControlDebug, "planning_result": PlanningResult,
          "vehicle_signal_command": VehicleSignalCommand, "objects": PerceivedObjects,
          "planning_request": PlanningRequest}


class Bridge:
    def __init__(self, rt: NodeRuntime):
        self.rt = rt
        cfg = rt.cfg
        self.timing = cfg["timing"]
        self.coord = StepCoordinator(self.timing)
        self.lockstep = bool(self.timing["lockstep"])
        self.wall_timeout = float(self.timing["lockstep_wall_timeout"])
        self.stall_warning = float(self.timing["lockstep_stall_warning"])
        self.max_wait = 0.0       # [s, wall] longest lockstep wait after the first command (stalls)
        self.rtf = float(self.timing.get("realtime_factor") or 0.0)
        self.max_sim_time = float(cfg["evaluation"]["max_sim_time"]) + 5.0
        self.gui = os.environ.get("DORAWARE_GUI") == "1"
        self.seed = int(os.environ.get("DORAWARE_SEED", "0") or 0)
        self.sim: Optional[SimulatorBackend] = None
        self.frame: Optional[SimFrame] = None
        self.step = 0
        self.done = False
        self.scene: Optional[SimulationScene] = None
        self.traffic = None       # simulation/traffic: NPC vehicles and pedestrians of the scene's world
        sensors = cfg["simulation"].get("sensors") or {}
        self.sensing = any(bool((sensors.get(k) or {}).get("enabled")) for k in ("lidar", "camera", "radar"))
        cam = sensors.get("camera") or {}
        self.camera_noise = float(cam.get("noise_std", 0.0))       # sensor_noise.py
        self.camera_quality = float(cam.get("quality", 0.85))
        self.lens = (int(cam.get("width", 640)), int(cam.get("height", 360)), math.radians(float(cam.get("fov_deg", 75.0))),
                     [float(c) for c in (cam.get("distortion") or [])])   # sensor_lens.py
        self.noise_rng = np.random.default_rng([self.seed, 0x6E015E])
        env = cfg["simulation"].get("environment") or {}
        self.glass = LensSurface(cam, self.seed, str(env.get("weather", "clear")),   # sensor_optics.py
                                 str(env.get("time_of_day", "day")))
        self.camera_shot = float(cam.get("shot_noise", 0.0))
        self.imu_cfg = dict(sensors.get("imu") or {}) if (sensors.get("imu") or {}).get("enabled") else None
        self.gnss_cfg = dict(sensors.get("gnss") or {}) if (sensors.get("gnss") or {}).get("enabled") else None
        self.imu = self.gnss = None                                 # sensor_inertial.py, made with the scene
        self.flow = None                                            # sensor_flow.py
        dvs = sensors.get("dvs") or {}
        self.dvs = None                                             # sensor_dvs.py
        if dvs.get("enabled"):
            if not cam.get("enabled"):
                raise ValueError("simulation.sensors.dvs needs the camera (simulation.sensors.camera.enabled)")
            from doraware.simulation.sensor_dvs import Dvs
            self.dvs = Dvs(float(dvs.get("threshold", 0.3)))
        self.publish_flow = bool(cam.get("flow"))
        self.motion_blur = float(cam.get("motion_blur", 0.0) or 0.0)   # [s] the shutter (blur along the flow)
        if self.publish_flow or self.motion_blur > 0.0:
            if not (cam.get("enabled") and cam.get("depth") and cam.get("segmentation")):
                raise ValueError("simulation.sensors.camera.flow and motion_blur need the camera with depth and "
                                 "segmentation")
            from doraware.simulation.sensor_flow import FlowCamera
            self.flow = FlowCamera()
        # control commands (keyed by stamp); a silent controller is not waited for again
        self.commands: Dict[int, ControlCommand] = {}
        self.cmd: Optional[ControlCommand] = None
        self.controller_silent = False
        self.expired = False
        self.timeouts = 0
        self.last_seen: Dict[str, tuple] = {}   # input -> (latest stamp, wall time received): timeout reports
        # vehicle signals: latched like on a real vehicle; in lockstep the command of every
        # planner tick is awaited (only if a signal source is wired into this dataflow)
        self.signals_wired = rt.input_connected("vehicle_signal_command")
        self.signal_cmds: Dict[int, VehicleSignalCommand] = {}
        self.signal: Optional[VehicleSignalCommand] = None
        self.signals_silent = False
        # visualization inputs (GUI only)
        self.traj: Optional[Trajectory] = None
        self.debug: Optional[ControlDebug] = None
        self.plan: Optional[PlanningResult] = None
        self.plan_sent = False
        self.objects: Optional[PerceivedObjects] = None
        self.request: Optional[PlanningRequest] = None
        self.lanes_sent = False
        self.shots = sorted(float(x) for x in (cfg["simulation"].get("screenshot_times") or []))
        self.shot_cameras = list(cfg["simulation"].get("screenshot_cameras") or [])   # checked by the backend
        self.shot_hud = bool(cfg["simulation"].get("screenshot_hud", True))
        pose = cfg["simulation"].get("screenshot_pose")         # the free camera's, for screenshots
        self.shot_pose = [float(v) for v in pose] if pose else None
        if self.shot_pose is not None and len(self.shot_pose) != 5:
            raise ValueError("simulation.screenshot_pose: [x, y, z, yaw_deg, pitch_deg] (map frame)")

    # ---------------------------------------------------------- events
    def handle(self, ev) -> None:
        if ev["type"] != "INPUT":
            if ev["type"] == "STOP":
                self.done = True
            return
        iid = ev["id"]
        msg = self.rt.decode(ev)
        stamp = getattr(getattr(msg, "header", None), "stamp", None)
        if stamp is not None:
            self.last_seen[iid] = (int(stamp), time.monotonic())
        if iid == "control_command":
            self.commands[msg.header.stamp] = msg
        elif iid == "vehicle_signal_command":
            self.signal_cmds[msg.header.stamp] = msg
        elif iid == "scenario_done":
            self.done = True
        elif iid == "trajectory":
            self.traj = msg
        elif iid == "control_debug":
            self.debug = msg
        elif iid == "planning_result":
            self.plan, self.plan_sent = msg, False
        elif iid == "scene":
            self.scene = msg
        elif iid == "planning_request":
            self.request, self.lanes_sent = msg, False   # GUI: lane map and route
        elif iid == "objects":
            self.objects = msg       # perception output (optional input): drawn in the GUI

    def pump(self, until: Callable[[], bool], timeout: float) -> bool:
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

    def await_lockstep(self, t: int, received: Callable[[], bool], first: bool, silent: bool, what: str) -> bool:
        """Wait (lockstep) for a producer's message of tick ``t``. The first one waits
        for planning (wall time, not sim time); a producer already declared silent
        is not waited for again. Returns False (and reports once) on a timeout."""
        limit = float(self.timing["planning_wall_timeout"]) if first else self.wall_timeout
        if silent:
            limit = 0.05
        w0 = time.monotonic()
        ok = self.pump(received, limit)
        waited = time.monotonic() - w0
        if not first:      # the first wait includes planning (wall time by design)
            self.max_wait = max(self.max_wait, waited)
            if ok and waited > self.stall_warning:
                self.rt.diagnose(t, DiagnosticLevel.WARN, f"{what} late by {waited:.1f} s (wall): lockstep stall",
                                 step=self.step, waited=waited)
        if not ok and not silent:
            now = time.monotonic()
            seen = {k: {"stamp": v[0], "age_wall": round(now - v[1], 3)} for k, v in sorted(self.last_seen.items())}
            self.rt.diagnose(t, DiagnosticLevel.ERROR, f"{what} timeout (lockstep)", step=self.step, last_seen=seen)
        return ok

    # ---------------------------------------------------------- stepping
    def publish(self) -> None:
        t = self.coord.time_ns(self.step)
        f = self.frame
        self.rt.send("vehicle_state", dataclasses.replace(f.vehicle_state, header=self.rt.header(t, "vehicle_state")))
        self.rt.send("vehicle_signal_status", dataclasses.replace(
            f.signal_status, header=self.rt.header(t, "vehicle_signal_status", frame_id="base_link")))
        if f.operator is not None:                    # controls of the GUI keyboard (manual driving)
            self.rt.send("operator_input", dataclasses.replace(
                f.operator, header=self.rt.header(t, "operator_input", frame_id="base_link")))
        if self.imu is not None:                      # the IMU at every published state
            self.rt.send("imu", self.imu.measure(f.vehicle_state, self.rt.header(t, "imu", frame_id="imu")))
        if self.coord.planner.is_tick(self.step) and self.gnss is not None:
            self.rt.send("gnss_fix", self.gnss.measure(f.vehicle_state, self.rt.header(t, "gnss_fix", frame_id="gnss")))
        if self.coord.planner.is_tick(self.step):     # ground truth in the perception contract
            gt = scene_objects(self.scene, self.rt.header(t, "ground_truth_objects"), self.traffic)
            self.rt.send("ground_truth_objects", gt)
            lights = TrafficLights(header=self.rt.header(t, "traffic_lights"))
            if self.traffic is not None:              # the stop lines' lights (ground truth), empty without
                lights.lane_id, lights.state = self.traffic.lights()
            self.rt.send("traffic_lights", lights)
            depth = lens_depth_image(f.depth_image, *self.lens) if f.depth_image is not None else None
            inst_image = lens_depth_image(f.instance_image, *self.lens) if f.instance_image is not None else None
            fl = None
            if self.flow is not None and depth is not None and inst_image is not None:   # depth, instances, motion
                fl = self.flow.flow(depth, inst_image, gt, t * 1e-9)
            if f.camera_image is not None:
                image = lens_camera_image(f.camera_image, *self.lens, self.camera_quality)   # the optics, then
                if self.motion_blur > 0.0 and fl is not None:   # the shutter (sensor_flow.py), then
                    image = motion_blurred(image, flow_px(fl), self.motion_blur / self.flow.last_dt,
                                           self.camera_quality)
                image = self.glass.apply(image, t * 1e-9, self.camera_quality)   # the glass: flare, dirt, drops
                if self.dvs is not None:                 # (the event camera sees the frames before the noise)
                    ev = self.dvs.events(image, self.rt.header(t, "dvs_events", frame_id="camera"))
                    if ev is not None:
                        self.rt.send("dvs_events", ev)
                image = noisy_camera_image(image, self.camera_noise, self.noise_rng, self.camera_quality,   # the sensor
                                           self.camera_shot, self.glass.gain)
                self.rt.send("camera_image", dataclasses.replace(
                    image, header=self.rt.header(t, "camera_image", frame_id="camera")))
            if inst_image is not None:
                self.rt.send("instance_image", dataclasses.replace(
                    inst_image, header=self.rt.header(t, "instance_image", frame_id="camera")))
            if fl is not None and self.publish_flow:
                self.rt.send("flow_image", dataclasses.replace(fl, header=self.rt.header(t, "flow_image", frame_id="camera")))
            if f.segmentation_image is not None:       # exact, like the depth
                self.rt.send("segmentation_image", dataclasses.replace(
                    lens_depth_image(f.segmentation_image, *self.lens),
                    header=self.rt.header(t, "segmentation_image", frame_id="camera")))
            if depth is not None:                      # exact (no noise model for depth)
                self.rt.send("depth_image", dataclasses.replace(
                    depth, header=self.rt.header(t, "depth_image", frame_id="camera")))
            if f.point_cloud is not None:             # sensors measure at the planner rate
                self.rt.send("lidar_points", dataclasses.replace(
                    f.point_cloud, header=self.rt.header(t, "lidar_points", frame_id="lidar")))
            if f.radar_scan is not None:
                self.rt.send("radar_scan", dataclasses.replace(
                    f.radar_scan, header=self.rt.header(t, "radar_scan", frame_id="radar")))
        self.rt.send("sim_status", SimulationStatus(
            header=self.rt.header(t, "sim_status"), state=SimulationState.RUNNING, step_count=self.step,
            physics_dt=self.coord.dt, collision_count=f.contacts, collision_objects=",".join(f.contact_names),
            step_wall_time=f.step_wall_time, command_timeouts=self.timeouts, max_lockstep_wait=self.max_wait,
            ground_misses=f.ground_misses))

    def _inertial_sensors(self) -> None:
        """The IMU and GNSS of the run (their own seeded streams), GNSS in the scene's world."""
        from doraware.simulation.sensor_inertial import Gnss, Imu
        if self.imu_cfg is not None:
            self.imu = Imu(self.imu_cfg, np.random.default_rng([self.seed, 0x1B0]))
        if self.gnss_cfg is not None:
            origin = (0.0, 0.0, 0.0)
            if self.scene.world:
                from doraware.worlds.registry import require_world
                _, man = require_world(self.scene.world)
                origin = (man.origin_lat, man.origin_lon, man.origin_height)
            self.gnss = Gnss(self.gnss_cfg, origin, np.random.default_rng([self.seed, 0x6A55]))

    def select_command(self) -> ControlCommand:
        t = self.coord.time_ns(self.step)
        if self.coord.needs_command(self.step):
            if self.lockstep:
                ok = self.await_lockstep(t, lambda: t in self.commands, self.cmd is None, self.controller_silent,
                                         "control command")
                if not ok:
                    self.timeouts += 1   # any late/missing command breaks lockstep: reported, fails nominal runs
                self.controller_silent = not ok
            else:
                self.drain()
            if t in self.commands:
                self.cmd = self.commands.pop(t)
            elif not self.lockstep and self.commands:
                self.cmd = self.commands.pop(max(self.commands))
            self.commands = {k: v for k, v in self.commands.items() if k > t}
        if self.cmd is None or t > self.cmd.valid_until:
            if self.cmd is not None and not self.expired:
                self.timeouts += 1
                self.rt.diagnose(t, DiagnosticLevel.ERROR, "control command expired: emergency braking")
            self.expired = True
            return ControlCommand(target_acceleration=0.0, target_steering_angle=self.frame.vehicle_state.steering_angle,
                                  gear_request=Gear.NONE, emergency_stop=True)
        self.expired = False
        return self.cmd

    def select_signals(self) -> Optional[VehicleSignalCommand]:
        """Signal command to latch before stepping (None = keep). In lockstep, the
        command of each planner tick is awaited like a control command."""
        t = self.coord.time_ns(self.step)
        if self.signals_wired and self.lockstep and self.coord.planner.is_tick(self.step):
            ok = self.await_lockstep(t, lambda: t in self.signal_cmds, self.signal is None, self.signals_silent,
                                     "vehicle signal command")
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

    # ---------------------------------------------------------- GUI
    def send_viz(self) -> None:
        if self.sim.headless:
            return
        info: Dict[str, object] = {"scenario": self.scene.scenario_id if self.scene else ""}
        path, path_gear = None, ()
        if self.plan is not None:
            info["planning"] = self.plan.status.name
            if not self.plan_sent:
                path = list(zip(self.plan.path.x.tolist(), self.plan.path.y.tolist()))
                path_gear = self.plan.path.gear.tolist()
                self.plan_sent = True
        c = self.cmd
        if c is not None:
            info.update(cmd_accel=c.target_acceleration, cmd_steer=c.target_steering_angle,
                        gear_request=int(c.gear_request), emergency=bool(c.emergency_stop) or self.expired)
        d = self.debug
        if d is not None:
            info.update(mode=d.mode, solver=d.solver_status, solve_ms=d.solve_time * 1e3,
                        lateral_error=d.lateral_error, heading_error=d.heading_error)
        lanes = None
        if self.request is not None and not self.lanes_sent:
            lanes, self.lanes_sent = self.request.lanes, True
        self.sim.send_viz(VizFrame(
            lanes=lanes, route_lane_ids=self.request.route.lane_ids.tolist() if self.request is not None else [],
            planned=list(zip(self.traj.x.tolist(), self.traj.y.tolist())) if self.traj is not None else [],
            predicted=list(zip(d.predicted_x.tolist(), d.predicted_y.tolist())) if d is not None else [],
            path=path, path_gear=path_gear, info=info, objects=self.objects))
        self.objects = None

    def maybe_screenshot(self) -> None:
        if self.sim.headless:
            return
        t = self.step * self.coord.dt
        while self.shots and t >= self.shots[0]:
            ts = self.shots.pop(0)
            for name in self.shot_cameras:
                path = os.path.join(self.rt.run_dir or ".", f"screenshot_{ts:05.1f}s_{name}.png")
                self.sim.screenshot(path, name, self.shot_hud, self.shot_pose if name == "free" else None)

    def stopped_by_user(self) -> None:
        """The user closed the GUI window (the simulator exited normally): report
        STOPPED (the evaluator ends the run) and stop stepping. Any other loss of
        the simulator stays an error."""
        t = self.coord.time_ns(self.step)
        self.rt.log.info("simulator window closed at t=%.2f s: stopping", self.step * self.coord.dt)
        self.rt.send("sim_status", SimulationStatus(
            header=self.rt.header(t, "sim_status"), state=SimulationState.STOPPED, step_count=self.step,
            physics_dt=self.coord.dt, collision_count=self.frame.contacts,
            collision_objects=",".join(self.frame.contact_names), command_timeouts=self.timeouts,
            max_lockstep_wait=self.max_wait, ground_misses=self.frame.ground_misses))
        self.rt.diagnose(t, DiagnosticLevel.OK, "simulator window closed by the user")
        # keep serving inputs until the evaluator has answered (Dora shared-memory payloads)
        self.pump(lambda: False, 30.0)

    # ---------------------------------------------------------- main loop
    def run(self) -> None:
        self.pump(lambda: self.scene is not None, 600.0)
        if self.scene is None:
            self.rt.log.error("no scene received")
            return
        delay = float(self.rt.cfg["fault_injection"].get("simulator_start_delay") or 0.0)
        if delay > 0:
            time.sleep(delay)    # fault injection: a slow simulator start (e.g. GUI) must not change results
        self.sim = make_simulator(self.rt.cfg, physics_hz=self.coord.physics_hz, gui=self.gui,
                                  log_path=os.path.join(self.rt.run_dir or ".", "simulator.log"))
        try:
            unknown = [c for c in self.shot_cameras if c not in self.sim.cameras]
            if self.shots and unknown:
                raise ValueError(f"simulation.screenshot_cameras: unknown {unknown}; available {list(self.sim.cameras)}")
            env = self.rt.cfg["simulation"].get("environment") or {}
            self.traffic = make_traffic(self.scene, weather=str(env.get("weather", "clear")))
            self._inertial_sensors()
            self.frame = self.sim.reset(self.scene, self.seed, self.traffic.agents() if self.traffic else None)
            if self.sensing:      # the sensors' first measurements (t = 0): consumers wait for every tick's
                self.frame = self.sim.step(0, ControlCommand(), None, None, True)
            self.publish()
            wall0 = time.monotonic()
            while not self.done:
                cmd = self.select_command()
                signals = self.select_signals()
                if self.done:
                    break
                n = self.coord.chunk(self.step)
                traffic = None
                if self.traffic is not None:     # the traffic moves on, seeing the ego at the chunk's start
                    self.traffic.step(n * self.coord.dt, ego_box(self.frame.vehicle_state, self.scene.vehicle))
                    traffic = self.traffic.frame()
                try:
                    sense = self.sensing and self.coord.planner.is_tick(self.step + n)
                    self.frame = self.sim.step(n, cmd, signals, traffic, sense)
                    self.step += n
                    if self.coord.publishes_state(self.step):
                        self.publish()
                    if self.coord.sends_viz(self.step):
                        self.send_viz()
                        self.maybe_screenshot()
                except SimulatorDisconnected:
                    if not self.sim.closed_by_user():
                        raise              # a crash: the run ends as "aborted" (evaluator: input closed)
                    self.stopped_by_user()
                    break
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
