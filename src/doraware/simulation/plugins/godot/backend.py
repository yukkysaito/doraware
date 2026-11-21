"""Godot backend: :class:`SimulatorBackend` on top of the Godot process client.

Converts between interface types (map frame) and the Godot protocol
(docs/architecture.md §7) with the functions of ``frame.py``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import doraware.simulation.plugins.godot.frame as gf
from doraware.interfaces import ControlCommand, SimulationScene, VehicleSignalCommand
from doraware.simulation.backend import SimFrame, TrafficAgents, TrafficFrame, VizFrame
from doraware.simulation.plugins.godot.client import GodotSimulator
from doraware.simulation.sensor_lens import has_distortion, render_size


def to_frame(state: Dict[str, Any]) -> SimFrame:
    """Godot ``state`` reply -> :class:`SimFrame`."""
    return SimFrame(time=float(state["time"]), vehicle_state=gf.state_to_vehicle_state(state),
                    signal_status=gf.state_to_signal_status(state), contacts=int(state.get("contacts", 0)),
                    contact_names=list(state.get("contact_names", [])),
                    step_wall_time=float(state.get("step_wall_time", 0.0)),
                    ground_misses=int(state.get("ground_misses", 0)),
                    operator=gf.state_to_operator(state), point_cloud=gf.state_to_point_cloud(state),
                    camera_image=gf.state_to_camera_image(state),
                    depth_image=gf.state_to_depth_image(state),
                    segmentation_image=gf.state_to_segmentation_image(state),
                    instance_image=gf.state_to_instance_image(state), radar_scan=gf.state_to_radar_scan(state))


CAMERAS = {"top": 0, "chase": 1, "free": 2, "overview": 3}    # gui/camera_rig.gd modes
TIMES_OF_DAY = ("day", "evening", "night")
WEATHERS = ("clear", "cloudy", "rain", "fog")


class GodotBackend:
    cameras = tuple(CAMERAS)

    def __init__(self, params: Dict[str, Any], cfg: Dict[str, Any], *, physics_hz: float,
                 log_path: Optional[str] = None, gui: bool = False):
        sim_cfg = dict(params)
        if gui:
            sim_cfg["headless"] = False
        self.physics_hz = float(physics_hz)
        self.actuator = dict(cfg["vehicle"].get("actuator") or {})
        self.keyboard_operator = bool(cfg["simulation"].get("keyboard_operator", False))
        lidar = dict((cfg["simulation"].get("sensors") or {}).get("lidar") or {})
        self.lidar = {k: v for k, v in lidar.items() if k != "enabled"} if lidar.get("enabled") else None
        radar = dict((cfg["simulation"].get("sensors") or {}).get("radar") or {})
        self.radar = {k: v for k, v in radar.items() if k != "enabled"} if radar.get("enabled") else None
        camera = dict((cfg["simulation"].get("sensors") or {}).get("camera") or {})
        self.camera = {k: v for k, v in camera.items() if k != "enabled"} if camera.get("enabled") else None
        if self.camera is not None and has_distortion(self.camera.get("distortion") or []):
            w, h, fov = render_size(int(self.camera.get("width", 640)), int(self.camera.get("height", 360)),
                                    math.radians(float(self.camera.get("fov_deg", 75.0))), self.camera["distortion"])
            self.camera.update(width=w, height=h, fov_deg=math.degrees(fov))   # the pinhole render the lens needs
        env = dict(cfg["simulation"].get("environment") or {})
        if env.get("time_of_day", "day") not in TIMES_OF_DAY or env.get("weather", "clear") not in WEATHERS:
            raise ValueError(f"simulation.environment: time_of_day in {TIMES_OF_DAY}, weather in {WEATHERS}")
        self.environment = env
        if self.lidar is not None:                    # the weather attenuates and scatters its beams (lidar.gd)
            self.lidar["weather"] = str(env.get("weather", "clear"))
        if self.camera is not None and bool(sim_cfg.get("headless", True)):
            raise ValueError("simulation.sensors.camera needs the GUI's renderer (doraware run --gui)")
        if self.keyboard_operator and bool(sim_cfg.get("headless", True)):
            raise ValueError("simulation.keyboard_operator needs the GUI (doraware run --gui / doraware drive)")
        self.sim = GodotSimulator(sim_cfg, log_path=log_path, physics_hz=self.physics_hz)
        self.headless = self.sim.headless
        self._signals: Dict = {}             # the signal states last sent

    def reset(self, scene: SimulationScene, seed: int, traffic: Optional[TrafficAgents] = None) -> SimFrame:
        world = None
        if scene.world:
            from doraware.worlds.registry import require_world
            world = gf.world_request(*require_world(scene.world))
        self._signals = dict(traffic.frame.signals) if traffic is not None else {}
        return to_frame(self.sim.reset(scene, self.actuator, self.physics_hz, seed, world=world,
                                       keyboard_operator=self.keyboard_operator, traffic=traffic,
                                       lidar=self.lidar, camera=self.camera, environment=self.environment,
                                       radar=self.radar))

    def step(self, n: int, command: ControlCommand, signals: Optional[VehicleSignalCommand] = None,
             traffic: Optional[TrafficFrame] = None, sense: bool = False) -> SimFrame:
        poses = None
        if traffic is not None:
            changed = traffic.signals != self._signals        # signal states only when they change
            self._signals = dict(traffic.signals)
            poses = gf.traffic_poses(traffic, signals=changed)
        return to_frame(self.sim.step(n, command.target_acceleration, command.target_steering_angle,
                                      int(command.gear_request), bool(command.emergency_stop), signals, poses,
                                      sense and any(s is not None for s in (self.lidar, self.camera, self.radar))))

    def send_viz(self, viz: VizFrame) -> None:
        if not self.headless:
            self.sim.send_viz(planned=viz.planned, predicted=viz.predicted, path=viz.path, info=viz.info,
                              path_gear=viz.path_gear, objects=viz.objects, lanes=viz.lanes,
                              route_lane_ids=viz.route_lane_ids)

    def screenshot(self, path: str, camera: str, hud: bool = True, pose=None) -> None:
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera {camera!r}; available: {list(CAMERAS)}")
        if not self.headless:
            self.sim.screenshot(path, CAMERAS[camera], hud, gf.camera_pose(pose) if pose else None)

    def closed_by_user(self, timeout: float = 5.0) -> bool:
        """After a disconnect: Godot exited normally (exit code 0) with its window,
        i.e. the user closed it. A crash or a kill is not."""
        return not self.headless and self.sim.wait_exit(timeout) == 0

    def close(self) -> None:
        self.sim.close()
