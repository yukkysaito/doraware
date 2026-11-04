"""Godot backend: :class:`SimulatorBackend` on top of the Godot process client.

Converts between interface types (map frame) and the Godot protocol
(docs/architecture.md §7) with the functions of ``frame.py``.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import doraware.simulation.plugins.godot.frame as gf
from doraware.interfaces import ControlCommand, SimulationScene, VehicleSignalCommand
from doraware.simulation.backend import SimFrame, VizFrame
from doraware.simulation.plugins.godot.client import GodotSimulator


def to_frame(state: Dict[str, Any]) -> SimFrame:
    """Godot ``state`` reply -> :class:`SimFrame`."""
    return SimFrame(time=float(state["time"]), vehicle_state=gf.state_to_vehicle_state(state),
                    signal_status=gf.state_to_signal_status(state), contacts=int(state.get("contacts", 0)),
                    contact_names=list(state.get("contact_names", [])),
                    step_wall_time=float(state.get("step_wall_time", 0.0)),
                    ground_misses=int(state.get("ground_misses", 0)),
                    operator=gf.state_to_operator(state))


CAMERAS = {"top": 0, "chase": 1, "free": 2, "overview": 3}    # gui/camera_rig.gd modes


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
        if self.keyboard_operator and bool(sim_cfg.get("headless", True)):
            raise ValueError("simulation.keyboard_operator needs the GUI (doraware run --gui / doraware drive)")
        self.sim = GodotSimulator(sim_cfg, log_path=log_path, physics_hz=self.physics_hz)
        self.headless = self.sim.headless

    def reset(self, scene: SimulationScene, seed: int) -> SimFrame:
        world = None
        if scene.world:
            from doraware.worlds.registry import require_world
            world = gf.world_request(*require_world(scene.world))
        return to_frame(self.sim.reset(scene, self.actuator, self.physics_hz, seed, world=world,
                                       keyboard_operator=self.keyboard_operator))

    def step(self, n: int, command: ControlCommand, signals: Optional[VehicleSignalCommand] = None) -> SimFrame:
        return to_frame(self.sim.step(n, command.target_acceleration, command.target_steering_angle,
                                      int(command.gear_request), bool(command.emergency_stop), signals))

    def send_viz(self, viz: VizFrame) -> None:
        if not self.headless:
            self.sim.send_viz(planned=viz.planned, predicted=viz.predicted, path=viz.path, info=viz.info,
                              path_gear=viz.path_gear, objects=viz.objects, lanes=viz.lanes,
                              route_lane_ids=viz.route_lane_ids)

    def screenshot(self, path: str, camera: str) -> None:
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera {camera!r}; available: {list(CAMERAS)}")
        if not self.headless:
            self.sim.screenshot(path, CAMERAS[camera])

    def closed_by_user(self, timeout: float = 5.0) -> bool:
        """After a disconnect: Godot exited normally (exit code 0) with its window,
        i.e. the user closed it. A crash or a kill is not."""
        return not self.headless and self.sim.wait_exit(timeout) == 0

    def close(self) -> None:
        self.sim.close()
