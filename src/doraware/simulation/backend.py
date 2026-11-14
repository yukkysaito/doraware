"""Simulator backend contract used by the sim bridge (no Dora import).

The sim bridge owns sim time and the lockstep; a backend only advances the
physical world. A backend works in interface types and the map frame, so the
bridge, the replay and the tests never see backend-specific data. Backends
live in ``simulation/plugins/<name>/`` and are selected by
``simulation.backend`` (simulation/registry.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from doraware.interfaces import (CameraImage, ControlCommand, LaneMap, OperatorInput, PerceivedObjects, PointCloud,
                                 RadarScan,
                                 SimulationScene,
                                 VehicleSignalCommand, VehicleSignalStatus, VehicleState)

Polyline = Sequence[Tuple[float, float]]


class SimulatorError(RuntimeError):
    """Base class of simulator failures."""


class SimulatorDisconnected(SimulatorError, ConnectionError):
    """The simulator closed the connection or exited (e.g. its window was closed)."""


class SimulatorTimeout(SimulatorError, TimeoutError):
    """No connection / reply within the wall-clock timeout."""


@dataclass
class SimFrame:
    """World state after a reset or a step. Message headers carry only the
    sim stamp; the bridge fills sequence ids when it publishes them."""
    time: float                              # [s, sim] step count * physics dt
    vehicle_state: VehicleState
    signal_status: VehicleSignalStatus
    contacts: int = 0                        # cumulative contacts with obstacles
    contact_names: List[str] = field(default_factory=list)
    step_wall_time: float = 0.0              # [s, wall] of the last request
    ground_misses: int = 0                   # cumulative steps on which an axle found no world ground
    operator: Optional[OperatorInput] = None # controls of a GUI input device (keyboard_operator), else None
    point_cloud: Optional[PointCloud] = None # a LiDAR scan at the end of a step that asked for one
    camera_image: Optional[CameraImage] = None   # a camera frame at the end of a step that asked for one
    depth_image: Optional[CameraImage] = None    # ... and its depth (simulation.sensors.camera.depth)
    segmentation_image: Optional[CameraImage] = None   # ... and its classes (camera.segmentation)
    instance_image: Optional[CameraImage] = None       # ... and its object instances (with them)
    radar_scan: Optional[RadarScan] = None   # a radar scan at the end of a step that asked for one


@dataclass
class TrafficFrame:
    """Poses of the traffic (simulation/traffic) at the end of a step, map frame, box
    centres on the ground: ``vehicles`` rows (x, y, yaw, speed, lights: bit 0 brake,
    bits 1-2 turn indicator 1 left / 2 right, z: the height of the road under it, 0 but on a
    city model's lane graph), ``pedestrians`` rows (x, y, yaw, speed,
    z: the height of the ground under it, e.g. a raised sidewalk, activity for the GUI: 0 walking or
    waiting, 1 stopped alone looking at the phone, 2 stopped talking, 3 a courier carrying a parcel;
    optional, 0 if left out),
    ``signals`` group -> (vehicle state, pedestrian state) (traffic/network.py codes)."""
    vehicles: np.ndarray
    pedestrians: np.ndarray
    signals: Dict[str, Tuple[int, int]] = field(default_factory=dict)


@dataclass
class TrafficAgents:
    """The traffic of a reset: one dict per vehicle (``id``, ``kind``, ``cls``,
    ``length``, ``width``, ``height``, ``color``) and pedestrian (``id``, ``height``,
    ``look``, ``bike``; for one of a pair ``beside``: the other's id, ``beside_left``: it walks
    on its left), and their first poses. The backend simulates them as kinematic bodies
    moved to each step's poses; contacts with them count as collisions."""
    vehicles: List[Dict]
    pedestrians: List[Dict]
    frame: TrafficFrame


@dataclass
class VizFrame:
    """Visualization overlay for GUI backends (map frame). ``path`` is sent only
    when it changed; ``info`` holds labelled values for the HUD."""
    planned: Polyline = ()                   # current trajectory window
    predicted: Polyline = ()                 # controller prediction
    path: Optional[Polyline] = None          # full planned path
    path_gear: Sequence[int] = ()            # Gear per path point (direction colouring)
    objects: Optional[PerceivedObjects] = None   # perception output to draw (None = unchanged)
    lanes: Optional[LaneMap] = None          # lane map to draw (None = unchanged)
    route_lane_ids: Sequence[int] = ()       # lanes of the route (highlighted)
    info: Dict[str, object] = field(default_factory=dict)


class SimulatorBackend(Protocol):
    """``reset`` loads the scene's world (``SimulationScene.world``) if it has one.
    A GUI backend with ``simulation.keyboard_operator`` reports the operator's
    controls in every frame (``SimFrame.operator``)."""
    headless: bool
    cameras: Sequence[str]                   # GUI camera names for screenshots (may be empty)

    def reset(self, scene: SimulationScene, seed: int, traffic: Optional[TrafficAgents] = None) -> SimFrame:
        """Rebuild the world for ``scene`` (deterministically for a given seed), with ``traffic``."""

    def step(self, n: int, command: ControlCommand, signals: Optional[VehicleSignalCommand] = None,
             traffic: Optional[TrafficFrame] = None, sense: bool = False) -> SimFrame:
        """Apply ``command`` for ``n`` physics steps; ``signals`` is latched (None = keep).
        ``traffic``: the traffic's poses at the end of these steps (moved there linearly).
        ``sense``: take the sensors' measurements at the end (``SimFrame.point_cloud``,
        ``camera_image``, ``radar_scan``); ``n = 0`` with ``sense`` measures at the current instant."""

    def send_viz(self, viz: VizFrame) -> None:
        """Update the GUI overlay (no-op when headless)."""

    def screenshot(self, path: str, camera: str, hud: bool = True, pose=None) -> None:
        """GUI only: save a rendered frame of the named camera (``hud``: with the HUD
        and the overlays; False: the scene alone; ``pose``: [x, y, z, yaw_deg, pitch_deg] in
        the map frame to put the camera at first, where the backend's camera can be posed)."""

    def closed_by_user(self, timeout: float = 5.0) -> bool:
        """After ``SimulatorDisconnected``: True only if the simulator ended normally
        because its user closed it (GUI window), not because it failed."""

    def close(self) -> None: ...
