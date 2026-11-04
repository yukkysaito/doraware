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

from doraware.interfaces import (ControlCommand, LaneMap, OperatorInput, PerceivedObjects, SimulationScene,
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

    def reset(self, scene: SimulationScene, seed: int) -> SimFrame:
        """Rebuild the world for ``scene`` (deterministically for a given seed)."""

    def step(self, n: int, command: ControlCommand, signals: Optional[VehicleSignalCommand] = None) -> SimFrame:
        """Apply ``command`` for ``n`` physics steps; ``signals`` is latched (None = keep)."""

    def send_viz(self, viz: VizFrame) -> None:
        """Update the GUI overlay (no-op when headless)."""

    def screenshot(self, path: str, camera: str) -> None:
        """GUI only: save a rendered frame of the named camera."""

    def closed_by_user(self, timeout: float = 5.0) -> bool:
        """After ``SimulatorDisconnected``: True only if the simulator ended normally
        because its user closed it (GUI window), not because it failed."""

    def close(self) -> None: ...
