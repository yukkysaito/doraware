"""Simulation messages: scene description and simulator status."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from doraware.interfaces.common import F64Array, Header, I8Array, I64Array, Pose2D
from doraware.interfaces.vehicle import VehicleParameters


class SimulationState(IntEnum):
    INITIALIZING = 0
    RUNNING = 1
    PAUSED = 2
    STOPPED = 3


# ======================================================== simulation
@dataclass
class SimulationStatus:
    header: Header = field(default_factory=Header)
    state: SimulationState = SimulationState.INITIALIZING
    step_count: int = 0
    physics_dt: float = 0.01
    collision_count: int = 0                # cumulative physics contacts with obstacles and actors
    collision_objects: str = ""             # comma separated names of contacted bodies
    step_wall_time: float = 0.0             # wall time of the last physics chunk [s]
    command_timeouts: int = 0               # cumulative expired-command events
    max_lockstep_wait: float = 0.0          # [s, wall] longest wait for a producer so far (stall indicator)
    ground_misses: int = 0                  # cumulative physics steps on which an axle found no world ground


@dataclass
class SimulationScene:
    """Everything the simulator needs to (re)set a scenario; no planner data.

    Static obstacles are boxes (centre, yaw, length along yaw, width; common
    height). **Actors** are scripted traffic participants: actor ``i`` has an
    id, an ``ObjectClass`` and a box size, and moves through its waypoints
    (``waypoint_actor == i``, in increasing ``waypoint_time`` [s, sim]),
    linearly interpolated in position and yaw. Before its first waypoint an
    actor stands at it, after its last one it stands still. Actors follow
    their script and do not react; contacts with them count as collisions.

    ``world`` names a prepared world (a city model; ``doraware world prepare
    <name>``, docs/worlds.md) that the simulator loads around the scene: its
    meshes are displayed in the GUI, its building footprints and deck barriers
    are static walls (contacts count as collisions), and the vehicle follows
    its ground (terrain, bridges, decks). The world shares the map frame of
    the scene. Empty: no world (flat ground only).

    **Traffic** (``traffic_vehicles`` NPC vehicles, ``traffic_pedestrians``
    pedestrians, placed and routed from ``traffic_seed``) runs on the world's lane
    graph, signals and walkways (its manifest's ``traffic``; simulation/traffic):
    unlike actors it reacts to the signals, to itself and to the ego vehicle.
    Contacts with it count as collisions. 0 / 0: no traffic. ``traffic_street_parked``
    more cars stand parked at the kerb of two-lane streets (in the traffic: the others pass them
    in the oncoming lane). ``traffic_lot_walk``: the share of the times a pedestrian at the end of
    a walkway through a parking lot (along its aisles) takes it (0: nobody walks there).
    """
    header: Header = field(default_factory=Header)
    scenario_id: str = ""
    map_xmin: float = 0.0
    map_xmax: float = 0.0
    map_ymin: float = 0.0
    map_ymax: float = 0.0
    obstacles_cx: F64Array = field(default_factory=lambda: np.zeros(0))
    obstacles_cy: F64Array = field(default_factory=lambda: np.zeros(0))
    obstacles_yaw: F64Array = field(default_factory=lambda: np.zeros(0))
    obstacles_length: F64Array = field(default_factory=lambda: np.zeros(0))
    obstacles_width: F64Array = field(default_factory=lambda: np.zeros(0))
    obstacle_height: float = 1.5
    initial_pose: Pose2D = field(default_factory=Pose2D)
    goal_pose: Pose2D = field(default_factory=Pose2D)
    vehicle: VehicleParameters = field(default_factory=VehicleParameters)
    actor_id: I64Array = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    actor_class: I8Array = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    actor_length: F64Array = field(default_factory=lambda: np.zeros(0))
    actor_width: F64Array = field(default_factory=lambda: np.zeros(0))
    actor_height: F64Array = field(default_factory=lambda: np.zeros(0))
    waypoint_actor: I64Array = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    waypoint_time: F64Array = field(default_factory=lambda: np.zeros(0))
    waypoint_x: F64Array = field(default_factory=lambda: np.zeros(0))
    waypoint_y: F64Array = field(default_factory=lambda: np.zeros(0))
    waypoint_yaw: F64Array = field(default_factory=lambda: np.zeros(0))
    world: str = ""
    traffic_vehicles: int = 0
    traffic_pedestrians: int = 0
    traffic_seed: int = 0
    traffic_street_parked: int = 0
    traffic_lot_walk: float = 0.0
