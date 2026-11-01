"""Common message interfaces of the autonomous driving system.

These types are the *only* contract between nodes. They are planner-,
controller- and simulator-agnostic. Every message is a dataclass that the
codec (:mod:`doraware.interfaces.codec`) maps to a typed Apache Arrow struct,
which is what Dora transports.

Conventions (see docs/architecture.md, "Frames, units and time"):

* SI units everywhere (m, s, rad, m/s, m/s^2, kg).
* ``map`` frame: right-handed, x east, y north, z up; yaw is the CCW angle
  about +z from +x, wrapped to [-pi, pi).
* ``base_link`` frame: origin at the **rear axle center** projected on the
  ground, x forward, y left, z up. Every vehicle pose in the system is the pose
  of ``base_link`` in ``map``.
* Time is an ``int`` nanosecond count in an explicit clock domain
  (:class:`ClockDomain`). Simulation time and wall time are never mixed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Annotated, Dict, Optional

import numpy as np

# Array field annotations understood by the codec (dtype is part of the schema).
F64Array = Annotated[np.ndarray, "float64"]
I8Array = Annotated[np.ndarray, "int8"]
U8Array = Annotated[np.ndarray, "uint8"]

NS_PER_S = 1_000_000_000


def to_ns(seconds: float) -> int:
    """Seconds -> integer nanoseconds (rounded, not truncated)."""
    return int(round(seconds * NS_PER_S))


def to_sec(ns: int) -> float:
    return ns / NS_PER_S


# =================================================================== enums
class ClockDomain(IntEnum):
    SIM = 0     # simulation time, starts at 0 for every scenario, advanced by the physics stepper
    WALL = 1    # host wall clock (time.time_ns), only for diagnostics / latency measurement


class Gear(IntEnum):
    """Transmission state / request. Direction of travel is explicit here
    because a signed velocity alone is ambiguous at standstill."""
    NONE = 0     # request: keep current gear
    PARK = 1
    REVERSE = 2
    NEUTRAL = 3
    DRIVE = 4

    @property
    def direction(self) -> int:
        """+1 forward, -1 reverse, 0 none."""
        return 1 if self == Gear.DRIVE else -1 if self == Gear.REVERSE else 0

    @staticmethod
    def from_direction(direction: int) -> "Gear":
        return Gear.DRIVE if direction > 0 else Gear.REVERSE if direction < 0 else Gear.PARK


class PlanningStatus(IntEnum):
    UNKNOWN = 0
    SUCCESS = 1
    NO_PATH = 2              # search space exhausted / budget used up without a path
    UNREACHABLE = 3          # proven unreachable
    START_IN_COLLISION = 4
    GOAL_IN_COLLISION = 5
    INVALID_INPUT = 6        # malformed request (e.g. invalid vehicle parameters)
    TIMEOUT = 7
    ERROR = 8                # internal planner failure


class DiagnosticLevel(IntEnum):
    OK = 0
    WARN = 1
    ERROR = 2
    STALE = 3


class SimulationState(IntEnum):
    INITIALIZING = 0
    RUNNING = 1
    PAUSED = 2
    STOPPED = 3


# ================================================================= geometry
@dataclass
class Vector3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Quaternion:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0

    @staticmethod
    def from_yaw(yaw: float) -> "Quaternion":
        return Quaternion(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))

    @property
    def yaw(self) -> float:
        # general formula (valid for any rotation, returns the heading)
        siny = 2.0 * (self.w * self.z + self.x * self.y)
        cosy = 1.0 - 2.0 * (self.y * self.y + self.z * self.z)
        return math.atan2(siny, cosy)


@dataclass
class Pose:
    position: Vector3 = field(default_factory=Vector3)
    orientation: Quaternion = field(default_factory=Quaternion)

    @staticmethod
    def from_xyyaw(x: float, y: float, yaw: float) -> "Pose":
        return Pose(Vector3(x, y, 0.0), Quaternion.from_yaw(yaw))

    @property
    def yaw(self) -> float:
        return self.orientation.yaw

    def xyyaw(self) -> tuple:
        return (self.position.x, self.position.y, self.yaw)


@dataclass
class Twist:
    linear: Vector3 = field(default_factory=Vector3)
    angular: Vector3 = field(default_factory=Vector3)


# =================================================================== header
@dataclass
class Header:
    """``stamp``: when the message was generated, in ``clock`` domain [ns].
    Messages whose data refers to another instant carry an extra field
    (e.g. :attr:`Trajectory.start_time`)."""
    stamp: int = 0
    frame_id: str = "map"
    sequence_id: int = 0
    clock: ClockDomain = ClockDomain.SIM

    @property
    def stamp_sec(self) -> float:
        return to_sec(self.stamp)


# ============================================================ vehicle state
@dataclass
class VehicleState:
    """Measured vehicle state.

    * ``pose``: base_link (rear axle center) in ``header.frame_id`` (map).
    * ``twist``: velocity of the base_link origin expressed in base_link
      (linear.x = signed longitudinal speed, linear.y = lateral speed,
      angular.z = yaw rate).
    * ``acceleration``: acceleration of the base_link origin in base_link.
    * ``steering_angle``: equivalent front-wheel (bicycle) angle [rad], +left.
    """
    header: Header = field(default_factory=Header)
    pose: Pose = field(default_factory=Pose)
    twist: Twist = field(default_factory=Twist)
    acceleration: Vector3 = field(default_factory=Vector3)
    steering_angle: float = 0.0
    gear: Gear = Gear.PARK

    @property
    def speed(self) -> float:
        return self.twist.linear.x


# ============================================================== trajectory
@dataclass
class Trajectory:
    """Time-based trajectory sampled at a fixed ``time_step``.

    Point ``i`` describes the desired state at
    ``start_time + i * time_step`` (sim clock, ns / s). All arrays have the
    same length. Pose = base_link in ``header.frame_id``.

    * ``longitudinal_velocity`` is signed (negative = reverse) and
      ``gear`` gives the direction explicitly (also when stopped).
    * ``valid_until``: the trajectory must not be used after this instant.
    * Beyond the last point the trajectory may only be *held* (stay at the
      last pose) if the last point is stationary; otherwise it is undefined.
    """
    header: Header = field(default_factory=Header)
    start_time: int = 0                      # [ns, sim]
    time_step: float = 0.1                   # [s]
    valid_until: int = 0                     # [ns, sim]
    x: F64Array = field(default_factory=lambda: np.zeros(0))
    y: F64Array = field(default_factory=lambda: np.zeros(0))
    yaw: F64Array = field(default_factory=lambda: np.zeros(0))
    longitudinal_velocity: F64Array = field(default_factory=lambda: np.zeros(0))
    longitudinal_acceleration: F64Array = field(default_factory=lambda: np.zeros(0))
    curvature: F64Array = field(default_factory=lambda: np.zeros(0))
    front_wheel_angle: F64Array = field(default_factory=lambda: np.zeros(0))
    gear: I8Array = field(default_factory=lambda: np.zeros(0, dtype=np.int8))

    def __len__(self) -> int:
        return int(len(self.x))

    @property
    def end_time(self) -> int:
        """Time of the last point [ns]."""
        return self.start_time + to_ns(max(len(self) - 1, 0) * self.time_step)

    def time_of(self, i: int) -> int:
        return self.start_time + to_ns(i * self.time_step)


# ================================================================= control
@dataclass
class ControlCommand:
    """Actuation request. ``target_acceleration`` is the signed longitudinal
    acceleration along base_link x [m/s^2] (in REVERSE, speeding up backwards
    is negative). ``target_steering_angle`` is the equivalent front-wheel
    angle [rad], +left. The command must not be applied after ``valid_until``.
    """
    header: Header = field(default_factory=Header)
    target_acceleration: float = 0.0
    target_steering_angle: float = 0.0
    gear_request: Gear = Gear.NONE
    valid_until: int = 0
    emergency_stop: bool = False


@dataclass
class ControlDebug:
    """Controller internals for visualization / evaluation (not for control)."""
    header: Header = field(default_factory=Header)
    mode: str = ""                          # e.g. "track", "gear_change", "hold", "fallback"
    solver_status: str = ""
    solve_time: float = 0.0                 # [s, wall] QP solve only
    compute_time: float = 0.0               # [s, wall] whole controller step
    iterations: int = 0
    cost: float = 0.0
    reference_time: int = 0                 # [ns, sim] trajectory time used for this step
    lateral_error: float = 0.0
    heading_error: float = 0.0
    velocity_error: float = 0.0
    longitudinal_error: float = 0.0
    predicted_x: F64Array = field(default_factory=lambda: np.zeros(0))
    predicted_y: F64Array = field(default_factory=lambda: np.zeros(0))
    predicted_yaw: F64Array = field(default_factory=lambda: np.zeros(0))
    predicted_velocity: F64Array = field(default_factory=lambda: np.zeros(0))


# ======================================================= vehicle parameters
@dataclass
class VehicleParameters:
    """Geometry (Autoware VehicleInfo-compatible) + dynamics + actuation limits."""
    name: str = "default"
    wheel_base: float = 2.79
    wheel_tread: float = 1.60
    front_overhang: float = 0.90
    rear_overhang: float = 1.00
    left_overhang: float = 0.15
    right_overhang: float = 0.15
    vehicle_height: float = 1.5
    max_steer_angle: float = 0.55           # front-wheel equivalent [rad]
    max_steer_rate: float = 0.6             # [rad/s]
    max_acceleration: float = 1.5           # [m/s^2]
    max_deceleration: float = 3.0           # [m/s^2] (positive number)
    max_jerk: float = 3.0                   # [m/s^3]
    mass: float = 1500.0                    # [kg]
    cog_x: float = 1.30                     # CoG ahead of the rear axle [m]
    cog_height: float = 0.55                # [m]
    yaw_inertia: float = 2500.0             # [kg m^2]
    tire_friction: float = 0.9              # mu
    cornering_stiffness: float = 60000.0    # per tire [N/rad]

    @property
    def vehicle_length(self) -> float:
        return self.front_overhang + self.wheel_base + self.rear_overhang

    @property
    def vehicle_width(self) -> float:
        return self.wheel_tread + self.left_overhang + self.right_overhang

    @property
    def footprint_center(self) -> tuple:
        """Footprint rectangle center in base_link."""
        return ((self.wheel_base + self.front_overhang - self.rear_overhang) / 2.0,
                (self.left_overhang - self.right_overhang) / 2.0)


# ================================================================= map
@dataclass
class OccupancyGrid:
    """Row-major grid ``data[iy * width + ix]`` (0 free, 1 occupied); cell
    (ix, iy) covers [origin + ix*res, origin + (ix+1)*res) in the map frame.
    Space outside the grid is unknown and treated as not drivable."""
    header: Header = field(default_factory=Header)
    resolution: float = 0.1
    width: int = 0
    height: int = 0
    origin_x: float = 0.0
    origin_y: float = 0.0
    data: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))

    def as_2d(self) -> np.ndarray:
        return np.asarray(self.data, dtype=np.uint8).reshape(self.height, self.width)


# ============================================================ planning
@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass
class PlanningRequest:
    """``planner_config`` is an opaque planner-specific JSON object string."""
    header: Header = field(default_factory=Header)
    request_id: str = ""
    start: Pose2D = field(default_factory=Pose2D)
    goal: Pose2D = field(default_factory=Pose2D)
    map: OccupancyGrid = field(default_factory=OccupancyGrid)
    vehicle: VehicleParameters = field(default_factory=VehicleParameters)
    planner_config: str = "{}"


@dataclass
class GeometricPath:
    """Planner-agnostic geometric path of base_link. ``gear`` per point is the
    direction of the motion that *arrives* at that point; a gear change happens
    at a cusp (stop point)."""
    x: F64Array = field(default_factory=lambda: np.zeros(0))
    y: F64Array = field(default_factory=lambda: np.zeros(0))
    yaw: F64Array = field(default_factory=lambda: np.zeros(0))
    curvature: F64Array = field(default_factory=lambda: np.zeros(0))
    gear: I8Array = field(default_factory=lambda: np.zeros(0, dtype=np.int8))

    def __len__(self) -> int:
        return int(len(self.x))


@dataclass
class PlanningResult:
    header: Header = field(default_factory=Header)
    request_id: str = ""
    status: PlanningStatus = PlanningStatus.UNKNOWN
    message: str = ""
    planning_time: float = 0.0              # [s, wall]
    path: GeometricPath = field(default_factory=GeometricPath)
    goal: Pose2D = field(default_factory=Pose2D)
    details: str = "{}"                     # planner-specific JSON (diagnostics only)

    @property
    def success(self) -> bool:
        return self.status == PlanningStatus.SUCCESS


# ======================================================== simulation
@dataclass
class SimulationStatus:
    header: Header = field(default_factory=Header)
    state: SimulationState = SimulationState.INITIALIZING
    step_count: int = 0
    physics_dt: float = 0.01
    collision_count: int = 0                # cumulative physics contacts with obstacles
    collision_objects: str = ""             # comma separated names of contacted bodies
    step_wall_time: float = 0.0             # wall time of the last physics chunk [s]
    command_timeouts: int = 0               # cumulative expired-command events


@dataclass
class SimulationScene:
    """Everything the simulator needs to (re)set a scenario; no planner data."""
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


# ======================================================== diagnostics
@dataclass
class Diagnostics:
    header: Header = field(default_factory=Header)
    node: str = ""
    level: DiagnosticLevel = DiagnosticLevel.OK
    message: str = ""
    values: str = "{}"                      # JSON object of key -> number / string


@dataclass
class ScenarioDone:
    """Published by the evaluator when a run reaches a terminal condition."""
    header: Header = field(default_factory=Header)
    scenario_id: str = ""
    outcome: str = ""                       # "goal_reached" | "rejected" | "collision" | "timeout" | ...
    passed: bool = False
    summary: str = "{}"                     # JSON metrics


@dataclass
class ScenarioInfo:
    """Scenario identity and expected behaviour (evaluation only, JSON payload)."""
    header: Header = field(default_factory=Header)
    scenario_id: str = ""
    description: str = "{}"                 # JSON: name, category, class, expectation, ...


MESSAGE_TYPES: Dict[str, type] = {cls.__name__: cls for cls in (
    VehicleState, Trajectory, ControlCommand, ControlDebug, VehicleParameters, OccupancyGrid,
    PlanningRequest, PlanningResult, SimulationStatus, SimulationScene, Diagnostics, ScenarioDone, ScenarioInfo,
)}
