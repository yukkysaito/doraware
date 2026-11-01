"""Trajectory generator application logic (called by the Dora node; no Dora import).

    gen = TrajectoryGenerator(cfg["trajectory_generator"], cfg["timing"], vehicle)
    gen.on_planning_result(result, grid, plan_start_ns=t)   # once per PlanningResult
    traj = gen.trajectory_at(t_now_ns)                      # at every planner tick

A failed plan, an unusable path or a failed collision revalidation yields an
*empty* Trajectory (= stop) and the reason is kept in ``status`` /
``message`` / ``diagnostics()``.
"""
from __future__ import annotations

import time
from enum import IntEnum
from typing import Any, Dict, Mapping, Optional

import numpy as np

from ..interfaces.messages import OccupancyGrid, PlanningResult, PlanningStatus, Trajectory, VehicleParameters
from .limits import ProfileLimits
from .path_processing import InvalidPathError
from .profile import TimedProfile, build_profile
from .revalidation import RevalidationResult, revalidate
from .window import empty_trajectory, make_trajectory


class TrajectoryStatus(IntEnum):
    WAITING = 0                 # no PlanningResult received yet
    OK = 1
    PLANNING_FAILED = 2         # PlanningResult status != SUCCESS (see planning_status)
    INVALID_PATH = 3            # the path could not be time-parameterised
    REVALIDATION_FAILED = 4     # trajectory footprint collides with the map


class TrajectoryGenerator:
    def __init__(self, generator_config: Mapping[str, Any], timing_config: Mapping[str, Any],
                 vehicle: VehicleParameters):
        self.limits = ProfileLimits.from_config(generator_config, vehicle)
        self.limits.validate()
        self.vehicle = vehicle
        self.time_step = float(timing_config.get("trajectory_time_step", 0.05))
        self.horizon = float(timing_config.get("trajectory_horizon", 5.0))
        self.validity = float(timing_config.get("trajectory_validity", 1.0))
        self.profile: Optional[TimedProfile] = None
        self.plan_start_ns = 0
        self.status = TrajectoryStatus.WAITING
        self.planning_status = PlanningStatus.UNKNOWN
        self.message = "waiting for a planning result"
        self.revalidation: Optional[RevalidationResult] = None
        self.generation_time = 0.0
        self._seq = 0

    # ------------------------------------------------------------ input
    def on_planning_result(self, result: PlanningResult, grid: Optional[OccupancyGrid], plan_start_ns: int = 0,
                           initial_steering: Optional[float] = None) -> TrajectoryStatus:
        """Build the profile of ``result`` starting at sim time ``plan_start_ns``.
        ``grid=None`` skips the collision revalidation (reported in diagnostics)."""
        t0 = time.perf_counter()
        self.profile, self.revalidation = None, None
        self.plan_start_ns = int(plan_start_ns)
        self.planning_status = result.status
        if result.status != PlanningStatus.SUCCESS:
            return self._set(TrajectoryStatus.PLANNING_FAILED,
                             f"planning failed ({result.status.name}): {result.message}", t0)
        try:
            profile = build_profile(result.path, self.vehicle.wheel_base, self.vehicle.max_steer_angle,
                                    self.limits, initial_steering)
        except (InvalidPathError, ValueError, RuntimeError) as exc:
            return self._set(TrajectoryStatus.INVALID_PATH, f"cannot time-parameterise the path: {exc}", t0)
        if grid is not None:
            k_max = max((float(np.max(np.abs(s.kappa_int))) for s in profile.segments), default=0.0)
            self.revalidation = revalidate([s.poses() for s in profile.segments], grid, self.vehicle,
                                           self.limits.revalidation_margin, k_max)
            if not self.revalidation.ok:
                return self._set(TrajectoryStatus.REVALIDATION_FAILED,
                                 f"collision revalidation failed: {self.revalidation.message}", t0)
        self.profile = profile
        return self._set(TrajectoryStatus.OK, "ok" if grid is not None else "ok (revalidation skipped: no map)", t0)

    # ----------------------------------------------------------- output
    def trajectory_at(self, t_now_ns: int) -> Optional[Trajectory]:
        """Window starting at ``t_now_ns``; None before any result; empty (= stop) after a failure."""
        if self.status == TrajectoryStatus.WAITING:
            return None
        self._seq += 1
        if self.profile is None:
            return empty_trajectory(t_now_ns, self.time_step, self.validity, self._seq)
        return make_trajectory(self.profile, self.plan_start_ns, t_now_ns, self.time_step, self.horizon,
                               self.validity, self._seq)

    @property
    def ok(self) -> bool:
        return self.status == TrajectoryStatus.OK

    def finished(self, t_now_ns: int) -> bool:
        """True once the profile (incl. the final stop) is over."""
        return self.profile is not None and (t_now_ns - self.plan_start_ns) * 1e-9 >= self.profile.duration

    def diagnostics(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"status": self.status.name, "planning_status": self.planning_status.name,
                             "message": self.message, "generation_time": self.generation_time}
        if self.profile is not None:
            d.update(self.profile.summary())
        if self.revalidation is not None:
            d.update(revalidation_ok=self.revalidation.ok, revalidation_margin=self.revalidation.check_margin,
                     revalidated_poses=self.revalidation.n_checked)
        return d

    def _set(self, status: TrajectoryStatus, message: str, t0: float) -> TrajectoryStatus:
        self.status, self.message = status, message
        self.generation_time = time.perf_counter() - t0
        return status
