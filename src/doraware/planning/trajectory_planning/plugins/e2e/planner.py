"""``e2e``: a trajectory planner that drives with a policy (``policy.py``): learned
end-to-end planners plug in here.

On every planner tick it builds the observation (``observation.py``: the ego state,
the route ahead and the goal, plus what the policy needs: LiDAR, radar, camera,
ground truth objects, light states) and turns the policy's future positions into the
Trajectory: base_link moves through them at their times (a monotone cubic in
time, so speeds and accelerations are smooth), the yaw follows the motion (over
pieces of at least ``MIN_PIECE``), and the last position is held; a prediction
that goes less than ``STANDING`` forward is a stop where the vehicle is. Nothing is added to what the policy predicts: no stop
for obstacles, lights or the goal of its own (what a closed-loop evaluation of the
policy has to show), unless ``safety_guard`` is on (``guard.py``: slowed to a stop before
the first object the trajectory would touch; it then takes the objects).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.interpolate import PchipInterpolator

from doraware.core.geometry import wrap_angles
from doraware.core.trajectory import stop_trajectory
from doraware.interfaces import (CameraImage, Gear, PerceivedObjects, PlanningRequest, PlanningResult, PlanningStatus,
                                 PointCloud, RadarScan, TrafficLights, Trajectory, VehicleState, to_ns, to_sec)
from doraware.planning.trajectory_planning.plugins.e2e.guard import GuardParams, apply as guard_apply
from doraware.planning.trajectory_planning.plugins.e2e.observation import observe, stop_lines_of, vehicle_size
from doraware.planning.trajectory_planning.plugins.e2e.policy import Policy, make_policy
from doraware.planning.trajectory_planning.plugins.lane_follow.route import DensePath, RouteError, route_centerline

INPUTS = {"lidar": ("lidar_points", PointCloud), "camera": ("camera_image", CameraImage), "radar": ("radar_scan", RadarScan),
          "objects": ("objects", PerceivedObjects), "traffic_lights": ("traffic_lights", TrafficLights)}
STANDING = 0.05          # [m] a prediction that takes base_link less than this forward is standing (the
                         # sideways offset to a route beside the vehicle is not motion)
MIN_PIECE = 0.25         # [m] headings come from pieces at least this long (shorter ones: noise, e.g. a
                         # route point beside a standing vehicle would point the yaw sideways)


class E2EPlanner:
    def __init__(self, params: Dict[str, Any], cfg: Dict[str, Any], policy: Optional[Policy] = None):
        self.policy = policy if policy is not None else make_policy(params)
        self.timing = cfg["timing"]
        sensors = cfg["simulation"]["sensors"]
        needs = set(self.policy.needs)
        unknown = needs - set(INPUTS)
        if unknown:
            raise ValueError(f"e2e: the policy needs unknown inputs {sorted(unknown)} (known: {sorted(INPUTS)})")
        for sensor in ("lidar", "camera", "radar"):
            if sensor in needs and not sensors[sensor]["enabled"]:
                raise ValueError(f"e2e: the policy needs the {sensor}: set simulation.sensors.{sensor}.enabled"
                                 + (" (and run with --gui)" if sensor == "camera" else ""))
        self.guard = GuardParams.from_section(params.get("guard")) if params.get("safety_guard") else None
        if self.guard is not None:
            needs.add("objects")                             # (what the guard checks against)
        self.inputs = {INPUTS[n][0]: INPUTS[n][1] for n in sorted(needs)}
        self.guard_stops = 0                                 # planner ticks the guard slowed the trajectory
        self.lidar_mount = [float(v) for v in sensors["lidar"]["mount"]]
        self.radar_mount = [float(v) for v in sensors["radar"]["mount"]]
        self.msgs: Dict[str, Any] = {}
        self.path: Optional[DensePath] = None
        self.request: Optional[PlanningRequest] = None
        self.stop_lines: list = []

    def on_input(self, name: str, msg: Any) -> None:
        self.msgs[name] = msg

    def plan(self, request: PlanningRequest, state: VehicleState, t_ns: int) -> Optional[PlanningResult]:
        self.request = request
        try:
            self.path = route_centerline(request.lanes, request.route, request.start, request.goal)
        except RouteError as exc:
            self.path = None
            return PlanningResult(request_id=request.request_id, status=PlanningStatus.INVALID_INPUT,
                                  message=str(exc), goal=request.goal)
        self.stop_lines = stop_lines_of(request.lanes, request.route)
        return PlanningResult(request_id=request.request_id, status=PlanningStatus.SUCCESS, goal=request.goal,
                              path=self.path.geometric(0, len(self.path.s) - 1))

    def diagnostics(self) -> Dict[str, Any]:
        return {"guard_stops": self.guard_stops} if self.guard is not None else {}

    def observation(self, state: VehicleState, t_ns: int):
        li = self.msgs.get("traffic_lights")
        lights = {int(i): int(s) for i, s in zip(li.lane_id, li.state)} if li is not None else None
        return observe(to_sec(t_ns), state, self.path, self.stop_lines, lights,
                       lidar=self.msgs.get("lidar_points"), lidar_mount=self.lidar_mount,
                       camera=self.msgs.get("camera_image"), objects=self.msgs.get("objects"),
                       vehicle=vehicle_size(self.request.vehicle), radar=self.msgs.get("radar_scan"),
                       radar_mount=self.radar_mount)

    def trajectory_at(self, state: VehicleState, t_ns: int) -> Trajectory:
        if self.path is None:
            return stop_trajectory(t_ns, self.timing)
        pts = np.asarray(self.policy.predict(self.observation(state, t_ns)), float).reshape(-1, 2)
        traj = to_trajectory(state, pts, float(self.policy.step), t_ns, self.timing, self.request.vehicle.wheel_base)
        if self.guard is not None:
            vp = self.request.vehicle
            traj, hit = guard_apply(traj, self.msgs.get("objects"), vp.wheel_base + vp.front_overhang + vp.rear_overhang,
                                    vp.wheel_tread + vp.left_overhang + vp.right_overhang,
                                    (vp.wheel_base + vp.front_overhang - vp.rear_overhang) / 2.0, self.guard,
                                    until=float(self.path.s[-1] - self.path.project_s(*state.pose.xyyaw()[:2])) + 0.5)
            self.guard_stops += hit is not None
        return traj


def to_trajectory(state: VehicleState, pts: np.ndarray, step: float, t_ns: int, timing: Dict[str, Any],
                  wheel_base: float) -> Trajectory:
    """Future positions (ego frame, ``step`` apart from the state's time) -> a Trajectory
    from ``t_ns``: forward along them, at the speeds their spacing gives."""
    x0, y0, yaw0 = state.pose.xyyaw()
    dt = float(timing["trajectory_time_step"])
    n = int(round(float(timing["trajectory_horizon"]) / dt)) + 1
    tq = np.arange(n) * dt
    P = np.vstack([[0.0, 0.0], pts])
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    times = np.arange(len(P)) * step
    standing = float(np.max(P[:, 0])) < STANDING
    sq = np.zeros(n) if standing else PchipInterpolator(times, s, extrapolate=False)(np.minimum(tq, times[-1]))
    keep = [0]
    for i in range(1, len(P)):
        if s[i] - s[keep[-1]] >= MIN_PIECE:
            keep.append(i)
    Pk, sk = P[keep], s[keep]
    ex, ey, eyaw = np.zeros(n), np.zeros(n), np.zeros(n)
    if not standing:
        ex, ey = np.interp(sq, s, P[:, 0]), np.interp(sq, s, P[:, 1])
        if len(sk) >= 2:
            # the heading of each piece at its middle, the current heading at the start, linear between
            heads = np.unwrap(np.concatenate([[0.0], np.arctan2(*np.diff(Pk, axis=0).T[::-1])]))
            mid = np.concatenate([[0.0], (sk[:-1] + sk[1:]) / 2.0])
            eyaw = np.interp(sq, mid, heads)
    v = np.gradient(sq, dt)
    v[np.abs(v) < 1e-6] = 0.0
    a = np.gradient(v, dt)
    ds = np.gradient(sq)
    k = np.where(ds > 1e-4, np.gradient(eyaw) / np.maximum(ds, 1e-4), 0.0)
    c, sn = math.cos(yaw0), math.sin(yaw0)
    return Trajectory(start_time=t_ns, time_step=dt, valid_until=t_ns + to_ns(float(timing["trajectory_validity"])),
                      x=x0 + c * ex - sn * ey, y=y0 + sn * ex + c * ey, yaw=wrap_angles(yaw0 + eyaw),
                      longitudinal_velocity=v, longitudinal_acceleration=a, curvature=k,
                      front_wheel_angle=np.arctan(wheel_base * k), gear=np.full(n, int(Gear.DRIVE), np.int8))
