"""An optional safety layer after a driving policy (``e2e.safety_guard``): the policy's
trajectory, slowed to a stop before the first object it would touch.

The trajectory's points within ``horizon`` (and short of the route's goal) are checked against the objects (``PerceivedObjects``,
map frame) moved on at their velocity to each point's time (a constant-velocity prediction):
the vehicle's box at that point (base_link plus the vehicle's dimensions) and an object's box,
both grown by ``margin``. At the first point where they touch and the object is ahead of the
vehicle (one behind it now, e.g. closing from behind, is not braked for), the speed is capped so that the vehicle
stands ``gap`` short of it, braking at most ``decel``; the path is kept. Off by default: an
evaluation of a policy must show the policy itself (docs/e2e.md); this is what a deployed
stack puts after a learned planner, evaluated as policy plus guard.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from doraware.core.geometry import wrap_angles
from doraware.interfaces import PerceivedObjects, Trajectory


@dataclass
class GuardParams:
    margin: float = 0.3          # [m] added round both boxes
    gap: float = 1.0             # [m] standing this far short of the touching point
    decel: float = 3.5           # [m/s^2] the hardest braking it asks for
    horizon: float = 4.0         # [s] how far ahead it looks

    @staticmethod
    def from_section(section: Optional[Dict[str, Any]]) -> "GuardParams":
        s = dict(section or {})
        return GuardParams(**{k: float(v) for k, v in s.items() if k in GuardParams.__dataclass_fields__})


def _corners(x: float, y: float, yaw: float, length: float, width: float, cx: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy = x + c * cx, y + s * cx                 # (the box's centre cx ahead of x, y)
    hl, hw = length / 2.0, width / 2.0
    return np.array([[ox + c * dx - s * dy, oy + s * dx + c * dy] for dx, dy in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))])


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating axis test of two convex quads."""
    for poly in (a, b):
        for k in range(4):
            e = poly[(k + 1) % 4] - poly[k]
            ax = np.array([-e[1], e[0]])
            pa, pb = a @ ax, b @ ax
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def first_touch(traj: Trajectory, objects: PerceivedObjects, length: float, width: float, centre_ahead: float,
                p: GuardParams, until: float = math.inf) -> Optional[int]:
    """The first trajectory point (within the horizon and ``until`` metres along it: the goal)
    where the vehicle would touch an object ahead of it, or None."""
    n = len(traj.x)
    if n == 0 or objects is None or len(objects.x) == 0:
        return None
    ox, oy = np.asarray(objects.x, float), np.asarray(objects.y, float)
    vx, vy = np.asarray(objects.velocity_x, float), np.asarray(objects.velocity_y, float)
    oyaw = np.asarray(objects.yaw, float)
    ol, ow = np.asarray(objects.length, float), np.asarray(objects.width, float)
    reach = float(np.hypot(np.diff(traj.x), np.diff(traj.y)).sum()) + length + float(np.max(np.hypot(vx, vy), initial=0.0)) * p.horizon
    c0, s0 = math.cos(traj.yaw[0]), math.sin(traj.yaw[0])
    ahead_now = (ox - traj.x[0]) * c0 + (oy - traj.y[0]) * s0 > 0.0      # (one behind it now: not braked for)
    near = np.nonzero((np.hypot(ox - traj.x[0], oy - traj.y[0]) < reach + 10.0) & ahead_now)[0]
    if not len(near):
        return None
    along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(traj.x), np.diff(traj.y)))])
    for i in range(min(n, int(p.horizon / traj.time_step) + 1)):
        if along[i] > until:
            break                                       # beyond the goal: where it will not go
        t = i * traj.time_step
        me = _corners(traj.x[i], traj.y[i], traj.yaw[i], length + 2 * p.margin, width + 2 * p.margin, centre_ahead)
        c, s = math.cos(traj.yaw[i]), math.sin(traj.yaw[i])
        for k in near:
            x, y = ox[k] + vx[k] * t, oy[k] + vy[k] * t
            if (x - traj.x[i]) * c + (y - traj.y[i]) * s < centre_ahead:
                continue                                # beside or behind the vehicle's middle: not braked for
            if abs(x - traj.x[i]) > reach or abs(y - traj.y[i]) > reach:
                continue
            if _overlap(me, _corners(x, y, oyaw[k], ol[k] + 2 * p.margin, ow[k] + 2 * p.margin)):
                return i
    return None


def apply(traj: Trajectory, objects: PerceivedObjects, length: float, width: float, centre_ahead: float,
          p: GuardParams, until: float = math.inf) -> Tuple[Trajectory, Optional[int]]:
    """The trajectory slowed to stand ``gap`` short of the first touch (and the touching point's
    index), or unchanged (and None)."""
    hit = first_touch(traj, objects, length, width, centre_ahead, p, until)
    if hit is None:
        return traj, None
    x, y, yaw = np.asarray(traj.x, float), np.asarray(traj.y, float), np.asarray(traj.yaw, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    stop = max(s[hit] - p.gap, 0.0)
    dt = traj.time_step
    v0 = float(abs(traj.longitudinal_velocity[0])) if len(traj.longitudinal_velocity) else 0.0
    n = len(x)
    sq = np.zeros(n)
    vq = np.zeros(n)
    vq[0] = min(v0, math.sqrt(2.0 * p.decel * stop))
    for i in range(1, n):                               # the old speeds, capped by braking to the stop
        v_old = float(abs(np.interp(sq[i - 1], s, np.abs(traj.longitudinal_velocity))))
        cap = math.sqrt(2.0 * p.decel * max(stop - sq[i - 1], 0.0))
        v = min(v_old, cap, vq[i - 1] + 3.0 * dt)
        vq[i] = max(v, vq[i - 1] - p.decel * dt, 0.0)          # (no harder than decel; s stops at the stop)
        sq[i] = min(sq[i - 1] + (vq[i - 1] + vq[i]) / 2.0 * dt, stop)
    out = Trajectory(header=traj.header, start_time=traj.start_time, time_step=dt, valid_until=traj.valid_until,
                     x=np.interp(sq, s, x), y=np.interp(sq, s, y), yaw=wrap_angles(np.interp(sq, s, np.unwrap(yaw))),
                     longitudinal_velocity=vq, longitudinal_acceleration=np.gradient(vq, dt),
                     curvature=np.interp(sq, s, traj.curvature), front_wheel_angle=np.interp(sq, s, traj.front_wheel_angle),
                     gear=np.asarray(traj.gear).copy())
    return out, hit
