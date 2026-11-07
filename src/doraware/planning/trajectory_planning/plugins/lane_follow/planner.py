"""``lane_follow``: an online lane-following reference trajectory planner.

Plan: the route centreline from the start to the goal (``route.py``), with the
curvature smoothed over ``curvature_smoothing`` metres (roads built from
straights and arcs have curvature steps that no steering can follow).

Every planner tick it builds the speed profile again, from the state of the
previous plan at this time (or the measured state if they disagree), as the
largest speed that respects, along the path ahead,

* the speed limit (lanes, ``max_forward_speed``), the lateral acceleration and
  the steering-rate limits (``planning.trajectory_generation``),
* stopping exactly at the goal,
* crossing traffic: a moving object whose straight-line motion (``CROSS_TIME`` ahead)
  crosses the path ahead is yielded to unless this vehicle is through the crossing
  (clear of its swept line) at least ``CROSS_GAP`` before it gets there: the front
  stops before the crossing while it still can (a far turn waits for the oncoming
  traffic, a vehicle does not pull out in front of one); a
  vehicle standing at a stop line whose light is green or yellow counts as moving off
  (``START_SPEED`` along its heading);
* traffic lights (the ``traffic_lights`` input, when wired; without it no light is
  known): the front stops at the end of a route lane whose light is red, or yellow if a
  comfortable stop was possible when it turned yellow (decided once per yellow: a car
  that went on yellow keeps going on red only if its front is at the line),
* objects in the corridor of the path (now, or ``prediction_time`` ahead at
  their velocity): a vehicle moving along the path is **followed** (its speed
  at a gap of ``stop_margin + time_gap * v``), anything else is **stopped
  for** ``stop_margin`` before it; the vehicle continues once the corridor has
  been clear for ``clear_time``,

all braked for at ``comfort_deceleration`` (a backward pass), then integrates it
forward with the acceleration limit. Sudden obstacles may need harder
braking, up to the vehicle's ``max_deceleration``.

Lane changes (passing a stopped obstacle): when a stationary vehicle or
obstacle (not a pedestrian, cyclist or animal) blocks the lane ahead, a
same-direction neighbour lane (``LaneMap`` LEFT/RIGHT_NEIGHBOR) runs alongside
for the whole manoeuvre, that lane is free of objects there, and there is
still room to move over (``lane_change_length`` before the obstacle), the
path is shifted into the neighbour lane with a smooth (cosine) ramp, held
past the obstacle and shifted back. Otherwise the vehicle stops and waits. A
vehicle standing within ``QUEUE_DISTANCE`` of a traffic light's stop line ahead is
queuing, not an obstacle: it is waited behind. The neighbour lane must also be free
of vehicles coming up from behind faster (``REAR_TIME`` of their closing speed).

A reference for the trajectory planner contract (lanes, route and objects in,
Trajectory out, recomputed every tick), not a production planner: no
discretionary lane changes, no yielding rules, no prediction beyond constant
velocity, and traffic in the neighbour lane is only checked at its current
and predicted position.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from doraware.core.trajectory import stop_trajectory
from doraware.interfaces import (Gear, LaneRelation, ObjectClass, PerceivedObjects, PlanningRequest, PlanningResult,
                                 PlanningStatus, TrafficLights, TrafficLightState, Trajectory, VehicleState, to_ns,
                                 to_sec)
from doraware.planning.trajectory_planning.plugins.lane_follow.route import (DensePath, RouteError,
                                                                              lane_change_profile, neighbor_offset,
                                                                              route_centerline, shifted)

STOP_SPEED = 0.05     # [m/s] below this, with a stop point right ahead, the profile stops
CROSS_TIME = 7.0      # [s] how far ahead crossing traffic is extrapolated
CROSS_GAP = 2.0       # [s] it is yielded to unless this vehicle is clear of it this much earlier
CROSS_REACH = 40.0    # [m] path ahead (rear axle) checked for crossings
QUEUE_BEHIND = 30.0   # [m] behind a green light's stop line a standing vehicle counts as moving off
CROSS_MARGIN = 0.8    # [m] lateral clearance from crossing traffic's swept line
START_SPEED = 4.0     # [m/s] assumed for a vehicle waiting at a green light (it is about to go)
QUEUE_DISTANCE = 40.0 # [m] a stopped vehicle this close to a stop line with a light ahead is queuing
REAR_TIME = 4.0       # [s] a faster vehicle behind in the neighbour lane must be this far away in time
PASS_LOOKAHEAD = 20.0     # [m] a stopped vehicle to pass is looked for this much further ahead
MAX_SWING = 1.2           # [m] the most the corridor widens on a curve for the front's swing
RETURN_CHECK = 3.0        # [m] before moving back after passing, the own lane is checked again
RETURN_DELAY = 3.0        # [m] and moving back put off this much at a time while it is not clear

PARAMS = ("stop_margin", "corridor_margin", "prediction_time", "clear_time", "comfort_deceleration", "lookahead",
          "time_gap", "lead_min_speed", "curvature_smoothing", "lane_change_length", "lane_change_margin")
PASSABLE = {ObjectClass.UNKNOWN, ObjectClass.CAR, ObjectClass.TRUCK, ObjectClass.BUS, ObjectClass.STATIC_OBSTACLE}


@dataclass
class _Window:
    t0: float              # [s] time of the first point
    dt: float
    s: np.ndarray
    v: np.ndarray
    a: np.ndarray


class LaneFollow:
    inputs = {"objects": PerceivedObjects, "traffic_lights": TrafficLights}

    def __init__(self, params: Dict[str, Any], cfg: Dict[str, Any]):
        unknown, missing = set(params) - set(PARAMS), set(PARAMS) - set(params)
        if unknown or missing:     # values come from planning.trajectory_planner.lane_follow
            raise ValueError(f"lane_follow: unknown parameters {sorted(unknown)}, missing {sorted(missing)}")
        self.p = {k: float(params[k]) for k in PARAMS}
        self.timing = cfg["timing"]
        self.lim = dict(cfg["planning"]["trajectory_generation"])
        self.objects: Optional[PerceivedObjects] = None
        self.path: Optional[DensePath] = None
        self.request: Optional[PlanningRequest] = None
        self.window: Optional[_Window] = None
        self.hold_s: Optional[float] = None       # stop point kept until the corridor is clear
        self.clear_since: Optional[float] = None
        self.i_now = 0
        self.base: Optional[DensePath] = None      # the route centreline (own lane)
        self.neighbors: Dict[LaneRelation, np.ndarray] = {}
        self.lane_change_end: Optional[float] = None   # base-path arc length where the current one ends
        self.return_stop: Optional[float] = None        # base arc length: wait before moving back there
        self.lane_changes: List[dict] = []
        self.lights: Optional[Dict[int, int]] = None      # lane id -> TrafficLightState (None: none received)
        self.stop_lines: List[tuple] = []                  # (lane id, x, y) ends of route lanes
        self.yellow: Dict[int, bool] = {}               # lane id -> go (True) / stop, decided once per yellow
        self._line_cache: Dict[int, Any] = {}           # lane id -> (stop line point, direction) of the map

    # ---------------------------------------------------------------- inputs
    def on_input(self, name: str, msg: Any) -> None:
        if name == "traffic_lights":
            self.lights = {int(i): int(s) for i, s in zip(msg.lane_id, msg.state)}
        else:
            self.objects = msg

    def plan(self, request: PlanningRequest, state: VehicleState, t_ns: int) -> Optional[PlanningResult]:
        self.request, self.window, self.hold_s, self.clear_since, self.i_now = request, None, None, None, 0
        try:
            self.path = route_centerline(request.lanes, request.route, request.start, request.goal)
        except RouteError as exc:
            self.path = None
            return PlanningResult(request_id=request.request_id, status=PlanningStatus.INVALID_INPUT,
                                  message=str(exc), goal=request.goal)
        self.base, self.lane_change_end, self.lane_changes, self.return_stop = self.path, None, [], None
        self.stop_lines, self.yellow, self._line_cache = [], {}, {}
        for lid in request.route.lane_ids:           # where each route lane ends (a possible stop line)
            c = request.lanes.centerline(request.lanes.index_of(int(lid)))
            self.stop_lines.append((int(lid), float(c[-1, 0]), float(c[-1, 1])))
        self.neighbors = {side: neighbor_offset(request.lanes, request.route, self.base, side)
                          for side in (LaneRelation.LEFT_NEIGHBOR, LaneRelation.RIGHT_NEIGHBOR)}
        vp = request.vehicle
        self.v_max = min(float(self.lim["max_forward_speed"]), self.path.speed_limit)
        self.a_acc = min(float(self.lim["max_acceleration"]), vp.max_acceleration)
        self.a_dec = min(self.p["comfort_deceleration"], vp.max_deceleration)
        self.a_hard = vp.max_deceleration
        self._set_path(self.path)
        details = {"path_length": float(self.path.s[-1]), "speed_limit": self.path.speed_limit}
        return PlanningResult(request_id=request.request_id, status=PlanningStatus.SUCCESS, goal=request.goal,
                              path=self.path.geometric(0, len(self.path.s) - 1), details=json.dumps(details))

    def _set_path(self, path: DensePath) -> None:
        """Use ``path``: smoothed curvature and the static speed limits along it."""
        path.curvature = _smooth(path.curvature, path.s, self.p["curvature_smoothing"])
        self.path = path
        delta = np.arctan(self.request.vehicle.wheel_base * path.curvature)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.abs(np.gradient(delta, path.s))
            v_steer = np.where(slope > 1e-9, float(self.lim["max_steer_rate"]) / slope, np.inf)
            v_lat = np.where(np.abs(path.curvature) > 1e-9,
                             np.sqrt(float(self.lim["max_lateral_acceleration"]) / np.abs(path.curvature)), np.inf)
        self.v_static = np.minimum(np.minimum(v_steer, v_lat), self.v_max)       # per path point

    def diagnostics(self) -> Dict[str, Any]:
        # no plan timing: the end depends on traffic, so the evaluator waits until the
        # trajectory comes to rest at the goal
        return {}

    # ------------------------------------------------------------- per tick
    def trajectory_at(self, state: VehicleState, t_ns: int) -> Trajectory:
        if self.path is None:
            return stop_trajectory(t_ns, self.timing)
        t = to_sec(t_ns)
        x, y, _ = state.pose.xyyaw()
        lo, hi = max(self.i_now - 8, 0), min(self.i_now + 80, len(self.path.s))
        i = self.path.project(x, y, lo, hi)
        if math.hypot(self.path.x[i] - x, self.path.y[i] - y) > 1.0:     # far from the last position
            lo, hi = 0, len(self.path.s)
        self.i_now = self.path.project(x, y, lo, hi)
        s_meas, v_meas = self.path.project_s(x, y, lo, hi), max(float(state.speed), 0.0)
        if self._maybe_change_lane(x, y, v_meas):
            self.i_now = self.path.project(x, y)
            s_meas = self.path.project_s(x, y)
        s0, v0 = s_meas, v_meas
        w = self.window
        if w is not None:                            # continue the previous plan if the car is on it
            k = int(round((t - w.t0) / w.dt))
            if 0 <= k < len(w.s) and abs(w.s[k] - s_meas) < 0.3 and abs(w.v[k] - v_meas) < 0.5:
                s0, v0 = float(w.s[k]), float(w.v[k])
        envelope, moving = self._envelope(s0, v0, t)
        dt = float(self.timing["trajectory_time_step"])
        n = int(round(float(self.timing["trajectory_horizon"]) / dt)) + 1
        s, v, a = np.zeros(n), np.zeros(n), np.zeros(n)
        s_goal = float(self.path.s[-1])
        si, vi = s0, v0
        for i in range(n):
            s[i], v[i] = si, vi
            ahead = si + vi * dt
            cap = envelope(ahead)
            for s_block, v_lead in moving:                   # a lead vehicle keeps moving meanwhile
                gap = s_block + v_lead * (i + 1) * dt - ahead
                cap = min(cap, math.sqrt(v_lead * v_lead + 2.0 * self.a_dec * max(gap, 0.0)))
            v_next = min(vi + self.a_acc * dt, cap)
            v_next = max(v_next, vi - self.a_hard * dt, 0.0)
            if v_next < STOP_SPEED and cap < STOP_SPEED:     # arrived at a stop point (goal or object)
                v_next = 0.0
            a[i] = (v_next - vi) / dt
            si = min(si + 0.5 * (vi + v_next) * dt, s_goal)
            vi = 0.0 if s_goal - si < 1e-3 else v_next
        a[-1] = 0.0 if v[-1] == 0.0 else a[-1]
        self.window = _Window(t, dt, s, v, a)
        px, py, pyaw, pk = self.path.interp(s)
        return Trajectory(start_time=t_ns, time_step=dt,
                          valid_until=t_ns + to_ns(float(self.timing["trajectory_validity"])),
                          x=px, y=py, yaw=pyaw, longitudinal_velocity=v, longitudinal_acceleration=a, curvature=pk,
                          front_wheel_angle=np.arctan(self.request.vehicle.wheel_base * pk),
                          gear=np.full(n, int(Gear.DRIVE), np.int8))

    # ------------------------------------------------------------ lane change
    def _maybe_change_lane(self, x: float, y: float, v: float) -> bool:
        """Start passing a stationary obstacle through a free neighbour lane if
        possible; returns True when the path was replaced."""
        base = self.base
        sb_now = base.project_s(x, y)
        if self.lane_change_end is not None:
            if sb_now < self.lane_change_end:
                return self._hold_return(sb_now, v)         # still in a lane change
            self.lane_change_end = None
        vp = self.request.vehicle
        front = vp.wheel_base + vp.front_overhang
        L = self.p["lane_change_length"]
        reach = sb_now + front + 2.0 * L + PASS_LOOKAHEAD                # far enough ahead to move out in time
        for ob in self._corridor_objects(sb_now, v, path=base, lo=base.project(x, y), reach=reach):
            if ob["v_along"] >= self.p["lead_min_speed"] or ob["cls"] not in PASSABLE:
                continue
            if self._queuing(ob["s_front"], base):
                continue                                    # waiting at a light: queue behind it
            s_out = sb_now + 1.0
            if s_out + L > ob["s_back"] - front - 1.0:
                continue                                    # too close: stop and wait instead
            s_back = ob["s_front"] + vp.rear_overhang + 1.0
            if s_back + L > float(base.s[-1]) - 0.5:
                continue                                    # no room to return before the goal
            sel = (base.s >= s_out - 1e-9) & (base.s <= s_back + L + 1e-9)
            for side in (LaneRelation.LEFT_NEIGHBOR, LaneRelation.RIGHT_NEIGHBOR):
                off = self.neighbors[side][sel]
                if len(off) == 0 or not np.all(np.isfinite(off)):
                    continue
                width = float(np.mean(off))
                if not self._lane_free(width, s_out - 5.0, s_back + L + 5.0) or \
                        not self._rear_free(width, s_out, v):
                    continue
                profile = lane_change_profile(base.s, s_out, s_back, L, width)
                self._set_path(shifted(base, profile))
                self.window, self.hold_s, self.clear_since = None, None, None
                self.lane_change_end = s_back + L
                self.lane_changes.append({"side": side.name, "s_out": s_out, "s_back": s_back, "width": width,
                                          "object": int(self.objects.object_id[ob["k"]])})
                return True
        return False

    def _hold_return(self, sb_now: float, v: float) -> bool:
        """Just before moving back into its own lane after passing: if a vehicle closes in
        from behind there (or something stands in the way back), move back further on
        (RETURN_DELAY at a time, while the lane beside goes on), else wait before moving back
        (``return_stop``) until it is clear; True when the path was replaced."""
        lc = self.lane_changes[-1] if self.lane_changes else None
        if lc is None or "width" not in lc:
            return False
        s_back, L = float(lc["s_back"]), self.p["lane_change_length"]
        if not s_back - RETURN_CHECK <= sb_now < s_back:
            self.return_stop = None
            return False                                    # not about to move back (or already moving)
        beside_from = sb_now - self.request.vehicle.rear_overhang - 5.0          # also level with the vehicle
        if self._rear_free(0.0, sb_now, v) and self._lane_free(0.0, beside_from, s_back + L + 5.0):
            self.return_stop = None
            return False
        new_back = s_back + RETURN_DELAY
        sel = (self.base.s >= float(lc["s_out"]) - 1e-9) & (self.base.s <= new_back + L + 1e-9)
        beside = self.neighbors[LaneRelation[lc["side"]]][sel]
        if new_back + L > float(self.base.s[-1]) - 0.5 or not np.all(np.isfinite(beside)):
            self.return_stop = s_back                       # the lane beside ends: stop before moving back
            return False                                    # until it is clear
        self._set_path(shifted(self.base, lane_change_profile(self.base.s, float(lc["s_out"]), new_back, L,
                                                              float(lc["width"]))))
        self.window = None
        lc["s_back"], self.lane_change_end = new_back, new_back + L
        lc["held"] = int(lc.get("held", 0)) + 1
        return True

    def _queuing(self, s_front: float, path: DensePath) -> bool:
        """A stopped object whose front is within QUEUE_DISTANCE before a stop line on the
        route whose light is red or yellow (a vehicle waiting there)."""
        if not self.lights:
            return False
        for lid, x, y in self.stop_lines:
            if self.lights.get(lid) in (int(TrafficLightState.RED), int(TrafficLightState.YELLOW)):
                s_line = path.project_s(x, y)
                if 0.0 <= s_line - s_front <= QUEUE_DISTANCE:
                    return True
        return False

    def _rear_free(self, offset: float, s_out: float, v: float) -> bool:
        """No vehicle behind in the lane ``offset`` metres to the side closing in faster than
        the gap allows (REAR_TIME of the closing speed, plus the standstill margin)."""
        o, base = self.objects, self.base
        vp = self.request.vehicle
        half = vp.vehicle_width / 2.0
        for k in range(len(o)):
            i = base.project(float(o.x[k]), float(o.y[k]))
            nx, ny = -math.sin(base.yaw[i]), math.cos(base.yaw[i])
            lateral = (o.x[k] - base.x[i]) * nx + (o.y[k] - base.y[i]) * ny
            if abs(lateral - offset) > half + o.width[k] / 2 + self.p["lane_change_margin"]:
                continue
            behind = s_out - vp.rear_overhang - (float(base.s[i]) + o.length[k] / 2)
            if behind < -1e-6 or behind > 200.0:
                continue                                    # not behind (the ahead check covers it)
            v_o = o.velocity_x[k] * math.cos(base.yaw[i]) + o.velocity_y[k] * math.sin(base.yaw[i])
            if behind < self.p["stop_margin"] + max(v_o - v, 0.0) * REAR_TIME + max(v_o, 0.0) * 1.0:
                return False
        return True

    def _lane_free(self, offset: float, s_lo: float, s_hi: float) -> bool:
        """No object (now or after prediction_time) in the lane ``offset`` metres to
        the side of the base path between arc lengths s_lo and s_hi."""
        o, base = self.objects, self.base
        half = self.request.vehicle.vehicle_width / 2.0
        for k in range(len(o)):
            for dt in (0.0, self.p["prediction_time"]):
                ox, oy = o.x[k] + o.velocity_x[k] * dt, o.y[k] + o.velocity_y[k] * dt
                i = base.project(ox, oy)
                if not s_lo <= base.s[i] <= s_hi:
                    continue
                nx, ny = -math.sin(base.yaw[i]), math.cos(base.yaw[i])
                lateral = (ox - base.x[i]) * nx + (oy - base.y[i]) * ny
                rel = float(o.yaw[k] - base.yaw[i])
                across = abs(math.sin(rel)) * o.length[k] / 2 + abs(math.cos(rel)) * o.width[k] / 2
                if abs(lateral - offset) < half + across + self.p["lane_change_margin"]:
                    return False
        return True

    # --------------------------------------------------------------- helpers
    def _envelope(self, s0: float, v0: float, t: float):
        """Admissible speed as a function of arc length (rear axle), and the moving
        lead vehicles (s_block, v_lead). Speed limits from the path (curvature,
        steering rate) are braked for on the path grid; stop points (the goal,
        objects) are exact, so a stop lands on them, not on a grid point."""
        path, a = self.path, self.a_dec
        env = self.v_static.copy()                           # backward pass: brake in time
        ds = np.diff(path.s)
        for j in range(len(env) - 2, -1, -1):
            env[j] = min(env[j], math.sqrt(env[j + 1] ** 2 + 2.0 * a * ds[j]))
        stops = [float(path.s[-1])]
        moving = []
        for s_block, v_lead in self._blockers(s0, v0, t):
            (moving.append((s_block, v_lead)) if v_lead > 0.0 else stops.append(s_block))

        def cap(s: float) -> float:
            c = float(np.interp(s, path.s, env))
            for sb in stops:
                c = min(c, math.sqrt(2.0 * a * max(sb - s, 0.0)))
            return c
        return cap, moving

    def _blockers(self, s0: float, v0: float, t: float) -> List[tuple]:
        """(rear-axle arc length to stay behind, speed there) for every object in
        the corridor ahead; a stop point is kept until the corridor has been clear
        for clear_time."""
        out = []
        vp = self.request.vehicle
        front = vp.wheel_base + vp.front_overhang
        for ob in self._corridor_objects(s0, v0):
            s_back, v_along = ob["s_back"], ob["v_along"]
            # a moving vehicle closer than the standstill margin (cutting in, merging) is not
            # followed at its speed: stop until it has pulled away
            moving = v_along >= self.p["lead_min_speed"] and s_back - s0 - front >= self.p["stop_margin"]
            v_lead = v_along if moving else 0.0
            gap = self.p["stop_margin"] + (self.p["time_gap"] * v_lead if moving else 0.0)
            out.append((s_back - front - gap, v_lead))
        out += self._light_stops(s0, v0)
        out += self._crossing_stops(s0, v0)
        if self.return_stop is not None:                 # not back into the own lane yet (_hold_return)
            bx, by, _, _ = self.base.interp(np.array([self.return_stop]))
            out.append((self.path.project_s(float(bx[0]), float(by[0])) - 1.0, 0.0))
        stops = [s for s, v in out if v == 0.0]
        if stops:
            self.hold_s, self.clear_since = min(stops), None
        elif self.hold_s is not None:
            self.clear_since = t if self.clear_since is None else self.clear_since
            if t - self.clear_since >= self.p["clear_time"]:
                self.hold_s = None
            else:
                out.append((self.hold_s, 0.0))
        return out

    def _crossing_stops(self, s0: float, v0: float) -> List[tuple]:
        """Stop points (rear axle) before the first pose ahead at which this vehicle's
        footprint would touch the swept line of a moving object crossing the path (not
        moving along it), unless this vehicle is through that conflict (its footprint clear
        of the line again) at least CROSS_GAP before the object gets there."""
        o = self.objects
        if o is None or len(o) == 0:
            return []
        path, vp = self.path, self.request.vehicle
        lo = int(np.searchsorted(path.s, s0))
        hi = int(np.searchsorted(path.s, s0 + CROSS_REACH))
        if hi <= lo + 1:
            return []
        idx = np.arange(lo, hi, 2)
        px, py, pyaw, ps = path.x[idx], path.y[idx], path.yaw[idx], path.s[idx]
        c, sn = np.cos(pyaw), np.sin(pyaw)
        fx, rx = vp.wheel_base + vp.front_overhang, -vp.rear_overhang
        hw = vp.vehicle_width / 2.0
        corners = [(fx, hw), (fx, -hw), (rx, hw), (rx, -hw), (fx, 0.0)]
        cx = np.stack([px + c * a - sn * b for a, b in corners], 1)          # (n, 5) footprint corners
        cy = np.stack([py + sn * a + c * b for a, b in corners], 1)
        v_cap = max(float(np.min(self.v_static[lo:hi])), 1.0)               # for the time to get through
        out = []
        for k in range(len(o)):
            vx, vy = float(o.velocity_x[k]), float(o.velocity_y[k])
            if math.hypot(vx, vy) < 1.0:
                if not self._waiting_at_green(float(o.x[k]), float(o.y[k]), float(o.yaw[k])):
                    continue
                vx, vy = START_SPEED * math.cos(float(o.yaw[k])), START_SPEED * math.sin(float(o.yaw[k]))
            sp = math.hypot(vx, vy)
            ux, uy = vx / sp, vy / sp
            if np.abs(np.cos(math.atan2(vy, vx) - pyaw[0])) > 0.85 and \
                    abs(-uy * (px[0] - o.x[k]) + ux * (py[0] - o.y[k])) < hw + o.width[k]:
                continue                                    # a lead or an oncoming vehicle in this lane
            # the object's swept line over CROSS_TIME (its centre +- half its width, its length along)
            ax, ay = cx - o.x[k], cy - o.y[k]
            along = ax * ux + ay * uy
            lateral = np.abs(-ax * uy + ay * ux)
            touch = (lateral < o.width[k] / 2 + CROSS_MARGIN) & (along > -o.length[k] / 2) & \
                (along < sp * CROSS_TIME + o.length[k] / 2)
            rows = np.nonzero(touch.any(axis=1))[0]
            if not len(rows):
                continue
            j = int(rows[0])
            if math.cos(math.atan2(vy, vx) - pyaw[j]) > 0.85:
                continue                                    # runs along the path there: a lead, not crossing
            # (heading against the path there is a conflict: e.g. oncoming traffic where a
            # turn across its lane starts; oncoming traffic in this lane was skipped above)
            t_obj = max(float(along[j][touch[j]].min()) - o.length[k] / 2, 0.0) / sp
            off = np.nonzero(~touch[j:].any(axis=1))[0]        # first pose past it: this vehicle is clear
            s_clear = float(ps[j + int(off[0])]) if len(off) else float(path.s[hi - 1])
            if t_obj <= self._time_to(s_clear - s0, v0, v_cap) + CROSS_GAP:
                stop = float(ps[j]) - self.p["stop_margin"]
                if stop > s0 + 0.3:                         # only where it can still stop before it
                    out.append((stop, 0.0))
        return out

    def _time_to(self, dist: float, v0: float, v_cap: float) -> float:
        """Time [s] to cover ``dist`` from ``v0``, accelerating at a_acc up to ``v_cap``."""
        v0, a = min(max(v0, 0.0), v_cap), self.a_acc
        d_acc = (v_cap * v_cap - v0 * v0) / (2.0 * a)
        if dist <= d_acc:
            return (math.sqrt(v0 * v0 + 2.0 * a * dist) - v0) / a
        return (v_cap - v0) / a + (dist - d_acc) / v_cap

    def _waiting_at_green(self, x: float, y: float, yaw: float) -> bool:
        """A vehicle standing at most QUEUE_BEHIND behind a stop line (any lane's) whose light
        is green or yellow, in that lane and facing along it (the queue is about to go)."""
        if not self.lights:
            return False
        lanes = self.request.lanes
        for lid, state in self.lights.items():
            if state not in (int(TrafficLightState.GREEN), int(TrafficLightState.YELLOW)):
                continue
            if lid not in self._line_cache:
                try:
                    c = lanes.centerline(lanes.index_of(lid))
                except KeyError:
                    self._line_cache[lid] = None
                    continue
                d = c[-1] - c[-2]
                self._line_cache[lid] = (c[-1], d / max(float(np.hypot(*d)), 1e-9))
            line = self._line_cache[lid]
            if line is None:
                continue
            p, u = line
            rx, ry = x - float(p[0]), y - float(p[1])
            ahead = rx * u[0] + ry * u[1]
            if -QUEUE_BEHIND <= ahead <= 1.0 and abs(-u[1] * rx + u[0] * ry) < 1.5 and \
                    math.cos(yaw - math.atan2(u[1], u[0])) > 0.9:
                return True
        return False

    def _light_stops(self, s0: float, v0: float) -> List[tuple]:
        """Stop points (rear-axle arc length, 0) before the ends of route lanes whose light
        is red, or yellow while a comfortable stop is possible."""
        if not self.lights:
            return []
        vp = self.request.vehicle
        front = vp.wheel_base + vp.front_overhang
        out = []
        for lid, x, y in self.stop_lines:
            state = self.lights.get(lid)
            if state is None:
                continue
            if state == int(TrafficLightState.GREEN):
                self.yellow.pop(lid, None)
                continue
            s_line = self.path.project_s(x, y)
            gap = s_line - (s0 + front)                         # front to the line
            if gap < 0.0 or s_line >= float(self.path.s[-1]) - 1e-6:
                continue                                        # passed, or the route's end
            if state == int(TrafficLightState.YELLOW):
                if lid not in self.yellow:                      # decided once, when it turns yellow
                    self.yellow[lid] = v0 * v0 > 2.0 * self.a_dec * gap
                if self.yellow[lid]:
                    continue                                    # too close to stop comfortably: go
            elif state == int(TrafficLightState.RED) and self.yellow.get(lid) and gap < 1.0:
                continue                                        # went on yellow and is at the line
            out.append((s_line - front - 0.5, 0.0))
        return out

    def _corridor_objects(self, s0: float, v0: float, path: Optional[DensePath] = None,
                          lo: Optional[int] = None, reach: Optional[float] = None) -> List[dict]:
        """Objects whose box (now or after prediction_time) intrudes the corridor of
        ``path`` (default: the current path) ahead of s0: arc length of their rear
        (``s_back``) and front end, speed along the path, class and index."""
        o = self.objects
        if o is None or len(o) == 0:
            return []
        path = self.path if path is None else path
        vp = self.request.vehicle
        half = vp.vehicle_width / 2.0
        front = vp.wheel_base + vp.front_overhang
        if reach is None:
            reach = s0 + vp.wheel_base + vp.front_overhang + v0 * v0 / (2.0 * self.a_dec) + self.p["stop_margin"] + \
                self.p["lookahead"]
        lo = self.i_now if lo is None else lo
        hi = int(np.searchsorted(path.s, min(reach, path.s[-1] + 5.0)))
        if hi <= lo + 1:
            return []
        out = []
        kseg = path.curvature[lo:hi]                    # the sharpest curve from here to each point, signed
        at = np.maximum.accumulate(np.where(np.abs(kseg) >= np.maximum.accumulate(np.abs(kseg)),
                                            np.arange(len(kseg)), 0))
        kmax = kseg[at]
        for k in range(len(o)):
            best = None
            for dt in (0.0, self.p["prediction_time"]):
                ox, oy = o.x[k] + o.velocity_x[k] * dt, o.y[k] + o.velocity_y[k] * dt
                i = path.project(ox, oy, lo, hi)
                yaw_i = float(path.yaw[i])
                rel = float(o.yaw[k]) - yaw_i
                across = abs(math.sin(rel)) * o.length[k] / 2 + abs(math.cos(rel)) * o.width[k] / 2
                along = abs(math.cos(rel)) * o.length[k] / 2 + abs(math.sin(rel)) * o.width[k] / 2
                nx, ny = -math.sin(yaw_i), math.cos(yaw_i)
                # on a curve the front corners swing out beyond the rear axle's track (front^2 k / 2) on
                # the outer side, up to the object: the sharpest curve the vehicle still drives before it
                lat = (ox - path.x[i]) * nx + (oy - path.y[i]) * ny
                k_i = float(kmax[i - lo])
                swing = min(0.5 * front * front * abs(k_i), MAX_SWING) if lat * k_i < 0.0 else 0.0
                if abs(lat) > half + swing + across + self.p["corridor_margin"]:
                    continue
                s_obj = float(path.s[i])
                lon = (ox - path.x[i]) * math.cos(yaw_i) + (oy - path.y[i]) * math.sin(yaw_i)
                if i == len(path.s) - 1:     # past the route's end: along its end direction (not clamped to it)
                    s_obj += max(lon, 0.0)
                elif i == hi - 1 and lon > along:
                    continue                 # beyond the look-ahead (not clamped to its end)
                s_back = s_obj - along
                if s_back < s0:                                  # behind the rear axle: not ahead
                    continue
                v_along = o.velocity_x[k] * math.cos(yaw_i) + o.velocity_y[k] * math.sin(yaw_i)
                if best is None or s_back < best["s_back"]:
                    best = {"s_back": s_back, "s_front": s_obj + along,
                            "v_along": max(float(v_along), 0.0), "cls": ObjectClass(int(o.classification[k])),
                            "k": k}
            if best is not None:
                out.append(best)
        return out


def _smooth(k: np.ndarray, s: np.ndarray, length: float) -> np.ndarray:
    """Moving average of the curvature over ``length`` metres (curvature steps -> ramps)."""
    if length <= 0 or len(s) < 3:
        return k
    ds = float(np.median(np.diff(s)))
    w = max(int(round(length / ds)), 1) | 1
    pad = np.pad(k, w // 2, mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")
