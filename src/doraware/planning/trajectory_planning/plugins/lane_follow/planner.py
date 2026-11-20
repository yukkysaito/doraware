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
  (``START_SPEED`` along its heading), and so does one standing with its front over its
  stop line (at most ``CLEARING_REACH``) when its light is red (in the junction, it clears
  it: a far turner that waited there for the oncoming traffic), along each movement of its
  lane (its successors in the lane map: it may turn), as does one standing on a lane through
  the junction whose light is red; a vehicle moving on a curved lane (a turn) is predicted
  along that lane (and straight on too where its lane splits); a vehicle moving off counts
  at least ``START_SPEED``; at its stop point (at most ``CREEP_SPEED``, its footprint not yet
  touching the line) it stays there, already in the line it goes on through; one
  approaching a red light that it can stop at (at most ``RED_DECEL``) is not crossing; one
  following this vehicle (behind it, along its heading) is not, it yields;
* the junction kept clear: it does not cross a signalised stop line while an object in its
  corridor would make it stop with its body inside the junction;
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
past the obstacle and shifted back. On a street with one lane each way (no
same-direction neighbour; ``LaneMap`` OPPOSITE beside it) it passes through the
oncoming lane instead, once the obstacle has stood ``PARKED_TIME``, its own lane
is free for a vehicle length after it (room to go back in: never a queue up to a
junction) and no oncoming object reaches the pass before it would end
(``ONCOMING_SLACK``); until then it waits where it can still move out
(``pass_wait``), not at the stop margin. Otherwise the vehicle stops and waits. A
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
ON_LANES = (int(ObjectClass.CAR), int(ObjectClass.TRUCK), int(ObjectClass.BUS), int(ObjectClass.MOTORCYCLE))
TURN_MATCH = 1.0      # [m] a moving vehicle this close to a lane's centreline (facing along it) is on it
TURN_ANGLE = 0.35     # [rad] ... and if the lane turns more than this ahead, it is predicted along it
ALONG_MARGIN = 0.4    # [m] lateral clearance from a predicted lane running against the path
CREEP_SPEED = 1.5     # [m/s] at most this slow at its stop point for a crossing vehicle, it stays there
CLEARING_REACH = 6.0  # [m] front over its stop line on red: a standing vehicle there is clearing the junction
RED_DECEL = 3.0       # [m/s^2] a vehicle approaching a red light that needs no more to stop stops there
RED_LOOK = 60.0       # [m] ... from this far before its stop line
QUEUE_DISTANCE = 40.0 # [m] a stopped vehicle this close to a stop line with a light ahead is queuing
REAR_TIME = 4.0       # [s] a faster vehicle behind in the neighbour lane must be this far away in time
PASS_LOOKAHEAD = 20.0     # [m] a stopped vehicle to pass is looked for this much further ahead
MAX_SWING = 1.2           # [m] the most the corridor widens on a curve for the front's swing
RETURN_CHECK = 3.0        # [m] before moving back after passing, the own lane is checked again
RETURN_DELAY = 3.0        # [m] and moving back put off this much at a time while it is not clear
PARKED_TIME = 5.0         # [s] passed through the oncoming lane only once it has stood this long
ONCOMING_SLACK = 3.0      # [s] oncoming traffic must arrive this much later than the pass would end
ONCOMING_REACH = 200.0    # [m] how far beyond the pass oncoming traffic is looked for
ONCOMING_ROOM = 12.0      # [m] more room left to a vehicle coming the other way in its lane (to go back in)

PARAMS = ("stop_margin", "corridor_margin", "prediction_time", "clear_time", "comfort_deceleration", "lookahead",
          "time_gap", "lead_min_speed", "curvature_smoothing", "lane_change_length", "lane_change_margin")
PASSABLE = {ObjectClass.UNKNOWN, ObjectClass.CAR, ObjectClass.TRUCK, ObjectClass.BUS, ObjectClass.STATIC_OBSTACLE}
VEHICLE_CLASSES = {ObjectClass.CAR, ObjectClass.TRUCK, ObjectClass.BUS, ObjectClass.MOTORCYCLE, ObjectClass.BICYCLE}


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
        self._move_cache: Dict[int, List[np.ndarray]] = {}   # lane id -> its successors' centrelines
        self._geo_cache: Optional[tuple] = None      # every lane's centreline points (stacked), see _lane_geometry
        self._standing: Dict[int, float] = {}           # object id -> time since when it stands
        self.pass_wait: Optional[float] = None           # base arc length (rear axle): wait there to pass
        self.pass_for: Optional[int] = None              # ... the object it waits to pass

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
        self.stop_lines, self.yellow, self._line_cache, self._move_cache = [], {}, {}, {}
        self._geo_cache = None
        for lid in request.route.lane_ids:           # where each route lane ends (a possible stop line)
            c = request.lanes.centerline(request.lanes.index_of(int(lid)))
            self.stop_lines.append((int(lid), float(c[-1, 0]), float(c[-1, 1])))
        self.neighbors = {side: neighbor_offset(request.lanes, request.route, self.base, side)
                          for side in (LaneRelation.LEFT_NEIGHBOR, LaneRelation.RIGHT_NEIGHBOR,
                                       LaneRelation.OPPOSITE)}
        self._standing, self.pass_wait, self.pass_for = {}, None, None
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
        self._note_standing(t)
        if self._maybe_change_lane(x, y, v_meas, t):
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
    def _note_standing(self, t: float) -> None:
        """Since when each object stands (for passing through the oncoming lane)."""
        o = self.objects
        if o is None:
            return
        now = {}
        for k in range(len(o)):
            i = int(o.object_id[k])
            if math.hypot(float(o.velocity_x[k]), float(o.velocity_y[k])) < self.p["lead_min_speed"]:
                now[i] = self._standing.get(i, t)
        self._standing = now

    def _maybe_change_lane(self, x: float, y: float, v: float, t: float = 0.0) -> bool:
        """Start passing a stationary obstacle through a free neighbour lane if
        possible (on a street with one lane each way, through the oncoming lane: only
        an obstacle that has stood for ``PARKED_TIME``, with no oncoming traffic before
        the pass would end and room to go back in after it); returns True when the
        path was replaced."""
        base = self.base
        sb_now = base.project_s(x, y)
        held, held_for = self.pass_wait, self.pass_for
        self.pass_wait = None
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
            for side in (LaneRelation.LEFT_NEIGHBOR, LaneRelation.RIGHT_NEIGHBOR, LaneRelation.OPPOSITE):
                off = self.neighbors[side][sel]
                if len(off) == 0 or not np.all(np.isfinite(off)):
                    continue
                width = float(np.mean(off))
                free = self._lane_free(width, s_out - 5.0, s_back + L + 5.0) and self._rear_free(width, s_out, v)
                if side == LaneRelation.OPPOSITE:
                    if any(np.isfinite(self.neighbors[n][sel]).any()
                           for n in (LaneRelation.LEFT_NEIGHBOR, LaneRelation.RIGHT_NEIGHBOR)):
                        continue                            # a road with lanes beside: not against traffic
                    ok = self._oncoming_ok(ob, width, sb_now, s_back + L, v, t)
                    oid = int(self.objects.object_id[ob["k"]])
                    if ok is None or (ok and not free) or (held is not None and held_for == oid):
                        # not yet: wait where it can still move out (and keep waiting there for that one:
                        # a moment's doubt let it roll on, too close to ever pass)
                        hold = ob["s_back"] - front - L - 3.0      # (1 m short of the latest start)
                        self.pass_wait = hold if self.pass_wait is None else min(self.pass_wait, hold)
                        self.pass_for = oid
                    if not ok:
                        continue
                if not free:
                    continue
                profile = lane_change_profile(base.s, s_out, s_back, L, width)
                self._set_path(shifted(base, profile))
                self.window, self.hold_s, self.clear_since = None, None, None
                self.lane_change_end, self.pass_wait = s_back + L, None
                self.lane_changes.append({"side": side.name, "s_out": s_out, "s_back": s_back, "width": width,
                                          "object": int(self.objects.object_id[ob["k"]])})
                return True
        return False

    def _oncoming_ok(self, ob: dict, offset: float, sb_now: float, s_end: float, v: float,
                     t: float) -> Optional[bool]:
        """Passing ``ob`` through the oncoming lane (``offset`` to the side) until ``s_end``: the own
        lane is free for a vehicle length after it (room to go back in; else False), it has stood
        for ``PARKED_TIME`` and no oncoming object reaches the pass before it would end
        (``ONCOMING_SLACK`` later; the pass at most at the speed limit, from the speed now): True,
        else None (not yet)."""
        o = self.objects
        vp = self.request.vehicle
        if not self._lane_free(0.0, ob["s_front"], s_end + vp.vehicle_length + 5.0):
            # no room to go back in after it: a queue standing there (to a junction) is waited behind,
            # one moving on there will leave room (wait where it can still move out: up close behind
            # the parked one, it could never pass)
            return None if self._moving_in(ob["s_front"], s_end + vp.vehicle_length + 5.0) else False
        since = self._standing.get(int(o.object_id[ob["k"]]))
        if since is None or t - since < PARKED_TIME:
            return None
        dist = s_end - sb_now
        v_top = max(self.v_max, 0.5)
        t_acc = max(v_top - v, 0.0) / self.a_acc
        d_acc = (v + v_top) / 2.0 * t_acc
        t_pass = t_acc + max(dist - d_acc, 0.0) / v_top if d_acc < dist else \
            (math.sqrt(v * v + 2.0 * self.a_acc * dist) - v) / self.a_acc
        base = self.base
        half = vp.vehicle_width / 2.0
        for k in range(len(o)):
            i = base.project(float(o.x[k]), float(o.y[k]))
            if not s_end < base.s[i] <= s_end + ONCOMING_REACH or i == len(base.s) - 1:
                continue
            nx, ny = -math.sin(base.yaw[i]), math.cos(base.yaw[i])
            lateral = (o.x[k] - base.x[i]) * nx + (o.y[k] - base.y[i]) * ny
            if abs(lateral - offset) > half + o.width[k] / 2 + self.p["lane_change_margin"]:
                continue
            closing = -(o.velocity_x[k] * math.cos(base.yaw[i]) + o.velocity_y[k] * math.sin(base.yaw[i]))
            gap = float(base.s[i]) - o.length[k] / 2 - s_end
            if gap < self.p["stop_margin"] + max(closing, 0.0) * (t_pass + ONCOMING_SLACK):
                return None
        return True

    def _moving_in(self, s_lo: float, s_hi: float) -> bool:
        """An object moving along the base path in its lane between arc lengths s_lo and s_hi."""
        o, base = self.objects, self.base
        half = self.request.vehicle.vehicle_width / 2.0
        for k in range(len(o)):
            i = base.project(float(o.x[k]), float(o.y[k]))
            if not s_lo <= base.s[i] <= s_hi:
                continue
            nx, ny = -math.sin(base.yaw[i]), math.cos(base.yaw[i])
            if abs((o.x[k] - base.x[i]) * nx + (o.y[k] - base.y[i]) * ny) > half + o.width[k] / 2:
                continue
            if math.hypot(float(o.velocity_x[k]), float(o.velocity_y[k])) >= self.p["lead_min_speed"]:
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
                if i == 0 and (ox - base.x[0]) * math.cos(base.yaw[0]) + (oy - base.y[0]) * math.sin(base.yaw[0]) < \
                        -o.length[k] / 2:
                    continue                                # behind the route's start (not clamped to it)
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
            if ob.get("against") and ob["cls"] in VEHICLE_CLASSES:
                gap += ONCOMING_ROOM                    # one coming the other way in this lane (passing one
                                                        # parked on its side): room to go back into its own
            out.append((s_back - front - gap, v_lead))
        out += self._box_stops(s0, v0)
        out += self._light_stops(s0, v0)
        out += self._crossing_stops(s0, v0)
        if self.pass_wait is not None:                   # waiting to pass through the oncoming lane
            out.append((self.pass_wait, 0.0))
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

    def _box_stops(self, s0: float, v0: float) -> List[tuple]:
        """Keep the junction clear: a stop at a signalised stop line ahead (any light) when an
        object standing in the corridor would leave this vehicle standing inside the junction
        beyond it (its rear short of the junction's exit, the end of the next route lane),
        where it would block the crossing traffic."""
        if not self.lights or self.objects is None or len(self.objects) == 0:
            return []
        vp = self.request.vehicle
        front = vp.wheel_base + vp.front_overhang
        out = []
        for k, (lid, x, y) in enumerate(self.stop_lines[:-1]):
            if lid not in self.lights:
                continue
            s_line = self.path.project_s(x, y)
            if s_line - (s0 + front) < 0.5:
                continue                                        # at or past the line: committed
            _, xe, ye = self.stop_lines[k + 1]
            s_exit = self.path.project_s(xe, ye)
            for ob in self._corridor_objects(s0, v0, reach=s_exit + vp.rear_overhang + front + self.p["stop_margin"]):
                sb = ob["s_back"] - front - self.p["stop_margin"]          # where it would stop behind it
                if ob["v_along"] < self.p["lead_min_speed"] and s_line - front < sb and sb - vp.rear_overhang < s_exit:
                    out.append((s_line - front - 0.5, 0.0))
                    break
            break                                               # the next signalised junction only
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
            bx, by = float(o.x[k]) - px[0], float(o.y[k]) - py[0]
            if bx * c[0] + by * sn[0] < rx - o.length[k] / 2 and math.cos(float(o.yaw[k]) - pyaw[0]) > 0.7 and \
                    abs(-bx * sn[0] + by * c[0]) < hw + o.width[k] / 2:
                continue                                    # following this vehicle: it yields, not this one
            if math.hypot(vx, vy) < 1.0:
                moves = self._clearing_on_red(float(o.x[k]), float(o.y[k]), float(o.yaw[k]), float(o.length[k]))
                if not moves and self.lights and int(o.classification[k]) in ON_LANES:
                    moves = self._clearing_inside(float(o.x[k]), float(o.y[k]), float(o.yaw[k]), float(o.length[k]))
                if moves:
                    out += self._sweep_stops(px, py, ps, pyaw, s0, v0, v_cap, moves, float(o.width[k]),
                                             START_SPEED, hi)
                    continue
                if not self._waiting_at_green(float(o.x[k]), float(o.y[k]), float(o.yaw[k])):
                    continue
                vx, vy = START_SPEED * math.cos(float(o.yaw[k])), START_SPEED * math.sin(float(o.yaw[k]))
            elif self._stopping_at_red(float(o.x[k]), float(o.y[k]), math.atan2(vy, vx), math.hypot(vx, vy),
                                       float(o.length[k])):
                continue                                    # it stops at its red light first
            sp = math.hypot(vx, vy)
            ux, uy = vx / sp, vy / sp
            if math.hypot(float(o.velocity_x[k]), float(o.velocity_y[k])) >= 1.0 and \
                    int(o.classification[k]) in ON_LANES and \
                    math.hypot(float(o.x[k]) - px[0], float(o.y[k]) - py[0]) < CROSS_REACH + sp * CROSS_TIME:
                sp = max(sp, START_SPEED)                   # (moving off, it speeds up)
                turns, straight = self._turning(float(o.x[k]), float(o.y[k]), math.atan2(vy, vx), sp,
                                                float(o.length[k]))
                if turns:                                   # on a curved lane: along it
                    out += self._sweep_stops(px, py, ps, pyaw, s0, v0, v_cap, turns, float(o.width[k]), sp, hi)
                    if not straight:                        # (and straight on if a lane there goes on so)
                        continue
            if np.abs(np.cos(math.atan2(vy, vx) - pyaw[0])) > 0.85 and \
                    abs(-uy * (px[0] - o.x[k]) + ux * (py[0] - o.y[k])) < max(hw, o.width[k] / 2):
                continue                                    # a lead or an oncoming vehicle in this lane
                # (its line within half a width of this one; mid-turn, the next lane's is not)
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
                elif j > 0 and v0 <= CREEP_SPEED:           # crept up to it, not in it yet: stay there
                    out.append((s0, 0.0))
        return out

    def _lanes_at(self, x: float, y: float, yaw: float) -> Dict[int, int]:
        """The lanes (index -> nearest stacked point of ``_lane_geometry``) whose centreline
        passes within TURN_MATCH of this pose, facing along it."""
        g = self._lane_geometry()
        if g is None:
            return {}
        pts, head = g[0], g[2]
        best: Dict[int, int] = {}
        near = np.nonzero((np.abs(pts[:, 0] - x) < TURN_MATCH) & (np.abs(pts[:, 1] - y) < TURN_MATCH))[0]
        for p in near:
            d = math.hypot(pts[p, 0] - x, pts[p, 1] - y)
            if d > TURN_MATCH or math.cos(head[p] - yaw) < 0.9:
                continue
            q = best.get(int(g[3][p]))
            if q is None or d < math.hypot(pts[q, 0] - x, pts[q, 1] - y):
                best[int(g[3][p])] = int(p)
        return best

    def _along(self, li: int, p: int, speed: float, length: float) -> tuple:
        """Lane ``li``'s centreline from a vehicle at its point ``p`` (its rear to CROSS_TIME
        ahead at ``speed``) with the arc length of the points past its front."""
        pts, arc, spans = self._geo_cache[0], self._geo_cache[1], self._geo_cache[5]
        a, b = spans[li]
        rel = arc[a:b] - arc[p] - length / 2.0
        keep = (rel >= -length) & (rel <= speed * CROSS_TIME)
        return pts[a:b][keep], np.maximum(rel[keep], 0.0)

    def _turning(self, x: float, y: float, yaw: float, speed: float, length: float) -> tuple:
        """A moving vehicle on a curved lane of the map (within TURN_MATCH of its centreline,
        facing along it, the heading turning by more than TURN_ANGLE over the rest of it): that
        lane's centreline from its rear to CROSS_TIME ahead, with the arc length of the points
        past its front (as ``_clearing_on_red``; [] if it is on no curved lane), and whether it
        is also on a lane that goes on straight (at a lane's split it may take either)."""
        out, straight = [], False
        lanes = self._lanes_at(x, y, yaw)
        for li, p in lanes.items():
            if abs(math.remainder(float(self._geo_cache[4][li] - self._geo_cache[2][p]), 2 * math.pi)) >= TURN_ANGLE:
                out.append(self._along(li, p, speed, length))
            else:
                straight = True
        return out, straight or not lanes

    def _clearing_inside(self, x: float, y: float, yaw: float, length: float) -> List[tuple]:
        """A vehicle standing on a lane through a junction (one succeeding a lane that ends at a
        stop line) whose light is red: it is in the junction and about to clear it, along that
        lane (as ``_clearing_on_red``)."""
        out = []
        lanes = self.request.lanes
        for li, p in self._lanes_at(x, y, yaw).items():
            sel = (np.asarray(lanes.relation_to) == li) & \
                (np.asarray(lanes.relation_type) == int(LaneRelation.SUCCESSOR))
            pred = [int(lanes.lane_id[int(i)]) for i in np.asarray(lanes.relation_from)[sel]]
            if any(self.lights.get(q) == int(TrafficLightState.RED) for q in pred):
                out.append(self._along(li, p, START_SPEED, length))
        return out

    def _lane_geometry(self) -> Optional[tuple]:
        """Every lane of the map's centreline points (stacked): position, arc length, heading,
        lane index; each lane's end heading and its point span (None for an empty map)."""
        if self._geo_cache is None:
            lanes = self.request.lanes
            pts, arc, head, lane, end_head, spans, n = [], [], [], [], {}, {}, 0
            for i in range(len(lanes.lane_id)):
                c = lanes.centerline(i)
                if len(c) < 2:
                    continue
                dc = np.diff(c, axis=0)
                h = np.unwrap(np.arctan2(dc[:, 1], dc[:, 0]))
                pts.append(c)
                arc.append(np.concatenate([[0.0], np.cumsum(np.hypot(*dc.T))]))
                head.append(np.append(h, h[-1]))
                lane.append(np.full(len(c), i))
                end_head[i], spans[i], n = float(h[-1]), (n, n + len(c)), n + len(c)
            self._geo_cache = (np.concatenate(pts), np.concatenate(arc), np.concatenate(head),
                               np.concatenate(lane), end_head, spans) if pts else ()
        return self._geo_cache or None

    def _sweep_stops(self, px, py, ps, pyaw, s0, v0, v_cap, sweeps, width, speed, hi) -> List[tuple]:
        """Stop points for a vehicle following known centrelines (``_clearing_on_red``,
        ``_turning``): the swept band of each (its half width plus CROSS_MARGIN round the
        centreline) against this vehicle's footprint (its rectangle at the path poses ``px``,
        ``py``, ``pyaw``, stations ``ps``), the vehicle at ``speed`` (the same rule as for
        crossing traffic)."""
        vp = self.request.vehicle
        fx, rx, hw = vp.wheel_base + vp.front_overhang, -vp.rear_overhang, vp.vehicle_width / 2.0
        cos, sin = np.cos(pyaw)[:, None], np.sin(pyaw)[:, None]
        out = []
        for c, sc in sweeps:
            if len(c) < 2:
                continue
            ex, ey = c[:, 0] - px[:, None], c[:, 1] - py[:, None]             # (n, m)
            lx, ly = ex * cos + ey * sin, -ex * sin + ey * cos                  # in the footprint's frame
            d = np.hypot(np.maximum(np.maximum(rx - lx, lx - fx), 0.0), np.maximum(np.abs(ly) - hw, 0.0))
            dc = c[np.minimum(np.arange(len(c)) + 1, len(c) - 1)] - c[np.maximum(np.arange(len(c)) - 1, 0)]
            hc = np.arctan2(dc[:, 1], dc[:, 0])                 # the centreline's heading at each point
            cosd = np.cos(hc[None, :] - pyaw[:, None])
            # running across the path, its band is half its width plus CROSS_MARGIN; against
            # it (the next lane's traffic beside) only plus ALONG_MARGIN, so the next lane does
            # not graze it; running along it, it is a lead (followed in the corridor)
            touch = d < width / 2.0 + np.where(cosd < -0.85, ALONG_MARGIN, CROSS_MARGIN)   # (n, m)
            hit = touch & (cosd <= 0.85)
            rows = np.nonzero(hit.any(axis=1))[0]
            if not len(rows):
                continue
            j = int(rows[0])
            t_obj = float(sc[hit[j]].min()) / speed
            off = np.nonzero(~touch[j:].any(axis=1))[0]
            s_clear = float(ps[j + int(off[0])]) if len(off) else float(self.path.s[hi - 1])
            if t_obj <= self._time_to(s_clear - s0, v0, v_cap) + CROSS_GAP:
                stop = float(ps[j]) - self.p["stop_margin"]
                if stop > s0 + 0.3:
                    out.append((stop, 0.0))
                elif j > 0 and v0 <= CREEP_SPEED:           # at its stop point, not in the band yet:
                    out.append((s0, 0.0))            # stay (it is clearing, it goes first)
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
        ahead = self._before_line(x, y, yaw, (int(TrafficLightState.GREEN), int(TrafficLightState.YELLOW)))
        return any(-QUEUE_BEHIND <= a <= 1.0 for _, a in ahead)

    def _clearing_on_red(self, x: float, y: float, yaw: float, length: float) -> List[tuple]:
        """A vehicle standing with its front over a stop line (any lane's, by at most
        CLEARING_REACH) whose light is red, in that lane and facing along it: it entered the
        junction before the light changed and is about to clear it, by any of the movements
        from that lane. Each movement's centreline with the arc length (from the line) of
        its points, past the vehicle's front ([] if it is not clearing)."""
        out = []
        for lid, a in self._before_line(x, y, yaw, (int(TrafficLightState.RED),)):
            if not 0.5 < a + length / 2.0 <= CLEARING_REACH:
                continue
            for c in self._movements(lid):
                s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
                keep = s > a + length / 2.0
                out.append((c[keep], s[keep] - a - length / 2.0))
        return out

    def _movements(self, lid: int) -> List[np.ndarray]:
        """Centrelines of the lanes succeeding lane ``lid`` (its movements through the junction)."""
        if lid not in self._move_cache:
            lanes = self.request.lanes
            try:
                i = lanes.index_of(lid)
            except KeyError:
                self._move_cache[lid] = []
                return []
            sel = (np.asarray(lanes.relation_from) == i) & \
                (np.asarray(lanes.relation_type) == int(LaneRelation.SUCCESSOR))
            self._move_cache[lid] = [lanes.centerline(int(j)) for j in np.asarray(lanes.relation_to)[sel]]
        return self._move_cache[lid]

    def _stopping_at_red(self, x: float, y: float, yaw: float, speed: float, length: float) -> bool:
        """A vehicle approaching a stop line whose light is red, in that lane and facing along
        it, within RED_LOOK and able to stop there at RED_DECEL (it will not cross)."""
        for _, a in self._before_line(x, y, yaw, (int(TrafficLightState.RED),)):
            gap = -a - length / 2.0                         # its front to the line
            if 0.5 < gap <= RED_LOOK and speed * speed / (2.0 * gap) <= RED_DECEL:
                return True
        return False

    def _before_line(self, x: float, y: float, yaw: float, states) -> List[tuple]:
        """For each stop line (any lane's end with a light in ``states``) that this pose is in
        the lane of and faces along: (lane id, how far the pose is past it; negative: before it)."""
        out: List[tuple] = []
        if not self.lights:
            return out
        lanes = self.request.lanes
        for lid, state in self.lights.items():
            if state not in states:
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
            if abs(-u[1] * rx + u[0] * ry) < 1.5 and math.cos(yaw - math.atan2(u[1], u[0])) > 0.9:
                out.append((lid, rx * u[0] + ry * u[1]))
        return out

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
                # the outer side: the sharpest curve the rear axle drives while the front passes the object
                # (from ``front`` before its back to its front; not a turn already done: TR-004 stood for
                # ever after a left turn for a bus at its stop in the oncoming lane 13 m on)
                lat = (ox - path.x[i]) * nx + (oy - path.y[i]) * ny
                s_i = float(path.s[i])
                w0 = max(int(np.searchsorted(path.s, s_i - along - front)), lo)
                w1 = max(min(int(np.searchsorted(path.s, s_i + along, side="right")), hi), w0 + 1)
                kwin = path.curvature[w0:w1]
                k_i = float(kwin[int(np.argmax(np.abs(kwin)))])
                swing = min(0.5 * front * front * abs(k_i), MAX_SWING) if lat * k_i < 0.0 else 0.0
                if abs(lat) > half + swing + across + self.p["corridor_margin"]:
                    continue
                s_obj = float(path.s[i])
                lon = (ox - path.x[i]) * math.cos(yaw_i) + (oy - path.y[i]) * math.sin(yaw_i)
                if i == len(path.s) - 1:     # past the route's end: along its end direction (not clamped to it)
                    s_obj += max(lon, 0.0)
                elif i == hi - 1 and lon > along:
                    continue                 # beyond the look-ahead (not clamped to its end)
                if i == lo and lon < -along:
                    continue                 # behind the search's start (not clamped to it: TR-010 stood
                                             # for ever for people walking 70 m behind on its street)
                s_back = s_obj - along
                if s_back < s0:                                  # behind the rear axle: not ahead
                    continue
                v_along = o.velocity_x[k] * math.cos(yaw_i) + o.velocity_y[k] * math.sin(yaw_i)
                if best is None or s_back < best["s_back"]:
                    best = {"s_back": s_back, "s_front": s_obj + along,
                            "v_along": max(float(v_along), 0.0), "cls": ObjectClass(int(o.classification[k])),
                            "k": k, "against": math.cos(rel) < -0.7}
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
