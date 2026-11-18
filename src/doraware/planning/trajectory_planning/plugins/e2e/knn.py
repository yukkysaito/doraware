"""A k-nearest-neighbour imitation policy: a baseline for the e2e planner, trained
on exported samples of an expert (e.g. lane_follow) in a few seconds.

It sees the ego speed, the LiDAR returns in the corridor of the route ahead (the
nearest one along the route, and how fast that distance changed over the last
``RATE_WINDOW``: something crossing clears it, something standing closes in; no
labels, no object list), the distance to the next red or yellow light on the route
(ground truth light states: ``traffic_lights``) and to the goal. It predicts how far
along the route base_link will be at each ``step`` (the distance-weighted mean of
the k nearest training samples; near the goal also relative to their goals, so it
stops where they stopped: at the goal) and places those positions on the route: the
route gives the lateral motion, the samples the longitudinal one. It knows nothing
it has not seen in its samples (e.g. traffic crossing the route before it enters
the corridor, or a state its expert never got into: an expert that brakes early
for a pedestrian about to cross never shows what to do with one suddenly 3 m in
front), so the learned progress is bounded by one explicit rule, ``keep_clear``:
base_link stays the vehicle's front length plus ``KEEP_CLEAR`` behind the nearest
return in the vehicle's own corridor (half width + ``CLAMP_MARGIN``), that return
moving on along the route at its measured speed if that is at least ``MOVING``
(else it counts as standing).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from doraware.interfaces import TrafficLightState
from doraware.planning.trajectory_planning.plugins.e2e.observation import Observation
from doraware.planning.trajectory_planning.plugins.e2e.policy import Samples

CAP = 30.0               # [m] distances beyond this are all "far"
HALF_WIDTH = 1.5         # [m] corridor half width around the route for LiDAR returns
Z_RANGE = (0.3, 2.2)     # [m] returns at these heights above base_link are obstacles (the rest: ground, overhangs)
STEP = 0.5               # [s]
N_STEPS = 10             # 5 s
KEEP_CLEAR = 1.0         # [m] gap kept to the nearest return in the vehicle's corridor
CLAMP_MARGIN = 0.3       # [m] the clamp's corridor: the vehicle's half width plus this
MOVING = 1.0             # [m/s] a return slower than this along the route counts as standing (the clamp)
RATE_WINDOW = 0.5        # [s] the free distance's rate of change is taken over this
RATE_CAP = 10.0          # [m/s]
STILL = 0.05             # [m] training: a sample not moving more than this in the N_STEPS (standing on)
#: feature units: speed [m/s], free distance [m], its rate [m/s], light / goal / stop line distance [m]
SCALE = np.array([0.5, 2.0, 1.0, 2.0, 2.0, 2.0])
LAYOUT = 3               # model file layout (features, outputs)


def along(route: np.ndarray, pts: np.ndarray, half_width: float) -> np.ndarray:
    """Arc length along the route polyline of the points' projections, for points within
    ``half_width`` of it (others: inf)."""
    if len(route) < 2 or not len(pts):
        return np.full(len(pts), np.inf)
    a, seg = route[:-1], np.diff(route, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    s_route = np.concatenate([[0.0], np.cumsum(L)])
    rx, ry = pts[:, None, 0] - a[None, :, 0], pts[:, None, 1] - a[None, :, 1]
    u = np.clip((rx * seg[None, :, 0] + ry * seg[None, :, 1]) / np.maximum(L * L, 1e-12)[None, :], 0.0, 1.0)
    d = np.hypot(rx - u * seg[None, :, 0], ry - u * seg[None, :, 1])
    k = np.argmin(d, axis=1)
    i = np.arange(len(pts))
    out = s_route[k] + u[i, k] * L[k]
    out[d[i, k] > half_width] = np.inf
    return out


def free_distance(obs: Observation, half_width: float = HALF_WIDTH) -> float:
    """Arc length along the route to the nearest LiDAR return within ``half_width`` of it (CAP: none)."""
    free = CAP
    if obs.lidar is not None and len(obs.lidar) and len(obs.route) >= 2:
        p = obs.lidar
        m = (p[:, 2] > Z_RANGE[0]) & (p[:, 2] < Z_RANGE[1]) & (p[:, 0] > -1.0) & (p[:, 0] < CAP + 10.0) & \
            (np.abs(p[:, 1]) < CAP + 10.0)
        if m.any():
            free = min(free, float(np.min(along(obs.route, p[m][:, :2].astype(float), half_width))))
    return free


class FreeRate:
    """The free distance's rate of change over RATE_WINDOW, from the observations seen in
    order (online: every tick; training: the samples of a run in time order), and the
    speed along the route of what it measures (the rate plus the ego's mean speed over
    the same window: the ego's own motion taken out). A gap or a jump back in time
    starts over (rate 0, speed unknown: 0)."""

    def __init__(self):
        self.hist: list = []
        self.object_speed = 0.0

    def update(self, t: float, free: float, speed: float = 0.0) -> float:
        if self.hist and (t < self.hist[-1][0] - 1e-9 or t - self.hist[-1][0] > 1.0):
            self.hist = []
        self.hist.append((t, free, speed))
        while len(self.hist) > 1 and t - self.hist[1][0] >= RATE_WINDOW - 1e-9:
            self.hist.pop(0)
        t0, f0 = self.hist[0][:2]
        self.object_speed = 0.0
        if t - t0 < 0.5 * RATE_WINDOW:
            return 0.0
        rate = (free - f0) / (t - t0)
        v = np.array([h[2] for h in self.hist])
        self.object_speed = float(rate + (v[1:] + v[:-1]).sum() / 2.0 / (len(v) - 1))   # trapezoid mean
        return float(np.clip(rate, -RATE_CAP, RATE_CAP))


def features(obs: Observation, rate: Optional[FreeRate] = None) -> np.ndarray:
    """The policy's features of ``obs``; ``rate`` tracks the free distance (updated here;
    None: rate 0, e.g. a single observation)."""
    free = free_distance(obs)
    r = rate.update(obs.t, free, obs.speed) if rate is not None else 0.0
    light = CAP
    for d, state in obs.lights:
        if d >= 0.0 and int(state) in (int(TrafficLightState.RED), int(TrafficLightState.YELLOW)):
            light = min(light, float(d))
            break
    # the next stop line whatever its light: an expert stands near junctions also on green (yielding
    # to crossing or oncoming traffic), never far from one with the road free
    line = min([float(d) for d, _ in obs.lights if d >= 0.0] + [CAP])
    goal = min(obs.goal, CAP)
    return np.array([obs.speed, free, r, light, goal, line]) / SCALE


def progress(future: np.ndarray, n: int = N_STEPS) -> np.ndarray:
    """Distance travelled up to each future position (positions ``STEP`` apart, from the
    origin); a shorter future (the end of a run) holds its last value."""
    pts = np.vstack([[0.0, 0.0], np.asarray(future, float).reshape(-1, 2)])
    s = np.cumsum(np.hypot(*np.diff(pts, axis=0).T))
    if not len(s):
        return np.zeros(n)
    return np.concatenate([s, np.full(max(n - len(s), 0), s[-1])])[:n]


class KnnPolicy:
    step = STEP
    needs = {"lidar", "traffic_lights"}

    def __init__(self, X: np.ndarray, Y: np.ndarray, G: np.ndarray, k: int = 8):
        """``X`` features, ``Y`` progress at the steps, ``G`` the distance to the goal of each sample."""
        self.X, self.Y, self.G, self.k = np.asarray(X, float), np.asarray(Y, float), np.asarray(G, float), int(k)
        if len(self.X) < self.k:
            raise ValueError(f"knn policy: {len(self.X)} samples, need at least k = {self.k}")
        self.rate = FreeRate()

    @classmethod
    def train(cls, samples: Samples, params: Optional[Dict[str, Any]] = None) -> "KnnPolicy":
        X, Y, G = [], [], []
        rate = FreeRate()
        for obs, future in samples:
            if obs.lidar is None:
                continue                      # a sample without a scan teaches nothing about obstacles
            f, y = features(obs, rate), progress(future)
            if X and y[-1] < STILL and Y[-1][-1] < STILL and np.allclose(f, X[-1], atol=1e-3):
                continue                      # standing on with nothing changed: one sample for the
                                              # whole wait (else a long wait for something the features
                                              # do not show outvotes every start from rest)
            X.append(f)
            Y.append(y)
            G.append(obs.goal)
        return cls(np.array(X).reshape(-1, len(SCALE)), np.array(Y).reshape(-1, N_STEPS), np.array(G),
                   int((params or {}).get("k", 8)))

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            np.savez_compressed(f, X=self.X, Y=self.Y, G=self.G, k=self.k, step=self.step, layout=LAYOUT)

    @classmethod
    def load(cls, path) -> "KnnPolicy":
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"knn policy: no model file {path} (train one: doraware dataset train)")
        z = np.load(path)
        if "layout" not in z or int(z["layout"]) != LAYOUT or abs(float(z["step"]) - STEP) > 1e-9:
            raise ValueError(f"knn policy: {path} was trained for another feature / output layout: train it again")
        return cls(z["X"], z["Y"], z["G"], int(z["k"]))

    def predict(self, obs: Observation) -> np.ndarray:
        f = features(obs, self.rate)
        d = np.linalg.norm(self.X - f, axis=1)
        nn = np.argpartition(d, self.k - 1)[:self.k]
        w = 1.0 / (d[nn] + 1e-3)
        w /= w.sum()
        s = (w[:, None] * self.Y[nn]).sum(0)
        g = self.G[nn]
        if obs.goal < CAP and np.all(g < CAP):        # near the goal: progress relative to their goals
            s = obs.goal + (w[:, None] * (self.Y[nn] - g[:, None])).sum(0)
        s = np.minimum(np.maximum.accumulate(np.maximum(s, 0.0)),
                       keep_clear(obs, f[1] * SCALE[1], self.rate.object_speed))
        return place_on_route(obs.route, s)


def keep_clear(obs: Observation, free_feature: float, object_speed: float) -> np.ndarray:
    """The most progress at each step that keeps the vehicle's front ``KEEP_CLEAR`` behind
    the nearest return in its corridor, that return moving on at ``object_speed`` if it is
    the return that speed was measured on (``free_feature``, the wider corridor's) and at
    least ``MOVING``, else standing; inf without one or without the vehicle's size."""
    t = STEP * np.arange(1, N_STEPS + 1)
    front, width = obs.vehicle.get("front"), obs.vehicle.get("width")
    if front is None or width is None:
        return np.full(N_STEPS, np.inf)
    free = free_distance(obs, width / 2.0 + CLAMP_MARGIN)
    if free >= CAP:
        return np.full(N_STEPS, np.inf)
    moving = object_speed if abs(free - free_feature) < 0.5 and object_speed >= MOVING else 0.0
    ahead = free + moving * t
    return np.maximum(ahead - front - KEEP_CLEAR, 0.0)


def place_on_route(route: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Positions at arc lengths ``s`` along the route polyline (held at its end)."""
    if len(route) < 2:
        return np.zeros((len(s), 2))
    seg = np.diff(route, axis=0)
    s_route = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    s = np.clip(s, 0.0, s_route[-1])
    return np.stack([np.interp(s, s_route, route[:, 0]), np.interp(s, s_route, route[:, 1])], 1)
