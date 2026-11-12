"""The lane graph, signals and walkways the traffic runs on: a world's
``traffic.json`` (worlds/manifest.py), loaded into arrays (map frame, no Dora).

* Lanes: centre line points with their arc length, width, speed limit, successors,
  the signal group of a road lane's stop line (its end) or of a connector, the
  movement of a connector (straight / near / far turn: its priority ``rank``; on the
  priority road of an unsignalised junction ``priority`` 1 ranks it above the others), a
  stop sign at a road lane's end (``stop_sign``) and a speed profile for curves (lateral
  acceleration ``A_LAT``).
* Conflicts between junction connectors (crossing or merging), with the stretch of
  each connector in the conflict zone; the crossings of connectors with crosswalks.
* Signal plans: fixed cycles; :meth:`Signals.vehicle` and :meth:`Signals.pedestrian`
  give the state of a group at a sim time.
* Walkways: nodes and polyline edges (sidewalks and crosswalks), the stretches of
  each edge on the raised sidewalk (``raised``, at ``kerb`` height) and how busy it is;
  the buildings' doors (``doors``) the pedestrians go in and out of.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

A_LAT = 2.0               # [m/s^2] lateral acceleration of the curve speed limit
RANKS = {"straight": 2, "near": 1, "far": 0, "": 2}

GREEN, YELLOW, RED = 0, 1, 2
WALK, FLASH, STOP = 0, 1, 2


@dataclass
class Lane:
    id: int
    points: np.ndarray                 # (n, 2)
    s: np.ndarray                      # (n,) arc length
    heading: np.ndarray                # (n,) [rad]
    vmax: np.ndarray                   # (n,) [m/s] speed limit and curve speed
    width: float
    speed_limit: float
    kind: str
    group: str
    turn: str
    successors: List[int]
    predecessors: List[int]
    road: int = -1
    index: int = 0
    junction: int = -1                 # connectors: their junction
    adjacent: Dict[int, float] = field(default_factory=dict)   # lanes beside it (same road and direction) -> offset, + left
    conflicts: List[Tuple[int, float, float, float, float, bool]] = field(default_factory=list)
    crossings: List[Tuple[int, float, float, np.ndarray]] = field(default_factory=list)  # crosswalk, s0, s1, point
    stops: List[float] = field(default_factory=list)   # bus stops: arc lengths where a bus's middle stands
    stop_sign: bool = False            # road lanes: a stop sign at the end (一時停止): stand there before going on
    priority: int = 0                  # connectors: 1 on the priority road of an unsignalised junction
    zs: Optional[np.ndarray] = None    # (n,) [m] heights of the points (a city model's roads), None: 0

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def rank(self) -> int:
        return RANKS.get(self.turn, 2) + 10 * self.priority     # (the priority road's traffic before all)

    def z_at(self, s: float) -> float:
        """[m] the road's height at arc length ``s`` (0 without heights)."""
        if self.zs is None:
            return 0.0
        return float(np.interp(s, self.s, self.zs))

    def pose(self, s: float) -> Tuple[float, float, float]:
        """(x, y, yaw) at arc length ``s`` (clamped)."""
        s = min(max(s, 0.0), self.s[-1])
        k = int(np.searchsorted(self.s, s, side="right")) - 1
        k = min(max(k, 0), len(self.s) - 2)
        t = (s - self.s[k]) / max(self.s[k + 1] - self.s[k], 1e-9)
        p = self.points[k] + t * (self.points[k + 1] - self.points[k])
        h0, h1 = self.heading[k], self.heading[k + 1]
        dh = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
        return float(p[0]), float(p[1]), float(h0 + t * dh)


@dataclass
class SignalGroup:
    cycle: float
    offset: float
    green: Tuple[float, float]
    yellow: Tuple[float, float]
    walk: Tuple[float, float]
    flash: Tuple[float, float]


class Signals:
    def __init__(self, groups: Dict[str, SignalGroup]):
        self.groups = groups

    def _t(self, g: SignalGroup, t: float) -> float:
        return (t + g.offset) % g.cycle

    def vehicle(self, group: str, t: float) -> int:
        """GREEN / YELLOW / RED of a vehicle signal group (no group: GREEN)."""
        g = self.groups.get(group)
        if g is None:
            return GREEN
        c = self._t(g, t)
        if g.green[0] <= c < g.green[1]:
            return GREEN
        if g.yellow[0] <= c < g.yellow[1]:
            return YELLOW
        return RED

    def green_since(self, group: str, t: float) -> Optional[float]:
        """When the current green of a vehicle signal group began, or None (not green, no group)."""
        g = self.groups.get(group)
        if g is None:
            return None
        c = self._t(g, t)
        if g.green[0] <= c < g.green[1]:
            return t - (c - g.green[0])
        return None

    def pedestrian(self, group: str, t: float) -> int:
        """WALK / FLASH / STOP of the pedestrian signals walked with a group."""
        g = self.groups.get(group)
        if g is None:
            return WALK
        c = self._t(g, t)
        if g.walk[0] <= c < g.walk[1]:
            return WALK
        if g.flash[0] <= c < g.flash[1]:
            return FLASH
        return STOP

    def remaining_walk(self, group: str, t: float) -> float:
        g = self.groups.get(group)
        if g is None:
            return float("inf")
        c = self._t(g, t)
        return g.walk[1] - c if g.walk[0] <= c < g.walk[1] else 0.0


@dataclass
class Walkways:
    nodes: np.ndarray                  # (n, 2)
    edges: List[dict]                  # a, b, kind, crosswalk, points (m, 2), s (m,)
    at_node: Dict[int, List[int]]      # node -> edges
    kerb: float = 0.0                  # [m] height of the raised stretches (sidewalks) above the road
    doors: List[Tuple[float, float, float, float]] = field(default_factory=list)   # [x, y, ox, oy]: facing out


@dataclass
class TrafficNetwork:
    drive_side: str
    lanes: List[Lane]
    signals: Signals
    crosswalks: Dict[int, dict]        # id -> group, points, polygon (4, 2)
    walkways: Walkways
    ring_capacity: Dict[int, int] = field(default_factory=dict)   # roundabout junction -> vehicles on it at most

    @property
    def road_lanes(self) -> List[Lane]:
        return [ln for ln in self.lanes if ln.kind == "road"]


def _heading(p: np.ndarray) -> np.ndarray:
    d = np.gradient(p, axis=0)
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def _curve_speed(p: np.ndarray, s: np.ndarray, h: np.ndarray, limit: float) -> np.ndarray:
    if len(p) < 3:
        return np.full(len(p), limit)
    kappa = np.abs(np.gradient(h, s, edge_order=1))
    kappa = np.convolve(kappa, np.ones(5) / 5.0, mode="same")
    return np.minimum(limit, np.sqrt(A_LAT / np.maximum(kappa, 1e-6)))


def load_network(path: Path) -> TrafficNetwork:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("frame") != "map" or d.get("format") != 1:
        raise ValueError(f"{path}: not a traffic network (format 1, map frame)")
    return parse_network(d)


def parse_network(d: dict) -> TrafficNetwork:
    lanes = []
    for x in d["lanes"]:
        p = np.asarray(x["points"], float)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        h = _heading(p)
        lanes.append(Lane(int(x["id"]), p, s, h, _curve_speed(p, s, h, float(x["speed_limit"])), float(x["width"]),
                          float(x["speed_limit"]), str(x["kind"]), str(x.get("group", "")), str(x.get("turn", "")),
                          [int(v) for v in x["successors"]], [int(v) for v in x["predecessors"]],
                          int(x.get("road", -1)), int(x.get("index", 0)), int(x.get("junction", -1)),
                          stops=sorted(float(v) for v in x.get("stops", [])),
                          stop_sign=bool(x.get("stop_sign", False)), priority=int(x.get("priority", 0)),
                          zs=np.asarray(x["z"], float) if x.get("z") else None))
        if lanes[-1].id != len(lanes) - 1:
            raise ValueError("traffic network: lane ids must be 0..n-1 in order")
    by_road: Dict[int, List[Lane]] = {}
    for ln in lanes:                                   # lanes side by side: same road, same direction
        if ln.kind == "road" and ln.road >= 0:
            by_road.setdefault(ln.road, []).append(ln)
    for group in by_road.values():
        for a in group:
            for b in group:
                if a is b or abs(a.index - b.index) != 1 or min(a.index, b.index) < 0:
                    continue                           # (index -1: a right-turn pocket, not to change into)
                da = a.points[-1] - a.points[0]
                if np.dot(da, b.points[-1] - b.points[0]) <= 0.0 or abs(a.length - b.length) > 0.5:
                    continue
                da = da / np.linalg.norm(da)
                off = b.points[0] - a.points[0]
                a.adjacent[b.id] = float(da[0] * off[1] - da[1] * off[0])
    for c in d.get("conflicts", []):
        a, b = int(c["a"]), int(c["b"])
        lanes[a].conflicts.append((b, *c["a_s"], *c["b_s"], bool(c["merge"])))
        lanes[b].conflicts.append((a, *c["b_s"], *c["a_s"], bool(c["merge"])))
    for c in d.get("crossings", []):
        lanes[int(c["lane"])].crossings.append((int(c["crosswalk"]), float(c["s"][0]), float(c["s"][1]),
                                                np.asarray(c["point"], float)))
    groups = {s["group"]: SignalGroup(float(s["cycle"]), float(s["offset"]), tuple(s["green"]), tuple(s["yellow"]),
                                      tuple(s["walk"]), tuple(s["flash"])) for s in d.get("signals", [])}
    crosswalks = {int(c["id"]): {"group": c["group"], "points": np.asarray(c["points"], float),
                                 "polygon": np.asarray(c["polygon"], float)} for c in d.get("crosswalks", [])}
    w = d.get("walkways") or {"nodes": [], "edges": []}
    edges, at_node = [], {}
    for k, e in enumerate(w["edges"]):
        p = np.asarray(e["points"], float)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        edges.append({"a": int(e["a"]), "b": int(e["b"]), "kind": e["kind"], "crosswalk": int(e.get("crosswalk", -1)),
                      "points": p, "s": s, "xs": p[:, 0].tolist(), "ys": p[:, 1].tolist(), "ss": s.tolist(),
                      "raised": [tuple(r) for r in e.get("raised", [])],
                      "zs": [float(v) for v in e["z"]] if e.get("z") else None,   # heights per point (a city model)
                      "weight": float(e.get("weight", 1.0))})
        at_node.setdefault(int(e["a"]), []).append(k)
        at_node.setdefault(int(e["b"]), []).append(k)
    walk = Walkways(np.asarray(w["nodes"], float).reshape(-1, 2), edges, at_node, float(w.get("kerb", 0.0)),
                    [tuple(float(v) for v in d) for d in w.get("doors", [])])
    return TrafficNetwork(str(d.get("drive_side", "left")), lanes, Signals(groups), crosswalks, walk,
                          {int(r["junction"]): int(r["capacity"]) for r in d.get("roundabouts", [])})
