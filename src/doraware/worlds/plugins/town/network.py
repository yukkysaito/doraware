"""Road network of a ``town`` world: junctions on a street grid, directed lanes,
junction connectors, crosswalks, signal groups and plans, and the conflicts
between connectors (map frame, metres; pure geometry, no I/O).

Layout of a junction arm (distances from the junction centre along the arm)::

    centre ... hw_cross + FILLET | crosswalk cw0..cw1 | 2 m | stop line ... lanes ...

Lanes of a direction lie on the drive side of the centre line (``drive_side``
left: Japan); lane 0 is next to the centre line. Two-arm corners of the grid are
curves (``corner_radius``): the roads end where the curve starts and the connectors
are arcs concentric with it. Junctions in ``roundabouts`` are roundabouts: an island,
a one-lane ring and a connector per movement round it (unsignalised; vehicles in the
ring go first). A connector joins the end of an
incoming lane (its stop line) to the start of an outgoing one through the
junction: straight, or straight - arc - straight (a near turn concentric with the
kerb's corner, a far turn as wide as the junction allows). Movements per incoming lane: straight from every
lane, the near turn (no crossing of oncoming traffic: left when driving on the
left) from the kerb lane, the far turn from lane 0. Junctions with three or
more arms are signalised with two groups (the arms along x and along y);
crosswalks are walked with the group of the traffic parallel to them.

Right-turn pockets (far turns: right when driving on the left): where a road's centre
strip is about a lane wide (the arterials' hatched median), each direction approaching a
signalised junction with a far arm gets a pocket lane in that strip, ``POCKET_STORE``
long before its stop line after a ``POCKET_TAPER`` shift out of lane 0; the two
directions' pockets lie at opposite ends of the road. The road's lanes of that direction
are split where the taper starts (``a`` piece, then ``b`` pieces side by side with the
pocket). Far turns leave from the pocket only (lane index -1, ``turn`` "far"), on into the
junction before they bend (``POCKET_TURN_RADIUS``: waiting for the oncoming traffic they keep
clear of its lanes, which run right beside the pocket); lane 0 then goes straight only.

Priorities (``rank``): straight 2 > near turn 1 > far turn 0. Two connectors of a
junction conflict where their centre lines come closer than ``CONFLICT_DIST`` (two turns:
``CONFLICT_DIST_TURNS``)
(crossing or merging; diverging ones share their start lane and do not).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import shapely

from doraware.worlds.plugins.town.params import RoadClass, TownParams

SHOULDER = 0.5            # [m] carriageway edge beyond the outer lane (edge line inside it)
FILLET = 6.0              # [m] kerb radius at junction corners
CROSSWALK = 4.0           # [m] crosswalk width (along the road)
STOP_GAP = 2.0            # [m] stop line before the crosswalk
SAMPLE = 0.5              # [m] lane point spacing
CONFLICT_DIST = 3.2       # [m] centre lines closer than this conflict (a wide vehicle's width and margin) ...
CONFLICT_DIST_TURNS = 3.8 # [m] ... between two turns (a long vehicle's body sweeps out of its lane in a turn;
                          # not round a roundabout's ring)
POCKET_STORE = 18.0       # [m] right-turn pocket: its full-width part before the stop line ...
POCKET_TAPER = 12.0       # [m] ... after shifting out of lane 0 over this length
POCKET_MIN_STORE = 8.0    # [m] shorter roads get no pocket
POCKET_TURN_RADIUS = 9.0  # [m] far turns from a pocket (not as wide as the junction allows)
RB_ISLAND = 7.0           # [m] roundabout: the central island's radius (its kerb)
RB_WIDTH = 5.0            # [m] the circulating carriageway's width (one lane)
RB_ENTRY = 8.0            # [m] the approach roads end this far outside the circulating carriageway
RB_SPACING = 8.0          # [m] room per vehicle round the ring: a roundabout takes ring length / this - 2
RB_SPLIT = 0.5            # [rad] entries and exits meet the ring this far round from their arm
YELLOW = 3.0              # [s]
ALL_RED = 2.0             # [s]
FLASH = 5.0               # [s] pedestrian green flashing before the vehicle green ends ...
PED_CLEAR = 3.0           # [s] ... and pedestrian red this long before it ends
RANK = {"straight": 2, "near": 1, "far": 0}
ARMS = {"e": (1.0, 0.0), "w": (-1.0, 0.0), "n": (0.0, 1.0), "s": (0.0, -1.0)}
OPPOSITE = {"e": "w", "w": "e", "n": "s", "s": "n"}


def axis_of(arm: str) -> str:
    return "x" if arm in "ew" else "y"


def half_width(rc: RoadClass) -> float:
    """Half the carriageway width of a road class."""
    return rc.lanes * rc.lane_width + rc.centre / 2.0 + SHOULDER


def resample(points: np.ndarray, step: float = SAMPLE) -> np.ndarray:
    """Points along a polyline every ``step`` (the ends kept)."""
    p = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(math.ceil(s[-1] / step)), 1)
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)


def arc_length(points: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def turn_path(p0, h0, p1, h1, radius: float) -> np.ndarray:
    """From p0 (heading h0) to p1 (heading h1): straight, a circular arc of ``radius``
    tangent to both lines (clamped to fit between the ends), straight. Parallel
    headings: a straight line."""
    p0, h0, p1, h1 = (np.asarray(v, float) for v in (p0, h0, p1, h1))
    cz = h0[0] * h1[1] - h0[1] * h1[0]
    if abs(cz) < 1e-9:
        return np.stack([p0, p1])
    t = ((p1[0] - p0[0]) * h1[1] - (p1[1] - p0[1]) * h1[0]) / cz        # corner: p0 + t h0 = p1 - u h1
    corner = p0 + h0 * t
    u = float(np.dot(p1 - corner, h1))
    half = math.acos(float(np.clip(np.dot(h0, h1), -1.0, 1.0))) / 2.0
    reach = radius * math.tan(half)                                      # corner to the tangent points
    reach = min(reach, t, u)
    r = reach / math.tan(half)
    a0, a1 = corner - h0 * reach, corner + h1 * reach
    n0 = np.array([-h0[1], h0[0]]) * (1.0 if cz > 0 else -1.0)           # towards the turn's centre
    c = a0 + n0 * r
    th0 = math.atan2(a0[1] - c[1], a0[0] - c[0])
    th1 = math.atan2(a1[1] - c[1], a1[0] - c[0])
    dth = (th1 - th0 + math.pi) % (2 * math.pi) - math.pi
    k = max(int(abs(dth) * r / 0.25), 8)
    arc = np.stack([c + r * np.array([math.cos(th0 + dth * i / k), math.sin(th0 + dth * i / k)])
                    for i in range(k + 1)])
    return np.concatenate([[p0], arc, [p1]])


def _offset(r: "Road", k: int) -> float:
    """Distance of lane k's centre line from the road's centre line."""
    return r.cls.centre / 2.0 + (k + 0.5) * r.cls.lane_width


@dataclass
class Junction:
    id: int
    i: int
    j: int
    x: float
    y: float
    arms: Dict[str, int] = field(default_factory=dict)       # arm -> road id
    mouth: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)   # arm -> (cw0, cw1, stop)
    corner: Optional[Tuple[float, float]] = None     # a curved corner: the centre of its arcs (else None)
    roundabout: bool = False                         # a roundabout (its centre at the junction)
    radius: float = 0.0                              # [m] the curve's centre line radius

    @property
    def signalised(self) -> bool:
        return len(self.arms) >= 3 and not self.roundabout

    def corner_arc(self, radius: float, step: float = SAMPLE) -> np.ndarray:
        """Points of the corner's arc of ``radius`` about its centre, from its first arm's
        mouth side to the other's (sorted arms)."""
        a, b = sorted(self.arms)
        da, db = np.array(ARMS[a]), np.array(ARMS[b])
        c = np.array(self.corner)
        th0, th1 = math.atan2(-db[1], -db[0]), math.atan2(-da[1], -da[0])
        dth = (th1 - th0 + math.pi) % (2 * math.pi) - math.pi
        k = max(int(abs(dth) * radius / step), 8)
        return np.stack([c + radius * np.array([math.cos(th0 + dth * i / k), math.sin(th0 + dth * i / k)])
                         for i in range(k + 1)])


@dataclass
class Road:
    id: int
    a: int                 # junction ids, a -> b along +axis
    b: int
    axis: str
    cls: RoadClass
    arterial: bool

    @property
    def half_width(self) -> float:
        return half_width(self.cls)


@dataclass
class Lane:
    id: int
    points: np.ndarray
    width: float
    speed_limit: float
    kind: str                          # "road" | "connector"
    road: int = -1
    junction: int = -1
    index: int = 0                     # road lanes: 0 next to the centre line
    turn: str = ""                     # connectors: "straight" | "near" | "far"; right-turn pockets "far"
    group: str = ""                    # connectors of signalised junctions; road lanes ending at their stop line
    successors: List[int] = field(default_factory=list)
    predecessors: List[int] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(arc_length(self.points)[-1])

    @property
    def rank(self) -> int:
        return RANK.get(self.turn, 2)


@dataclass
class Crosswalk:
    id: int
    junction: int
    arm: str
    group: str                         # the signal group walking it
    points: np.ndarray                 # centre line, kerb to kerb (2, 2)
    width: float
    polygon: np.ndarray                # (4, 2)


@dataclass
class Conflict:
    a: int
    b: int
    a_s: Tuple[float, float]
    b_s: Tuple[float, float]
    merge: bool


@dataclass
class Crossing:
    lane: int
    crosswalk: int
    s: Tuple[float, float]
    point: Tuple[float, float]         # where the lane's centre line crosses the crosswalk's


@dataclass
class SignalPlan:
    group: str
    junction: int
    axis: str
    cycle: float
    offset: float
    green: Tuple[float, float]         # cycle time [s]
    yellow: Tuple[float, float]
    walk: Tuple[float, float]          # pedestrians crossing parallel to this group's traffic
    flash: Tuple[float, float]


@dataclass
class Network:
    params: TownParams
    junctions: List[Junction]
    roads: List[Road]
    lanes: List[Lane]
    crosswalks: List[Crosswalk]
    conflicts: List[Conflict]
    crossings: List[Crossing]
    signals: List[SignalPlan]

    def lane(self, lid: int) -> Lane:
        return self.lanes[lid]


def build_network(p: TownParams) -> Network:
    side = 1.0 if p.drive_side == "left" else -1.0
    nx, ny = len(p.grid_x), len(p.grid_y)
    junctions = [Junction(i * ny + j, i, j, p.grid_x[i], p.grid_y[j]) for i in range(nx) for j in range(ny)]
    jid = {(jn.i, jn.j): jn.id for jn in junctions}
    roads: List[Road] = []
    for j in range(ny):                         # along x
        for i in range(nx - 1):
            art = j in p.arterial_y
            r = Road(len(roads), jid[i, j], jid[i + 1, j], "x", p.arterial if art else p.local, art)
            roads.append(r)
            junctions[r.a].arms["e"] = r.id
            junctions[r.b].arms["w"] = r.id
    for i in range(nx):                         # along y
        for j in range(ny - 1):
            art = i in p.arterial_x
            r = Road(len(roads), jid[i, j], jid[i, j + 1], "y", p.arterial if art else p.local, art)
            roads.append(r)
            junctions[r.a].arms["n"] = r.id
            junctions[r.b].arms["s"] = r.id
    for jn in junctions:
        if (jn.i, jn.j) in p.roundabouts and len(jn.arms) == 4:
            jn.roundabout = True
            for arm in jn.arms:
                jn.mouth[arm] = (RB_ISLAND + RB_WIDTH + RB_ENTRY,) * 3
            continue
        if len(jn.arms) == 2 and p.corner_radius > 0.0 and len({axis_of(a) for a in jn.arms}) == 2:
            da, db = (np.array(ARMS[a]) for a in sorted(jn.arms))     # a curve instead of a square corner
            c = np.array([jn.x, jn.y]) + (da + db) * p.corner_radius
            jn.corner, jn.radius = (float(c[0]), float(c[1])), p.corner_radius
            for arm in jn.arms:
                jn.mouth[arm] = (p.corner_radius,) * 3
            continue
        for arm in jn.arms:
            cross = max(roads[r].half_width for a, r in jn.arms.items() if axis_of(a) != axis_of(arm))
            if jn.signalised:
                cw0 = cross + FILLET + 0.5
                jn.mouth[arm] = (cw0, cw0 + CROSSWALK, cw0 + CROSSWALK + STOP_GAP)
            else:
                d = cross + FILLET
                jn.mouth[arm] = (d, d, d)

    lanes: List[Lane] = []
    ends: Dict[Tuple[int, str], List[int]] = {}      # (junction, arm) -> incoming lane ids, by index
    starts: Dict[Tuple[int, str], List[int]] = {}    # (junction, arm) -> outgoing lane ids, by index
    pockets: Dict[Tuple[int, str], int] = {}         # (junction, arm) -> its right-turn pocket lane
    for r in roads:
        ja, jb = junctions[r.a], junctions[r.b]
        arm_a, arm_b = ("e", "w") if r.axis == "x" else ("n", "s")
        dirs = ((ja, arm_a, jb, arm_b), (jb, arm_b, ja, arm_a))
        store = {j1.id: _pocket_store(r, j0, arm0, j1, arm1, side) for j0, arm0, j1, arm1 in dirs}
        if all(v > 0.0 for v in store.values()):          # both ends: share the road between them
            length = abs(np.dot(np.array([jb.x - ja.x, jb.y - ja.y]), np.array(ARMS[arm_a]))) \
                - ja.mouth[arm_a][2] - jb.mouth[arm_b][2]
            fit = (length - 4.0) / 2.0 - POCKET_TAPER
            store = {k: (min(v, fit) if fit >= POCKET_MIN_STORE else 0.0) for k, v in store.items()}
        for (j0, arm0, j1, arm1) in dirs:
            d = np.array(ARMS[arm0])
            nl = np.array([-d[1], d[0]])
            group = f"J{j1.id}{axis_of(arm1)}" if j1.signalised else ""
            first, last = [], []
            pocket = store[j1.id]
            for k in range(r.cls.lanes):
                off = side * (r.cls.centre / 2.0 + (k + 0.5) * r.cls.lane_width)
                p0 = np.array([j0.x, j0.y]) + d * j0.mouth[arm0][1] + nl * off
                p1 = np.array([j1.x, j1.y]) - d * j1.mouth[arm1][2] + nl * off
                if pocket <= 0.0:
                    ln = Lane(len(lanes), resample(np.stack([p0, p1])), r.cls.lane_width, r.cls.speed_limit, "road",
                              road=r.id, index=k, group=group)
                    lanes.append(ln)
                    first.append(ln.id)
                    last.append(ln.id)
                    continue
                ps = p1 - d * (pocket + POCKET_TAPER)            # split where the pocket's taper starts
                a = Lane(len(lanes), resample(np.stack([p0, ps])), r.cls.lane_width, r.cls.speed_limit, "road",
                         road=r.id, index=k)
                lanes.append(a)
                b = Lane(len(lanes), resample(np.stack([ps, p1])), r.cls.lane_width, r.cls.speed_limit, "road",
                         road=r.id, index=k, group=group)
                lanes.append(b)
                a.successors.append(b.id)
                b.predecessors.append(a.id)
                first.append(a.id)
                last.append(b.id)
                if k == 0:                                      # the pocket, out of lane 0 into the centre strip
                    width = min(r.cls.lane_width, r.cls.centre)
                    shift = nl * side * (r.cls.centre / 2.0 - width / 2.0) - nl * off
                    q0, q1 = ps + d * POCKET_TAPER + shift, p1 + shift
                    pts = np.concatenate([_hermite(ps, d, q0, d), resample(np.stack([q0, q1]))[1:]])
                    pk = Lane(len(lanes), resample(pts), width, r.cls.speed_limit, "road", road=r.id, index=-1,
                              turn="far", group=group)
                    lanes.append(pk)
                    a.successors.append(pk.id)
                    pk.predecessors.append(a.id)
                    pockets[(j1.id, arm1)] = pk.id
            starts[(j0.id, arm0)] = first
            ends[(j1.id, arm1)] = last

    for jn in junctions:
        if jn.roundabout:
            _roundabout_connectors(jn, side, ends, starts, lanes)
            continue
        for arm_in, in_ids in ((a, ends[(jn.id, a)]) for a in jn.arms):
            h_in = -np.array(ARMS[arm_in])                  # travel direction into the junction
            n_in = len(in_ids)
            for arm_out in jn.arms:
                if arm_out == arm_in:
                    continue
                out_ids = starts[(jn.id, arm_out)]
                n_out = len(out_ids)
                h_out = np.array(ARMS[arm_out])
                cz = h_in[0] * h_out[1] - h_in[1] * h_out[0]
                if abs(cz) < 1e-9:
                    turn = "straight"
                else:
                    turn = "near" if (cz > 0) == (side > 0) else "far"
                pocket = pockets.get((jn.id, arm_in))
                sources = list(enumerate(in_ids)) + ([(-1, pocket)] if pocket is not None else [])
                for k, lid in sources:
                    if turn == "straight" and k >= 0:
                        tgt = min(k, n_out - 1)
                    elif turn == "near" and k == n_in - 1:
                        tgt = n_out - 1
                    elif turn == "far" and k == (0 if pocket is None else -1):
                        tgt = 0
                    else:
                        continue
                    a, b = lanes[lid], lanes[out_ids[tgt]]
                    if jn.corner is not None:   # a curved corner: concentric with the road's curve
                        radius = float(np.linalg.norm(a.points[-1] - np.array(jn.corner)))
                    elif turn == "near":    # around the kerb's corner, concentric with it
                        kerb = (roads[jn.arms[arm_in]].half_width - _offset(roads[jn.arms[arm_in]], max(k, 0))
                                + roads[jn.arms[arm_out]].half_width - _offset(roads[jn.arms[arm_out]], tgt)) / 2
                        radius = FILLET + kerb
                    elif k < 0:           # from a pocket (beside the oncoming lanes): on into the
                        radius = POCKET_TURN_RADIUS   # junction first, so it waits clear of them
                    else:                 # far turns as wide as the junction allows
                        radius = 1e6
                    pts = turn_path(a.points[-1], h_in, b.points[0], h_out, radius)
                    c = Lane(len(lanes), resample(pts), min(a.width, b.width), min(a.speed_limit, b.speed_limit),
                             "connector", junction=jn.id, index=k, turn=turn,
                             group=f"J{jn.id}{axis_of(arm_in)}" if jn.signalised else "")
                    lanes.append(c)
                    a.successors.append(c.id)
                    c.predecessors.append(a.id)
                    c.successors.append(b.id)
                    b.predecessors.append(c.id)

    crosswalks: List[Crosswalk] = []
    for jn in junctions:
        if not jn.signalised:
            continue
        for arm, rid in sorted(jn.arms.items()):
            cw0, cw1, _ = jn.mouth[arm]
            d = np.array(ARMS[arm])
            nl = np.array([-d[1], d[0]])
            c = np.array([jn.x, jn.y]) + d * (cw0 + cw1) / 2.0
            hw = roads[rid].half_width
            other = "y" if axis_of(arm) == "x" else "x"
            poly = np.array([c - d * CROSSWALK / 2 - nl * hw, c + d * CROSSWALK / 2 - nl * hw,
                             c + d * CROSSWALK / 2 + nl * hw, c - d * CROSSWALK / 2 + nl * hw])
            crosswalks.append(Crosswalk(len(crosswalks), jn.id, arm, f"J{jn.id}{other}",
                                        np.stack([c - nl * hw, c + nl * hw]), CROSSWALK, poly))

    conflicts = _conflicts(lanes, frozenset(jn.id for jn in junctions if jn.roundabout))
    crossings = _crossings(lanes, crosswalks)
    signals = _signals(p, junctions, roads)
    return Network(p, junctions, roads, lanes, crosswalks, conflicts, crossings, signals)


def _pocket_store(r: Road, j0: Junction, arm0: str, j1: Junction, arm1: str, side: float) -> float:
    """The storage length of a right-turn pocket on road ``r`` approaching ``j1`` (0: none):
    a centre strip about a lane wide, a signalised junction, and an arm to turn into on
    the far side, and one straight on (else lane 0 keeps the far turn)."""
    if r.cls.centre < 0.8 * r.cls.lane_width or not j1.signalised or OPPOSITE[arm1] not in j1.arms:
        return 0.0
    h_in = -np.array(ARMS[arm1])
    for arm in j1.arms:
        h = np.array(ARMS[arm])
        cz = h_in[0] * h[1] - h_in[1] * h[0]
        if abs(cz) > 1e-9 and (cz > 0) != (side > 0):
            length = float(np.hypot(j1.x - j0.x, j1.y - j0.y)) - j0.mouth[arm0][2] - j1.mouth[arm1][2]
            store = min(POCKET_STORE, length - POCKET_TAPER - 4.0)
            return store if store >= POCKET_MIN_STORE else 0.0
    return 0.0


def _hermite(p0, h0, p1, h1, n: int = 24) -> np.ndarray:
    """A cubic from p0 (heading h0) to p1 (heading h1), tangents scaled to the distance."""
    p0, h0, p1, h1 = (np.asarray(v, float) for v in (p0, h0, p1, h1))
    L = float(np.linalg.norm(p1 - p0))
    t = np.linspace(0.0, 1.0, n)[:, None]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * p0 + (t ** 3 - 2 * t ** 2 + t) * h0 * L
            + (-2 * t ** 3 + 3 * t ** 2) * p1 + (t ** 3 - t ** 2) * h1 * L)


def _roundabout_connectors(jn: Junction, side: float, ends, starts, lanes: List[Lane]) -> None:
    """A roundabout's movements, one connector each (as a junction's): from an arm's
    incoming lane into the ring, round it (clockwise when driving on the left), out to
    another arm's outgoing lane; the first exit is the near turn, the second straight on,
    the third the far turn (no U-turns)."""
    c = np.array([jn.x, jn.y])
    rc = RB_ISLAND + RB_WIDTH / 2.0
    order = sorted(jn.arms, key=lambda a: math.atan2(ARMS[a][1], ARMS[a][0]))
    if side > 0:
        order = order[::-1]                               # the arms in the direction of circulation

    def ring(theta):
        return c + rc * np.array([math.cos(theta), math.sin(theta)])

    def tangent(theta):                                   # the direction of circulation at theta
        return -side * np.array([-math.sin(theta), math.cos(theta)])
    for ia, arm_in in enumerate(order):
        a_in = math.atan2(ARMS[arm_in][1], ARMS[arm_in][0])
        th_e = a_in - side * RB_SPLIT
        a = lanes[ends[(jn.id, arm_in)][0]]
        for k, turn in ((1, "near"), (2, "straight"), (3, "far")):
            arm_out = order[(ia + k) % 4]
            a_out = math.atan2(ARMS[arm_out][1], ARMS[arm_out][0])
            th_x = a_out + side * RB_SPLIT
            span = ((th_e - th_x) * side) % (2 * math.pi)  # round the ring in the direction of circulation
            m = max(int(span * rc / SAMPLE), 4)
            arc = np.stack([ring(th_e - side * span * i / m) for i in range(m + 1)])
            b = lanes[starts[(jn.id, arm_out)][0]]
            pts = np.concatenate([_hermite(a.points[-1], -np.array(ARMS[arm_in]), arc[0], tangent(th_e))[:-1], arc,
                                  _hermite(arc[-1], tangent(th_x), b.points[0], np.array(ARMS[arm_out]))[1:]])
            cn = Lane(len(lanes), resample(pts), min(a.width, b.width), min(a.speed_limit, b.speed_limit),
                      "connector", junction=jn.id, index=0, turn=turn)
            lanes.append(cn)
            a.successors.append(cn.id)
            cn.predecessors.append(a.id)
            cn.successors.append(b.id)
            b.predecessors.append(cn.id)


def _conflicts(lanes: List[Lane], roundabouts=frozenset()) -> List[Conflict]:
    out = []
    by_junction: Dict[int, List[Lane]] = {}
    for ln in lanes:
        if ln.kind == "connector":
            by_junction.setdefault(ln.junction, []).append(ln)
    for group in by_junction.values():
        for x in range(len(group)):
            for y in range(x + 1, len(group)):
                a, b = group[x], group[y]
                if a.predecessors == b.predecessors and a.junction not in roundabouts:
                    continue                                  # diverging: car following on the shared lane
                    # (round a roundabout they share the ring: one at a time where they overlap)
                d = np.linalg.norm(a.points[:, None, :] - b.points[None, :, :], axis=2)
                close = d < CONFLICT_DIST
                if a.turn != "straight" and b.turn != "straight" and a.junction not in roundabouts:
                    ha, hb = np.gradient(a.points, axis=0), np.gradient(b.points, axis=0)
                    ha /= np.linalg.norm(ha, axis=1, keepdims=True)
                    hb /= np.linalg.norm(hb, axis=1, keepdims=True)
                    side = (d < CONFLICT_DIST_TURNS) & (ha @ hb.T > -0.9)    # not oncoming side by side
                    close |= side
                if not close.any():
                    continue
                ia, ib = np.nonzero(close)
                sa, sb = arc_length(a.points), arc_length(b.points)
                merge = a.successors == b.successors
                out.append(Conflict(a.id, b.id, (float(sa[ia.min()]), float(sa[ia.max()])),
                                    (float(sb[ib.min()]), float(sb[ib.max()])), merge))
    return out


def _crossings(lanes: List[Lane], crosswalks: List[Crosswalk]) -> List[Crossing]:
    out = []
    by_junction: Dict[int, List[Crosswalk]] = {}
    for cw in crosswalks:
        by_junction.setdefault(cw.junction, []).append(cw)
    for ln in lanes:
        if ln.kind != "connector":
            continue
        line = shapely.LineString(ln.points)
        for cw in by_junction.get(ln.junction, []):
            zone = shapely.Polygon(cw.polygon).buffer(1.0)       # half a vehicle's width
            inside = line.intersection(zone)
            if inside.is_empty or inside.length < 0.1:
                continue
            ends = [line.project(shapely.Point(c)) for g in getattr(inside, "geoms", [inside]) for c in g.coords]
            hit = line.intersection(shapely.LineString(cw.points))
            if hit.is_empty:
                continue
            pt = hit if hit.geom_type == "Point" else hit.centroid
            out.append(Crossing(ln.id, cw.id, (float(min(ends)), float(max(ends))), (float(pt.x), float(pt.y))))
    return out


def _signals(p: TownParams, junctions: List[Junction], roads: List[Road]) -> List[SignalPlan]:
    out = []
    for jn in junctions:
        if not jn.signalised:
            continue
        art = {ax: any(roads[r].arterial for a, r in jn.arms.items() if axis_of(a) == ax) for ax in "xy"}
        g = {ax: 32.0 if art[ax] else 24.0 for ax in "xy"}
        cycle = g["x"] + g["y"] + 2 * (YELLOW + ALL_RED)
        offset = float(((jn.i * 7 + jn.j * 11 + p.seed * 3) % 10) * cycle / 10.0)
        t = 0.0
        for ax in "xy":
            green = (t, t + g[ax])
            walk = (t, t + g[ax] - FLASH - PED_CLEAR)
            flash = (walk[1], walk[1] + FLASH)
            out.append(SignalPlan(f"J{jn.id}{ax}", jn.id, ax, cycle, offset, green, (green[1], green[1] + YELLOW),
                                  walk, flash))
            t = green[1] + YELLOW + ALL_RED
    return out


def lane_ids_at(net: Network, junction: int, arm: str, incoming: bool) -> List[int]:
    """Road lanes ending (incoming) or starting at a junction arm."""
    jn = net.junctions[junction]
    rid = jn.arms[arm]
    out = []
    for ln in net.lanes:
        if ln.kind != "road" or ln.road != rid:
            continue
        p = ln.points[-1] if incoming else ln.points[0]
        if np.hypot(p[0] - jn.x, p[1] - jn.y) < 60.0 and _toward(ln, jn) == incoming:
            out.append(ln.id)
    return sorted(out, key=lambda i: net.lanes[i].index)


def _toward(ln: Lane, jn: Junction) -> bool:
    a, b = ln.points[0], ln.points[-1]
    return np.hypot(b[0] - jn.x, b[1] - jn.y) < np.hypot(a[0] - jn.x, a[1] - jn.y)


def to_json(net: Network, walkways: Optional[dict] = None, stops: Optional[Dict[int, List[float]]] = None) -> dict:
    """The world's ``traffic.json`` (worlds/manifest.py): the lane graph, crosswalks,
    conflicts, signal plans and the pedestrian walkways, map frame; ``stops``: the bus stops
    along road lanes (lane id -> arc lengths where a bus's middle stands)."""
    stops = stops or {}
    r2 = lambda a: [[round(float(x), 3), round(float(y), 3)] for x, y in a]   # noqa: E731
    return {
        "format": 1, "frame": "map", "drive_side": net.params.drive_side,
        "lanes": [{"id": ln.id, "points": r2(ln.points), "width": ln.width, "speed_limit": round(ln.speed_limit, 3),
                   "kind": ln.kind, "road": ln.road, "junction": ln.junction, "index": ln.index, "turn": ln.turn,
                   "group": ln.group, "successors": ln.successors, "predecessors": ln.predecessors,
                   **({"stops": [round(float(v), 3) for v in stops[ln.id]]} if ln.id in stops else {})}
                  for ln in net.lanes],
        "conflicts": [{"a": c.a, "b": c.b, "a_s": [round(v, 3) for v in c.a_s], "b_s": [round(v, 3) for v in c.b_s],
                       "merge": c.merge} for c in net.conflicts],
        "crosswalks": [{"id": c.id, "junction": c.junction, "group": c.group, "points": r2(c.points),
                        "width": c.width, "polygon": r2(c.polygon)} for c in net.crosswalks],
        "crossings": [{"lane": c.lane, "crosswalk": c.crosswalk, "s": [round(v, 3) for v in c.s],
                       "point": [round(v, 3) for v in c.point]} for c in net.crossings],
        "signals": [{"group": s.group, "junction": s.junction, "axis": s.axis, "cycle": s.cycle, "offset": s.offset,
                     "green": list(s.green), "yellow": list(s.yellow), "walk": list(s.walk),
                     "flash": list(s.flash)} for s in net.signals],
        "walkways": walkways or {"nodes": [], "edges": []},
        "roundabouts": [{"junction": jn.id, "capacity": ring_capacity()} for jn in net.junctions if jn.roundabout],
    }


def ring_capacity() -> int:
    """How many vehicles a roundabout lets on at once (entries wait while it is that full):
    fewer than fit round the ring, so a full ring never closes on itself and locks."""
    return max(int(2 * math.pi * (RB_ISLAND + RB_WIDTH / 2) / RB_SPACING) - 2, 1)
