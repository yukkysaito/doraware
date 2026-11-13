"""A lane graph for a ``plateau`` world's traffic, derived from its carriageway polygons
(PLATEAU has road areas, not lanes; most of it is LOD1).

1. **Carriageway**: the at-grade and bridge carriageway surfaces joined (thin holes, medians,
   filled: a divided road is one road both ways); pieces under ``MIN_AREA`` dropped.
2. **Skeleton**: the medial axis (Voronoi edges of its outline, sampled every metre, inside
   it), spurs shorter than ``SPUR`` pruned.
3. **Roads and junctions**: the skeleton's chains between its branch points; branch points
   joined by a chain shorter than the roads there are one junction; roads narrower than
   ``MIN_WIDTH`` dropped, short dead ends (where the extent clips a road) dropped, roads steeper than
   ``MAX_GRADE`` anywhere dropped (the vehicles could not climb them), the largest connected part kept.
4. **Lanes** (left-hand traffic): per direction 1 (under 10 m), 2 (under 16 m) or 3, at most
   3.5 m wide, at 30 / 40 / 50 km/h; each road's lanes start where its corridor stops
   overlapping the other arms' at a junction.
5. **Junctions**: connectors (straight from the same lane index, the near turn from the kerb
   lane, the far turn from the lane by the centre line); the priority road is the two widest
   arms (``priority`` on their connectors), the other arms have a stop sign (一時停止); at a
   dead end each lane turns round on a loop ahead of its end; a junction takes ``CAPACITY``
   vehicles at a time (as a roundabout: crossing and turning traffic inside it locks up otherwise).
6. **Clearance**: a junction grows where a road lane comes within ``CLEAR`` of another road's
   lane or of a connector it does not feed; a short road crossed by another junction's
   connectors joins its two junctions.
7. **Inside**: a road lane's centre keeps ``EDGE`` from the carriageway's edge (where the road
   is wide enough to keep ``APART`` from its centre line too); a turn's points closer than
   ``INSIDE`` to it are moved in, so that it does not cut the kerb's corner (connectors straight
   on too: across a sidewalk where the carriageways do not meet), and turns away from
   buildings to ``BUILDING_CLEAR`` (the turning loops at dead ends are beyond the extent; the
   autonomous routes do not use them). Buildings over the carriageway (the data's footprints
   overlap the road areas) are cut out of it first: their walls are its edge.
8. **Conflicts** (from points every ``SAMPLE``): the junction's crossing and merging connectors, diverging ones over their
   first stretch (a far turn waiting part-way is in the straight's way), and connectors close
   to lanes of a neighbouring junction.

An estimate of the real road layout: real lane counts, one-way streets, signals and turn
restrictions are not in the data (the world's notes say so).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import shapely
import shapely.ops
from shapely.ops import unary_union, voronoi_diagram

from doraware.worlds.plugins.town.network import (CONFLICT_DIST, CONFLICT_DIST_TURNS, SAMPLE, Conflict, Lane, _conflicts,
                                                  _hermite, arc_length)

MIN_AREA = 2000.0    # [m^2] carriageway pieces smaller than this get no lanes
MEDIAN = 3.0         # [m] holes thinner than this (twice area / perimeter) are medians: filled
SPUR = 10.0          # [m] skeleton spurs shorter than this are noise
MIN_WIDTH = 5.0      # [m] carriageways narrower than this get no lanes (one car each way needs it)
STUB = 40.0          # [m] dead-end roads shorter than this go
MIN_ROAD = 12.0      # [m] lane length left between two junctions at least
CLEAR = 2.6          # [m] a road lane this close to another road's lane or a connector: grow the junction
LOOP = 6.0           # [m] radius of the turning loop at a dead end
INSIDE = 1.5         # [m] a turn's points at least this far inside the carriageway's edge (its front swings out)
EDGE = 1.3           # [m] a road lane's centre at least this far from the carriageway's edge (half a bus and margin) ...
APART = 1.15         # [m] ... and from the road's centre line (two cars side by side clear of each other)
ROUNDS = 12          # clearance rounds
BUILDING_CLEAR = 3.0 # [m] a turn's points at least this far from a building (a turning front swings ~1 m out)
MAX_GRADE = 0.15     # a road steeper than this anywhere (over 3 m) gets no lanes (the data's steps; docs/worlds.md)
CAPACITY = 2         # vehicles inside a junction at a time ...
CAPACITY_BIG = 3     # ... in one with more than 8 connectors


def carriageway(polys: List[shapely.Polygon]) -> shapely.MultiPolygon:
    u = unary_union([p.buffer(0) for p in polys]).buffer(0.3).buffer(-0.3).simplify(0.4)
    out = []
    for g in getattr(u, "geoms", [u]):
        if g.area <= MIN_AREA:
            continue
        holes = [h for h in g.interiors if 2.0 * shapely.Polygon(h).area / shapely.Polygon(h).length >= MEDIAN]
        out.append(shapely.Polygon(g.exterior, holes))
    return shapely.MultiPolygon(out)


def without_buildings(u, buildings: List[shapely.Polygon]) -> shapely.MultiPolygon:
    """The carriageway ``u`` less the building footprints that overlap it (their walls are then
    its edge: lanes keep ``EDGE`` from them as from a kerb), without pieces under ``MIN_AREA``."""
    over = [b.buffer(0) for b in buildings if b.intersects(u)]
    if not over:
        return u
    rest = u.difference(unary_union(over))
    out = [g for g in getattr(rest, "geoms", [rest]) if isinstance(g, shapely.Polygon) and g.area > MIN_AREA]
    return shapely.MultiPolygon(out)


def skeleton(u) -> Dict[tuple, Dict[tuple, float]]:
    """The carriageway's medial axis as a graph {node: {node: length}}."""
    bnd = u.boundary
    pts = shapely.MultiPoint([bnd.interpolate(t) for t in np.arange(0, bnd.length, 1.0)])
    vor = voronoi_diagram(pts, edges=True)
    inner = u.buffer(-1.2)
    adj: Dict[tuple, Dict[tuple, float]] = defaultdict(dict)
    segs = [e for g in getattr(vor, "geoms", [vor]) for e in getattr(g, "geoms", [g])]
    keep = shapely.contains(inner, np.array(segs, dtype=object))
    for e, k in zip(segs, keep):
        if k:
            a = (round(e.coords[0][0], 2), round(e.coords[0][1], 2))
            b = (round(e.coords[-1][0], 2), round(e.coords[-1][1], 2))
            if a != b:
                adj[a][b] = adj[b][a] = e.length
    for _ in range(40):                                    # prune short spurs
        removed = 0
        for leaf in sorted(n for n in adj if len(adj[n]) == 1):
            if leaf not in adj:
                continue
            path, n, length = [leaf], leaf, 0.0
            while True:
                nb = [x for x in adj[n] if x not in path]
                if not nb:
                    break
                length += adj[n][nb[0]]
                n = nb[0]
                path.append(n)
                if len(adj[n]) != 2:
                    break
            if length < SPUR and len(adj[n]) >= 3:
                for p in path[:-1]:
                    for x in list(adj[p]):
                        adj[x].pop(p, None)
                    adj.pop(p, None)
                removed += 1
        if not removed:
            break
    return {n: v for n, v in adj.items() if v}


def _chains(adj) -> List[List[tuple]]:
    """Polylines between the nodes of degree other than 2."""
    key = {n for n in adj if len(adj[n]) != 2}
    seen, out = set(), []
    for a in sorted(key):
        for b in sorted(adj[a]):
            if (a, b) in seen:
                continue
            path = [a, b]
            seen.add((a, b))
            while path[-1] not in key:
                nxt = [x for x in adj[path[-1]] if x != path[-2]]
                if not nxt:
                    break
                path.append(nxt[0])
            seen.add((path[-1], path[-2]))
            out.append(path)
    return out


def _join_through(roads: List[list]) -> List[list]:
    """Where only two roads meet, one road."""
    while True:
        at = defaultdict(list)
        for k, r in enumerate(roads):
            at[r[0]].append(k)
            at[r[1]].append(k)
        pair = next(((n, ks) for n, ks in sorted(at.items()) if len(ks) == 2 and ks[0] != ks[1]), None)
        if pair is None:
            return roads
        n, ks = pair
        r1, r2 = roads[ks[0]], roads[ks[1]]
        p1 = r1[2] if r1[1] == n else r1[2][::-1]
        p2 = r2[2] if r2[0] == n else r2[2][::-1]
        e1 = r1[0] if r1[1] == n else r1[1]
        e2 = r2[1] if r2[0] == n else r2[0]
        l1, l2 = shapely.LineString(p1).length, shapely.LineString(p2).length
        merged = [e1, e2, np.concatenate([p1, p2[1:]]), (r1[3] * l1 + r2[3] * l2) / (l1 + l2)]
        roads = [r for k, r in enumerate(roads) if k not in ks] + [merged]


def road_graph(u, adj) -> Tuple[Dict[tuple, np.ndarray], List[list]]:
    """Junction centres and roads [junction a, junction b, polyline, width]."""
    bnd = u.boundary
    cs = _chains(adj)
    width = []
    for c in cs:
        line = shapely.LineString(c)
        ts = np.linspace(0.15, 0.85, 7) * line.length
        width.append(float(np.median([2 * bnd.distance(line.interpolate(t)) for t in ts])))
    parent: Dict[tuple, tuple] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    near_w: Dict[tuple, float] = defaultdict(float)
    for c, w in zip(cs, width):
        near_w[c[0]] = max(near_w[c[0]], w)
        near_w[c[-1]] = max(near_w[c[-1]], w)
    for c in cs:                                      # a short chain between branch points: one junction
        if len(adj[c[0]]) >= 3 and len(adj[c[-1]]) >= 3 and \
                shapely.LineString(c).length < max(15.0, 0.9 * max(near_w[c[0]], near_w[c[-1]])):
            parent[find(c[0])] = find(c[-1])
    groups = defaultdict(list)
    for n in {c[0] for c in cs} | {c[-1] for c in cs}:
        groups[find(n)].append(n)
    centre = {r: np.mean(np.array(v), axis=0) for r, v in groups.items()}
    roads = [[find(c[0]), find(c[-1]), np.array(c, float), w] for c, w in zip(cs, width)
             if find(c[0]) != find(c[-1]) and w >= MIN_WIDTH]
    roads = _join_through(roads)
    for _ in range(3):                                # short dead ends go (the extent clips a road)
        deg: Dict[tuple, int] = defaultdict(int)
        for r in roads:
            deg[r[0]] += 1
            deg[r[1]] += 1
        stub = {k for k, r in enumerate(roads) if (deg[r[0]] == 1) != (deg[r[1]] == 1)
                and shapely.LineString(r[2]).length < STUB}
        if not stub:
            break
        roads = _join_through([r for k, r in enumerate(roads) if k not in stub])
    return centre, _largest(roads)


def _largest(roads: List[list]) -> List[list]:
    """The roads of the largest connected part."""
    nb = defaultdict(set)
    for r in roads:
        nb[r[0]].add(r[1])
        nb[r[1]].add(r[0])
    best: set = set()
    left = set(nb)
    while left:
        start = min(left)
        comp, stack = {start}, [start]
        while stack:
            for y in nb[stack.pop()]:
                if y not in comp:
                    comp.add(y)
                    stack.append(y)
        left -= comp
        if len(comp) > len(best):
            best = comp
    return [r for r in roads if r[0] in best and r[0] != r[1]]


def _smooth(p: np.ndarray, step: float = 1.0) -> np.ndarray:
    line = shapely.LineString(p).simplify(0.6)
    n = max(int(line.length / step), 2)
    q = np.array([line.interpolate(t).coords[0] for t in np.linspace(0, line.length, n + 1)])
    if len(q) > 6:
        sm = q.copy()
        for i in range(1, len(q) - 1):
            sm[i] = q[max(0, i - 5):min(len(q), i + 6)].mean(axis=0)
        q = sm
    return q


def _dedupe(p: np.ndarray, eps: float = 0.05) -> np.ndarray:
    keep = [0] + [i for i in range(1, len(p)) if np.linalg.norm(p[i] - p[i - 1]) > eps]
    q = p[keep]
    return p[[0, -1]] if len(q) < 2 <= len(p) else q


def _offset(p: np.ndarray, d) -> np.ndarray:
    """``p`` moved by ``d`` (a number or one per point) to its left."""
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return p + np.stack([-t[:, 1], t[:, 0]], axis=1) * np.reshape(d, (-1, 1))


def _cut(p: np.ndarray, s0: float, s1: float) -> np.ndarray:
    line = shapely.LineString(p)
    return np.array([line.interpolate(t).coords[0] for t in np.arange(s0, s1 - 0.3, 1.0).tolist() + [s1]])


def _uturn(p0, h0, p1) -> np.ndarray:
    """Round at a dead end: on ahead of p0, a loop of radius LOOP, back to p1 (the other
    direction's lane), so the vehicle does not sweep across the lanes beside it."""
    p0, h0, p1 = (np.asarray(v, float) for v in (p0, h0, p1))
    side = p1 - p0
    side -= h0 * float(np.dot(side, h0))
    n = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([-h0[1], h0[0]])
    c = (p0 + p1) / 2.0 + h0 * (LOOP + 6.0)
    a0 = math.atan2(-n[1], -n[0])
    turn = 1.0 if (-n[0]) * h0[1] - (-n[1]) * h0[0] > 0 else -1.0
    arc = np.array([c + LOOP * np.array([math.cos(a0 + turn * math.pi * i / 20), math.sin(a0 + turn * math.pi * i / 20)])
                    for i in range(21)])
    return np.concatenate([_hermite(p0, h0, c - n * LOOP, h0, 12), arc[1:], _hermite(c + n * LOOP, -h0, p1, -h0, 12)[1:]])


def _lanes(centre, roads, grow, side: float, edge=None) -> List[Lane]:
    arms = defaultdict(list)                       # junction -> [(road, the road starts there)]
    for k, r in enumerate(roads):
        arms[r[0]].append((k, True))
        arms[r[1]].append((k, False))
    radius = {j: 0.0 if len(a) == 1 else max(roads[k][3] for k, _ in a) / 2.0 + 2.5 + grow.get(j, 0.0)
              for j, a in arms.items()}
    paths = {k: _smooth(np.concatenate([[centre[a]], poly[1:-1], [centre[b]]])) for k, (a, b, poly, w) in enumerate(roads)}
    trim = {}                                      # (junction, road): where its lanes start, from the centre
    for j, a in arms.items():
        if len(a) == 1:
            continue
        corr = {}
        for k, at_start in a:
            line = shapely.LineString(paths[k] if at_start else paths[k][::-1])
            near = shapely.ops.substring(line, 0.0, line.length / 2.0)      # (its half by this junction only)
            corr[k] = (line, near.buffer(roads[k][3] / 2.0, cap_style="flat"))
        for k, _ in a:
            line, c = corr[k]
            far = radius[j]
            for k2, _ in a:
                if k2 == k:
                    continue
                inter = c.intersection(corr[k2][1])
                pts = [pt for g in getattr(inter, "geoms", [inter]) if hasattr(g, "exterior") for pt in g.exterior.coords]
                if pts:                            # the arms' corridors overlap out to here
                    far = max(far, max(line.project(shapely.Point(pt)) for pt in pts) + 1.5 + grow.get(j, 0.0))
            trim[(j, k)] = far
    lanes: List[Lane] = []
    ends, starts = defaultdict(list), defaultdict(list)     # junction -> [(lane, road, index)]
    for k, (a, b, _, w) in enumerate(roads):
        p = paths[k]
        length = float(arc_length(p)[-1])
        ra, rb = trim.get((a, k), radius[a]), trim.get((b, k), radius[b])
        if length - ra - rb < MIN_ROAD:
            f = max(length - MIN_ROAD, 0.0) / max(ra + rb, 1e-9)
            ra, rb = ra * f, rb * f
        n = 1 if w < 10.0 else (2 if w < 16.0 else 3)
        lw = float(np.clip(w / (2 * n), 2.5, 3.5))
        speed = 30 / 3.6 if w < 10.0 else (40 / 3.6 if w < 16.0 else 50 / 3.6)
        half = (shapely.distance(edge, shapely.points(p)) if edge is not None
                else np.full(len(p), w / 2.0))           # the carriageway's half width along the road
        for q, hw, s0, s1, j0, j1 in ((p, half, ra, length - rb, a, b), (p[::-1], half[::-1], rb, length - ra, b, a)):
            for idx in range(n):
                off = np.clip(hw - EDGE - (n - 1 - idx) * lw, APART + idx * lw, (idx + 0.5) * lw)   # (n: lanes each way)
                pts = _dedupe(_cut(_offset(q, side * off), s0, s1))
                if len(pts) < 2:
                    continue
                width = lw
                if idx == n - 1:                       # the kerb lane: as wide as the room to the edge allows
                    room = float(np.min(hw - off))      # (a road cyclist rides, a taxi pulls over at its edge)
                    width = float(np.clip(2.0 * room, 2.2, lw))
                ln = Lane(len(lanes), pts, width, speed, "road", road=k, index=idx)
                ln.ends = (j0, j1)
                lanes.append(ln)
                ends[j1].append((ln.id, k, idx))
                starts[j0].append((ln.id, k, idx))
    jid = {j: i for i, j in enumerate(sorted(arms))}
    for j in sorted(arms):
        ws = sorted(((roads[k][3], k) for k, _ in arms[j]), reverse=True)
        main = {k for w, k in ws if w >= ws[0][0] - 1.0}
        main = set(sorted(main, key=lambda k: -roads[k][3])[:2]) if len(arms[j]) >= 3 else set()
        for lin, rin, _ in ends[j]:                # minor roads: a stop sign (一時停止)
            lanes[lin].stop_sign = bool(main) and rin not in main
        for lin, rin, kin in ends[j]:
            a_in = lanes[lin]
            p0, h0 = a_in.points[-1], _unit(a_in.points[-1] - a_in.points[-2])
            n_in = 1 + max(i for _, r2, i in ends[j] if r2 == rin)
            for lout, rout, kout in starts[j]:
                b = lanes[lout]
                n_out = 1 + max(i for _, r2, i in starts[j] if r2 == rout)
                p1, h1 = b.points[0], _unit(b.points[1] - b.points[0])
                if rout == rin:
                    if len(arms[j]) > 1 or kin != kout:
                        continue                   # no U-turns at junctions; a dead end: each lane round
                    _connect(lanes, a_in, b, _uturn(p0, h0, p1), "far", jid[j], main)
                    continue
                ang = math.degrees(math.atan2(h0[0] * h1[1] - h0[1] * h1[0], float(np.dot(h0, h1))))
                if abs(ang) < 35.0:
                    turn = "straight"
                    ok = kin == kout or (kin >= n_out and kout == n_out - 1)
                else:
                    near = (ang > 0) == (side > 0)
                    turn = "near" if near else "far"
                    ok = (kin == n_in - 1 and kout == n_out - 1) if near else (kin == 0 and kout == 0)
                if ok:
                    _connect(lanes, a_in, b, _hermite(p0, h0, p1, h1, 24), turn, jid[j], main)
        for lin, rin, kin in ends[j]:              # a lane the rules left without a way on: the best fit
            a_in = lanes[lin]
            if a_in.successors:
                continue
            h0 = _unit(a_in.points[-1] - a_in.points[-2])
            cands = [(-float(np.dot(h0, _unit(lanes[lo].points[1] - lanes[lo].points[0]))) + 0.1 * abs(ko - kin), lo)
                     for lo, ro, ko in starts[j] if not (ro == rin and len(arms[j]) > 1)]
            if not cands:
                continue
            b = lanes[min(cands)[1]]
            h1 = _unit(b.points[1] - b.points[0])
            if b.road == a_in.road:
                _connect(lanes, a_in, b, _uturn(a_in.points[-1], h0, b.points[0]), "far", jid[j], main)
            else:
                cz = h0[0] * h1[1] - h0[1] * h1[0]
                turn = "straight" if float(np.dot(h0, h1)) > 0.8 else ("near" if (cz > 0) == (side > 0) else "far")
                _connect(lanes, a_in, b, _hermite(a_in.points[-1], h0, b.points[0], h1, 24), turn, jid[j], main)
    return lanes


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _connect(lanes: List[Lane], a_in: Lane, b: Lane, pts, turn: str, junction: int, main) -> None:
    c = Lane(len(lanes), _dedupe(np.asarray(pts, float)), min(a_in.width, b.width),
             min(a_in.speed_limit, b.speed_limit), "connector", junction=junction, turn=turn)
    c.priority = 1 if a_in.road in main else 0
    c.predecessors, c.successors = [a_in.id], [b.id]
    a_in.successors.append(c.id)
    b.predecessors.append(c.id)
    lanes.append(c)


def _extended(p: np.ndarray, d: float = 3.0) -> shapely.LineString:
    """The lane's line with its ends carried on ``d`` (a vehicle's front and rear beyond its centre)."""
    a = p[0] - _unit(p[1] - p[0]) * d
    b = p[-1] + _unit(p[-1] - p[-2]) * d
    return shapely.LineString(np.concatenate([[a], p, [b]]))


def build(centre, roads, side: float, log: Callable[[str], None] = print, edge=None) -> Tuple[List[Lane], int]:
    """Lanes with the clearance of step 6; also how many junctions stay too close."""
    grow: Dict[tuple, float] = {}
    centre = dict(centre)
    roads = [list(r) for r in roads]
    bad: Dict[tuple, float] = {}
    lanes: List[Lane] = []
    for _ in range(ROUNDS):
        lanes = _lanes(centre, roads, grow, side, edge)
        lines = [_extended(ln.points) if ln.kind == "road" else shapely.LineString(ln.points) for ln in lanes]
        tree = shapely.STRtree(lines)
        bad, merge = {}, set()
        for i, ln in enumerate(lanes):
            if ln.kind != "road":
                continue
            for j in tree.query(lines[i], predicate="dwithin", distance=CLEAR):
                o = lanes[int(j)]
                if o.id == ln.id or (o.kind == "road" and o.road == ln.road):
                    continue
                if o.kind == "connector" and any(lanes[q].road == ln.road for q in o.predecessors + o.successors):
                    continue                       # in and out of the same road: side by side at its mouth
                if o.kind == "connector" and lines[i].length < 25.0:
                    merge.add(ln.road)             # a short road inside a bigger junction area
                    continue
                s_at = lines[i].project(shapely.ops.nearest_points(lines[i], lines[int(j)])[0])
                jn = ln.ends[0] if s_at < lines[i].length / 2 else ln.ends[1]
                bad[jn] = 1.5
        if merge:
            for k in sorted(merge, reverse=True):
                a, b = roads[k][0], roads[k][1]
                centre[a] = (np.asarray(centre[a]) + np.asarray(centre[b])) / 2.0
                for r in roads:
                    r[0] = a if r[0] == b else r[0]
                    r[1] = a if r[1] == b else r[1]
            roads = [r for k, r in enumerate(roads) if k not in merge and r[0] != r[1]]
            continue
        if not bad:
            return lanes, 0
        for jn, g in bad.items():
            grow[jn] = grow.get(jn, 0.0) + g
    return lanes, len(bad)


def _diverging(lanes: List[Lane]) -> List[Conflict]:
    """Connectors leaving the same lane: a conflict over their first stretch, while their centre
    lines are still closer than CONFLICT_DIST."""
    out = []
    by = defaultdict(list)
    for ln in lanes:
        if ln.kind == "connector":
            by[(ln.junction, tuple(ln.predecessors))].append(ln)
    for group in by.values():
        for x in range(len(group)):
            for y in range(x + 1, len(group)):
                a, b = group[x], group[y]
                za, zb = _near_start(a, b), _near_start(b, a)
                if za > 0.5 and zb > 0.5:
                    out.append(Conflict(a.id, b.id, (0.0, za), (0.0, zb), False))
    return out


def _near_start(a: Lane, b: Lane) -> float:
    sa = arc_length(a.points)
    d = np.linalg.norm(a.points[:, None, :] - b.points[None, :, :], axis=2).min(axis=1)
    k = 0
    while k + 1 < len(d) and d[k + 1] < CONFLICT_DIST:
        k += 1
    return float(sa[k])


def _cross(lanes: List[Lane], have: List[Conflict]) -> List[Conflict]:
    """A connector close to a connector of another junction or to a road lane it neither leaves
    nor enters (nor one of those roads' lanes)."""
    seen = {(c.a, c.b) for c in have} | {(c.b, c.a) for c in have}
    lines = [shapely.LineString(ln.points) for ln in lanes]
    tree = shapely.STRtree(lines)
    out = []
    for ln in lanes:
        if ln.kind != "connector":
            continue
        own = {lanes[q].road for q in ln.predecessors + ln.successors}
        for j in tree.query(lines[ln.id], predicate="dwithin", distance=CONFLICT_DIST_TURNS):
            o = lanes[int(j)]
            if o.id == ln.id or (ln.id, o.id) in seen or (o.kind == "connector" and o.junction == ln.junction):
                continue
            if (o.kind == "road" and o.road in own) or (o.kind == "connector" and (
                    set(o.predecessors) & set(ln.predecessors) or set(o.successors) & set(ln.successors))):
                continue
            d = np.linalg.norm(ln.points[:, None, :] - o.points[None, :, :], axis=2)
            close = d < (CONFLICT_DIST_TURNS if ln.turn != "straight" else CONFLICT_DIST)
            if not close.any():
                continue
            ia, ib = np.nonzero(close)
            sa, sb = arc_length(ln.points), arc_length(o.points)
            out.append(Conflict(ln.id, o.id, (float(sa[ia.min()]), float(sa[ia.max()])),
                                (float(sb[ib.min()]), float(sb[ib.max()])), False))
            seen |= {(ln.id, o.id), (o.id, ln.id)}
    return out


def _inside(p: np.ndarray, u, edge, margin: float) -> np.ndarray:
    """Points closer than ``margin`` to the carriageway's edge (or outside it) moved in to it."""
    pts = shapely.points(p)
    near = shapely.shortest_line(pts, edge)                 # from each point to the edge
    q = np.array([ln.coords[1] for ln in near])
    d = np.linalg.norm(p - q, axis=1)
    inside = shapely.contains_xy(u, p[:, 0], p[:, 1])
    out = p.copy()
    for i in np.nonzero(~inside | (d < margin))[0]:
        if d[i] < 1e-6:
            continue
        away = (p[i] - q[i]) / d[i] * (1.0 if inside[i] else -1.0)   # from the edge into the carriageway
        out[i] = q[i] + away * margin
    return _ends_kept(p, out)


def _junction_sizes(lanes: List[Lane]) -> Dict[int, int]:
    """Junction -> how many connectors it has (3 or more: two arms or more meet)."""
    out: Dict[int, int] = defaultdict(int)
    for ln in lanes:
        if ln.kind == "connector" and lanes[ln.successors[0]].road != lanes[ln.predecessors[0]].road:
            out[ln.junction] += 1
    return out


def _ends_kept(p: np.ndarray, moved: np.ndarray, fade: float = 4.0) -> np.ndarray:
    """``moved`` with its shift faded out over ``fade`` metres at both ends: a connector still
    starts and ends exactly on the lanes it joins (no jump in a route), and has no kink."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    w = np.clip(np.minimum(s, s[-1] - s) / fade, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)                         # (smooth)
    return p + (moved - p) * w[:, None]


def _away(p: np.ndarray, walls, margin: float) -> np.ndarray:
    """Points closer than ``margin`` to the walls moved away from them to ``margin``."""
    pts = shapely.points(p)
    q = np.array([ln.coords[1] for ln in shapely.shortest_line(pts, walls)])
    d = np.linalg.norm(p - q, axis=1)
    out = p.copy()
    for i in np.nonzero((d < margin) & (d > 1e-6))[0]:
        out[i] = q[i] + (p[i] - q[i]) / d[i] * margin
    return _ends_kept(p, out)


def _max_grade(p: np.ndarray, height: Callable[[float, float], float], step: float = 3.0) -> float:
    """The steepest grade along a road's centre line (heights ``step`` apart; NaN ones skipped)."""
    line = shapely.LineString(p)
    if line.length < step:
        return 0.0
    pts = [line.interpolate(t) for t in np.arange(0.0, line.length, step)]
    z = np.array([height(q.x, q.y) for q in pts], float)
    dz = np.abs(np.diff(z)) / step
    return float(np.nanmax(dz)) if np.isfinite(dz).any() else 0.0


def lane_graph(polys: List[shapely.Polygon], height: Optional[Callable[[float, float], float]] = None,
               drive_side: str = "left", log: Callable[[str], None] = print,
               buildings: Optional[List[shapely.Polygon]] = None) -> Tuple[dict, dict]:
    """``traffic.json`` (lanes and conflicts; no walkways, signals or crosswalks) from the
    carriageway polygons, the heights of its points from ``height`` (map x, y -> z; NaN: 0),
    and statistics for the world's notes."""
    side = 1.0 if drive_side == "left" else -1.0
    u = carriageway(polys)
    if buildings:                                     # a building over the road area is not drivable (data overlaps)
        u = without_buildings(u, buildings)
    if u.is_empty:
        return {"format": 1, "frame": "map", "drive_side": drive_side, "lanes": [], "conflicts": []}, {"lanes": 0}
    centre, roads = road_graph(u, skeleton(u))
    steep = 0
    if height is not None:                            # no lanes up a step the vehicles cannot climb
        keep = [r for r in roads if _max_grade(r[2], height) <= MAX_GRADE]
        steep = len(roads) - len(keep)
        roads = _largest(_join_through(keep)) if steep else roads
    if not roads:
        return {"format": 1, "frame": "map", "drive_side": drive_side, "lanes": [], "conflicts": []}, {"lanes": 0}
    edge = u.boundary
    lanes, close = build(centre, roads, side, log, edge)
    walls = None
    if buildings:
        near = shapely.unary_union([b.buffer(0) for b in buildings if b.distance(u) < BUILDING_CLEAR])
        walls = near.boundary if not near.is_empty else None
    for ln in lanes:                                   # turns: not across the kerb's corner
        if ln.kind == "connector" and ln.turn in ("near", "far") and \
                lanes[ln.successors[0]].road != lanes[ln.predecessors[0]].road:      # (not the turning loops)
            ln.points = _dedupe(_inside(ln.points, u, edge, INSIDE))
            if walls is not None:                      # nor so near a building's corner that a front swings into it
                ln.points = _dedupe(_away(ln.points, walls, BUILDING_CLEAR))
        elif ln.kind == "connector" and lanes[ln.successors[0]].road != lanes[ln.predecessors[0]].road:
            ln.points = _dedupe(_inside(ln.points, u, edge, INSIDE))   # straight on: not across a sidewalk either
    for ln in lanes:                                   # points every SAMPLE (as the town's): the conflicts are
        ln.points = np.asarray(shapely.segmentize(shapely.LineString(ln.points), SAMPLE).coords)   # found from them
    conflicts = _conflicts(lanes) + _diverging(lanes)
    conflicts += _cross(lanes, conflicts)
    r3 = lambda v: round(float(v), 3)               # noqa: E731

    def z_of(p):
        if height is None:
            return []
        zs = [height(float(x), float(y)) for x, y in p]
        return [r3(z) if np.isfinite(z) else 0.0 for z in zs]
    out = {"format": 1, "frame": "map", "drive_side": drive_side,
           "lanes": [{"id": ln.id, "points": [[r3(x), r3(y)] for x, y in ln.points], **({"z": z_of(ln.points)} if height else {}),
                      "width": r3(ln.width), "speed_limit": r3(ln.speed_limit), "kind": ln.kind, "road": ln.road,
                      "junction": ln.junction, "index": ln.index, "turn": ln.turn, "group": "",
                      "successors": ln.successors, "predecessors": ln.predecessors,
                      "priority": int(getattr(ln, "priority", 0)), "stop_sign": bool(getattr(ln, "stop_sign", False))}
                     for ln in lanes],
           "conflicts": [{"a": c.a, "b": c.b, "a_s": [r3(v) for v in c.a_s], "b_s": [r3(v) for v in c.b_s],
                          "merge": c.merge} for c in conflicts],
           "crosswalks": [], "crossings": [], "signals": [],
           # every junction of 3 arms or more takes a few vehicles at a time (as a roundabout does):
           # vehicles crossing and turning across each other inside an unsignalised junction lock up
           "roundabouts": [{"junction": j, "capacity": CAPACITY_BIG if n > 8 else CAPACITY}
                           for j, n in sorted(_junction_sizes(lanes).items()) if n >= 3]}
    road_lanes = [ln for ln in lanes if ln.kind == "road"]
    stats = {"roads": len(roads), "lanes": len(road_lanes), "connectors": len(lanes) - len(road_lanes),
             "km": round(sum(ln.length for ln in road_lanes) / 1000.0, 1),
             "stop_signs": sum(bool(getattr(ln, "stop_sign", False)) for ln in road_lanes), "steep_roads": steep,
             "close_junctions": close}
    return out, stats
