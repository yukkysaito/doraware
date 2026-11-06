"""Decks of bridges and elevated roads: surfaces, slabs, piers and barriers.

Every road polygon whose road is not at grade (``elevation.RoadHeights``) becomes
a deck: its top is draped onto the road's heights (``ground.drape``), with a slab
of ``THICKNESS`` below it (thinner, down to ``MIN_SLAB``, where a car needs the room). A **barrier** (collision wall and parapet) runs along
every part of the deck's edge where the other side is not a road surface at the
same height (within ``STEP``): along the sides of an overpass, around the ends
of the data; not where the deck meets the road it joins at grade, or the next
deck. Where the deck is less than ``CLEARANCE`` above the terrain a barrier
reaches down to the terrain: the slab and a car would not fit below (and the
vehicle's ground ray, 2 m up, would lift it onto the deck); higher up only the
slab and parapet block, and roads below pass under. Deck parts more than
``BURIED`` below the terrain (measured underpasses and tunnels that the DEM does not
show) are left out: no surface, no barrier (the car stays on the terrain above).
Deck parts **resting** on the terrain (within ``REST`` of it, above or below) are
listed in ``Decks.resting``: the terrain is cut away under them (``ground.cut``), for the
display and the ground alike, so the measured surface is what is seen and driven on
(the two surfaces would otherwise cross and flicker: z-fighting). Deck parts lower than
that stay under the terrain, as before (the car stays on the terrain above them): the
cut never opens a trench at a tunnel portal, and its edges step by at most ``REST``.
Piers are drawn under the roads with estimated heights (expressways, viaducts) on a
fixed ``PIER_SPACING`` lattice, never on a road surface below; they are display only
and, like those heights, an **estimate**. Bridges and measured decks get none (the
data does not say where their supports are).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely import STRtree

from doraware.worlds.plugins.plateau.elevation import (BRIDGE, CLEARANCE, EXPRESSWAY, GROUND, JOIN_TOLERANCE, MEASURED,
                                                       MIN_SLAB, OVERPASS, ROOM, STEP, RoadHeights)
from doraware.worlds.plugins.plateau.ground import Triangles, densify, drape, rings_out, side_faces
from doraware.worlds.plugins.plateau.terrain import HeightField

THICKNESS = 1.0       # [m] deck slab below the road surface (thinner, down to MIN_SLAB, to leave ROOM below)
PARAPET = 1.1         # [m] barrier height above the road surface
PROBE = 0.6           # [m] distance from the edge at which the other side is looked at
EDGE = 2.0            # [m] longest edge segment (barrier resolution)
SAG = 0.1             # [m] terrain bulging between barrier points (EDGE apart): kept free as well
PIER_SPACING = 25.0   # [m] lattice of the piers (display, estimate)
PIER_SIZE = 1.6       # [m] square piers
PIER_MIN = 2.5        # [m] no pier under lower deck parts
BURIED = 0.5          # [m] deck parts this far below the terrain are left out (underpasses, tunnels)
REST = 0.15           # [m] deck parts within this of the terrain (above or below) rest on it: the terrain is
                      # cut away under them (below MIN_SLAB: the slab's side and underside close a step up
                      # to the deck at the cut; skirts close one down to it)


@dataclass
class Decks:
    tops: Dict[str, List[Triangles]] = field(default_factory=dict)   # per surface class (display + ground)
    concrete: List[Triangles] = field(default_factory=list)          # slab sides and underside, piers
    parapets: List[Triangles] = field(default_factory=list)          # barrier display (double sided)
    resting: List[Tuple[shapely.Polygon, np.ndarray]] = field(default_factory=list)   # (part, plane (a, b, c):
                                      # z = a x + b y + c) of the tops resting on the terrain (within REST)
    barriers: List[Dict] = field(default_factory=list)               # collision.json barriers (map frame)
    buried_area: float = 0.0                                          # [m2] deck surface left out below the terrain
    vanished: int = 0                 # bridge / viaduct / expressway roads wholly below the terrain (a self-check: 0)
    closed_joints: float = 0.0        # [m] barriers on a deck's joint with a road at grade (a self-check: 0)
    low_area: float = 0.0             # [m2] deck less than CLEARANCE above a road at grade below it (self-check: 0)
    measured_changed: int = 0         # measured surfaces moved more than JOIN_TOLERANCE from the data (self-check: 0)
    sagging: int = 0                  # bridge surfaces below every road they join (self-check: 0)
    steep_area: float = 0.0           # [m2] deck surface steeper than max_grade (reported)
    steep_data: float = 0.0           # [m2] of measured deck surfaces as steep in the data itself
    count: int = 0


def build_decks(roads: Sequence[Tuple[int, str, shapely.Polygon]], heights: RoadHeights,
                terrain: HeightField, rings: Optional[Sequence[Optional[np.ndarray]]] = None) -> Decks:
    """``roads``: every road polygon as (road index in ``heights``, surface class, polygon);
    ``rings``: per polygon its measured vertices (n, 3) or None (``RoadHeights.surface_z``)."""
    out = Decks()
    polys = [p for _, _, p in roads]
    owner = np.array([i for i, _, _ in roads], dtype=int)
    rings = list(rings) if rings is not None else [None] * len(roads)
    tree = STRtree(polys)
    kinds = heights.kinds()
    joint_zones: dict = {}                                # road -> (its joints, the roads it meets there), buffered

    def zpoly(n: int, xy: np.ndarray) -> np.ndarray:
        return heights.surface_z(int(owner[n]), rings[n], xy)

    for n, (i, cls, poly) in enumerate(roads):
        if kinds[i] == GROUND:
            continue
        out.count += 1

        def z_of(xy: np.ndarray, n: int = n) -> np.ndarray:
            return zpoly(n, xy)

        out.low_area += _low_over_roads(n, poly, zpoly, terrain, tree, owner, kinds, polys)

        top = drape(poly, terrain, z=z_of)
        if top is None:
            continue
        v, t = top
        below = v[:, 2] < terrain.sample(v[:, 0], v[:, 1]) - BURIED     # under the terrain: underpass / tunnel
        buried = below[t].all(axis=1)
        if buried.any():
            tri = v[t[buried]]
            e1, e2 = tri[:, 1, :2] - tri[:, 0, :2], tri[:, 2, :2] - tri[:, 0, :2]
            out.buried_area += float(np.sum(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2.0)
            t = t[~buried]
            if not len(t):
                if kinds[i] in (BRIDGE, OVERPASS, EXPRESSWAY):   # an estimated deck below the terrain everywhere:
                    out.vanished += 1                    # its heights went wrong (measured ones may be tunnels)
                continue
        out.tops.setdefault(cls, []).append((v, t))
        out.resting += resting_parts(v, t, terrain)
        if rings[n] is not None and kinds[i] == MEASURED:   # the data's heights, kept (bar joint blends)
            if float(np.max(np.abs(z_of(rings[n][:, :2]) - rings[n][:, 2]))) > JOIN_TOLERANCE + 1e-6:
                out.measured_changed += 1
        floor = heights.floor(i)
        if floor is not None and float(v[np.unique(t), 2].min()) < floor:
            out.sagging += 1
        tri = v[t]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        nrm = np.cross(e1, e2)
        grade = np.hypot(nrm[:, 0], nrm[:, 1]) / np.maximum(np.abs(nrm[:, 2]), 1e-12)
        out.steep_area += float(np.sum(np.abs(nrm[:, 2])[grade > heights.p.max_grade + 1e-6]) / 2.0)
        if rings[n] is not None and kinds[i] == MEASURED:   # as steep in the measured data itself (no blend)?
            raw = v.copy()
            raw[:, 2] = heights.surface_z(i, rings[n], v[:, :2], blend=False)
            tr = raw[t]
            nr = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
            raw_grade = np.hypot(nr[:, 0], nr[:, 1]) / np.maximum(np.abs(nr[:, 2]), 1e-12)
            both = (grade > heights.p.max_grade + 1e-6) & (raw_grade > heights.p.max_grade + 1e-6)
            out.steep_data += float(np.sum(np.abs(nrm[:, 2])[both]) / 2.0)
        under = v.copy()
        under[:, 2] -= _slab(v, terrain)
        out.concrete.append((under, t[:, ::-1]))
        for ring in rings_out(poly):
            pts = densify(ring, EDGE, closed=True)
            zt = z_of(pts)
            out.concrete.append(side_faces(pts, zt - _slab(np.column_stack([pts, zt]), terrain), zt, closed=True,
                                           facing_right=True))
            for closed in _barrier_runs(pts, zt, n, tree, zpoly):
                if i not in joint_zones:              # (built once per road)
                    j, r = heights.joints(i), heights.joined_roads(i)
                    joint_zones[i] = None if j is None or r is None else (j.buffer(0.3), r.buffer(0.05))
                out.closed_joints += _on_joints(pts[closed], joint_zones[i])
                for run in _above_ground(closed, pts, zt, terrain):
                    for bp, bz in _off_roads(pts[run], z_of, terrain, heights.levels[i]):
                        _barrier(out, heights.ids[i] if heights.ids else str(i), bp, bz, terrain)
        if kinds[i] in (EXPRESSWAY, OVERPASS):
            out.concrete += _piers(poly, z_of, terrain, tree, owner, kinds)
    return out


def resting_parts(v: np.ndarray, t: np.ndarray, terrain: HeightField) -> List[Tuple[shapely.Polygon, np.ndarray]]:
    """The parts of the deck top triangles ``(v, t)`` within REST of the terrain (above
    or below it), each with the plane (a, b, c) of its triangle (z = a x + b y + c).
    The tops are draped (``ground.drape``): every triangle lies on one terrain triangle,
    so its height above the terrain is linear in it and the part is the triangle
    clipped at -REST and +REST (exact)."""
    gap = v[:, 2] - terrain.sample(v[:, 0], v[:, 1])
    g = gap[t]
    out: List[Tuple[shapely.Polygon, np.ndarray]] = []
    for k in np.flatnonzero((g.min(axis=1) <= REST) & (g.max(axis=1) >= -REST)):
        p = v[t[k]]
        a = np.column_stack([p[:, :2], np.ones(3)])
        if abs(np.linalg.det(a)) < 1e-12:
            continue
        plane = np.linalg.solve(a, p[:, 2])
        ring, gr = _clip_below(p[:, :2], g[k], REST, with_values=True)
        if len(ring) >= 3:
            ring = _clip_below(ring, -gr, REST)                   # and not lower than -REST
        if len(ring) >= 3:
            part = shapely.Polygon(ring)
            if part.area > 1e-6:
                out.append((part, plane))
    return out


def _clip_below(xy: np.ndarray, g: np.ndarray, limit: float, with_values: bool = False):
    """The polygon ``xy`` (vertices with values ``g``, linear between them) where g <= limit
    (and the values at its vertices if ``with_values``)."""
    out, vals = [], []
    n = len(xy)
    for i in range(n):
        j = (i + 1) % n
        if g[i] <= limit:
            out.append(xy[i])
            vals.append(g[i])
        if (g[i] <= limit) != (g[j] <= limit):
            s = (limit - g[i]) / (g[j] - g[i])
            out.append(xy[i] + s * (xy[j] - xy[i]))
            vals.append(limit)
    ring = np.array(out)
    return (ring, np.array(vals)) if with_values else ring


def _slab(v: np.ndarray, terrain: HeightField) -> np.ndarray:
    """Slab thickness under deck points (x, y, z): THICKNESS, thinned down to MIN_SLAB
    where that leaves the ROOM a car needs above the terrain (the data's roads pass
    under decks the 1 m slab would close; the slab is an assumption, the room is not)."""
    room = v[:, 2] - terrain.sample(v[:, 0], v[:, 1]) - ROOM - SAG
    return np.clip(room, MIN_SLAB, THICKNESS)


def _barrier(out: "Decks", rid: str, p: np.ndarray, zp: np.ndarray, terrain: HeightField) -> None:
    g = terrain.sample(p[:, 0], p[:, 1])
    bottom = np.where(zp - g < CLEARANCE, np.minimum(g, zp) - 0.5, zp - _slab(np.column_stack([p, zp]), terrain))
    top_z = zp + PARAPET
    out.parapets.append(side_faces(p, zp, top_z, closed=False, facing_right=True))
    out.barriers.append({"id": f"{rid}#{len(out.barriers)}", "points": np.round(p, 3).tolist(),
                         "bottom": (np.ceil(bottom * 1000.0 - 1e-6) / 1000.0).tolist(), "top": np.round(top_z, 3).tolist()})


def _off_roads(p: np.ndarray, z_of, terrain: HeightField, lv) -> List[Tuple[np.ndarray, np.ndarray]]:
    """A barrier polyline cut where it would stand, low (reaching the ground), inside a road
    the deck meets at its height (a level junction or a junction it comes down to): the 2 m
    edge segments are judged at their midpoints, so a closed segment can reach up to 1 m
    into such a road. Elsewhere (a road beside the deck, a sliver overlap) the barrier
    stays. Returns (points, deck heights) pieces."""
    meets = [g for g in (lv.level, lv.junction) if g is not None]
    if not meets:
        return [(p, z_of(p))]
    inside = shapely.union_all(meets).buffer(0.3)        # the overlap and its edges (the deck's edge lies on them)
    q = densify(p, 0.25, closed=False)
    zq = z_of(q)
    low = zq - terrain.sample(q[:, 0], q[:, 1]) < CLEARANCE
    keep = ~(low & shapely.contains_xy(inside, q[:, 0], q[:, 1]))
    out, cur = [], []
    for k in range(len(q)):
        if keep[k]:
            cur.append(k)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [(q[c], zq[c]) for c in out if len(c) >= 2]


def _low_over_roads(n: int, poly: shapely.Polygon, zpoly, terrain: HeightField, tree: STRtree, owner: np.ndarray,
                    kinds: List[str], polys: List[shapely.Polygon]) -> float:
    """Area [m2] (on a 1 m lattice, inside overlaps at least 1.5 m wide: polygon edges of the
    data overlap by slivers) where deck ``n`` is above another road surface it overlaps (at
    grade: the terrain; a deck: its own height) by more than STEP but less than CLEARANCE:
    a car on that surface would hit the slab, or be lifted onto the deck. A self-check: 0."""
    area = 0.0
    for j in tree.query(poly, predicate="intersects"):
        if j == n:
            continue
        x = poly.intersection(polys[j]).buffer(-0.75)     # a surface passing under, not a sliver where edges meet
        if x.is_empty:
            continue
        x0, y0, x1, y1 = x.bounds
        gx, gy = np.meshgrid(np.arange(np.floor(x0) + 0.5, x1, 1.0), np.arange(np.floor(y0) + 0.5, y1, 1.0))
        p = np.stack([gx.ravel(), gy.ravel()], axis=1)
        p = p[shapely.contains_xy(x, p[:, 0], p[:, 1])]
        if not len(p):
            continue
        below = terrain.sample(p[:, 0], p[:, 1]) if kinds[owner[j]] == GROUND else zpoly(int(j), p)
        dz = zpoly(n, p) - below
        area += float(np.sum((dz > STEP) & (dz < CLEARANCE)))
    return area


def _on_joints(p: np.ndarray, zones) -> float:
    """Length of the barrier ``p`` that closes the deck's joint with a road it is meant to
    meet at its height (on a joint, that road beyond it): the heights are made to meet
    there, so this is a self-check and should be 0."""
    if zones is None or len(p) < 2:
        return 0.0
    near, beyond = zones                                  # (joints.buffer(0.3), joined roads.buffer(0.05))
    total = 0.0
    for a, b in zip(p[:-1], p[1:]):
        d = b - a
        length = float(np.hypot(*d))
        if length < 1e-9:
            continue
        mid = (a + b) / 2.0
        probe = mid + PROBE * np.array([d[1], -d[0]]) / length
        if near.contains(shapely.Point(*mid)) and beyond.contains(shapely.Point(*probe)):
            total += length
    return total


def _above_ground(run: np.ndarray, pts: np.ndarray, zt: np.ndarray, terrain: HeightField) -> List[np.ndarray]:
    """The parts of a barrier run (point indices) not buried under the terrain."""
    p = pts[run]
    up = zt[run] >= terrain.sample(p[:, 0], p[:, 1]) - BURIED
    out, cur = [], []
    for k, ok in zip(run, up):
        if ok:
            cur.append(k)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [np.array(c) for c in out if len(c) >= 2]


def _barrier_runs(pts: np.ndarray, zt: np.ndarray, self_index: int, tree: STRtree, zpoly) -> List[np.ndarray]:
    """Index runs (into the closed ring ``pts``) of the edge segments that need a barrier."""
    n = len(pts)
    nxt = np.roll(pts, -1, axis=0)
    mid = (pts + nxt) / 2.0
    d = nxt - pts
    length = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    right = np.stack([d[:, 1], -d[:, 0]], axis=1) / length[:, None]
    probe = mid + PROBE * right
    z_mid = (zt + np.roll(zt, -1)) / 2.0
    open_ = np.zeros(n, dtype=bool)
    pi, gi = tree.query(shapely.points(probe), predicate="within")
    for j in np.unique(gi):
        k = pi[gi == j]
        zj = zpoly(int(j), mid[k])                      # both heights at the joint, not 0.6 m apart on a slope
        open_[k[np.abs(zj - z_mid[k]) <= STEP]] = True
    if open_.all():
        return []
    # runs of closed segments, cyclic; segment k joins points k and k + 1
    start = int(np.argmax(open_))             # begin the scan at an open segment
    runs, cur = [], []
    for s in range(1, n + 1):
        k = (start + s) % n
        if not open_[k]:
            cur.append(k)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return [np.array(r + [(r[-1] + 1) % n]) for r in runs]


def _piers(poly: shapely.Polygon, z_of, terrain: HeightField, tree: STRtree, owner: np.ndarray,
           kinds: List[str]) -> List[Triangles]:
    inner = poly.buffer(-PIER_SIZE)
    if inner.is_empty:
        return []
    xmin, ymin, xmax, ymax = inner.bounds
    xs = np.arange(np.ceil(xmin / PIER_SPACING), np.floor(xmax / PIER_SPACING) + 1) * PIER_SPACING
    ys = np.arange(np.ceil(ymin / PIER_SPACING), np.floor(ymax / PIER_SPACING) + 1) * PIER_SPACING
    if not len(xs) or not len(ys):
        return []
    gx, gy = np.meshgrid(xs, ys)
    c = np.stack([gx.ravel(), gy.ravel()], axis=1)
    c = c[shapely.contains_xy(inner, c[:, 0], c[:, 1])]
    out = []
    h = PIER_SIZE / 2.0
    for x, y in c:
        foot = shapely.box(x - h, y - h, x + h, y + h)
        if any(kinds[owner[j]] == GROUND for j in tree.query(foot, predicate="intersects")):
            continue                                       # a road at grade below: no pier on it
        z_top = float(z_of(np.array([[x, y]]))[0]) - THICKNESS
        g = float(terrain.sample(x, y))
        if z_top - g < PIER_MIN:
            continue
        sq = np.array([[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]])   # counter-clockwise
        out.append(side_faces(sq, np.full(4, g - 0.3), np.full(4, z_top), closed=True, facing_right=True))
    return out
