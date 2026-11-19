"""Land use of a ``town`` world (map frame): the carriageway, the sidewalks with
their kerbs, the blocks between them and what each block is (downtown, mixed,
residential, park, parking, the outer belt), and the pedestrians' walkways
(a loop along every sidewalk, joined by the crosswalks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import shapely
from shapely.ops import substring, unary_union

from doraware.worlds.plugins.town.meshkit import polygons
from doraware.worlds.plugins.town.network import ARMS, FILLET, RB_ISLAND, RB_WIDTH, Network, axis_of, resample

KERB_HEIGHT = 0.15        # [m]
KERB_STONE = 0.2          # [m] width of the kerb stone along the carriageway
WALK_OFFSET = 1.4         # [m] the walking line from the edge of a block (mid-sidewalk)
DRIVEWAY = 8.0            # [m] width of the parking lot's entrance
PARK_CELL = (3, 2)        # block cells (i, j) of the park and the parking lot
PARKING_CELL = (0, 1)
BUSY = {"downtown": 3.0, "mixed": 2.0, "park": 2.0, "parking": 1.0, "residential": 0.8, "outer": 1.2}  # people


@dataclass
class Block:
    id: int
    cell: Tuple[int, int]               # (-1, -1): the outer belt
    kind: str                           # downtown | mixed | residential | park | parking | outer
    lot: shapely.Polygon                # land inside the sidewalks
    frontage: Dict[str, str] = field(default_factory=dict)


@dataclass
class Layout:
    bounds: Tuple[float, float, float, float]
    carriageway: shapely.Geometry
    sidewalks: shapely.Geometry
    driveways: shapely.Geometry
    blocks: List[Block]
    walk_nodes: List[Tuple[float, float]]
    walk_edges: List[dict]
    islands: List[shapely.Polygon] = field(default_factory=list)   # roundabouts' central islands

    def walkways_json(self) -> dict:
        """Walkway nodes and edges (``raised``: the stretches on the sidewalk, at ``kerb``
        height above the road), and how busy each edge is (``weight``: more people
        downtown)."""
        return {"nodes": [[round(x, 3), round(y, 3)] for x, y in self.walk_nodes], "edges": self.walk_edges,
                "kerb": KERB_HEIGHT}


def _strip(net: Network, rid: int, extra: float) -> shapely.Geometry:
    """A road's rectangle between its junction centres, reaching across the crossing
    roads at its ends, ``extra`` wider on each side than its carriageway."""
    r = net.roads[rid]
    ja, jb = net.junctions[r.a], net.junctions[r.b]
    d = np.array([jb.x - ja.x, jb.y - ja.y])
    d /= np.linalg.norm(d)

    def cross_hw(jn) -> float:
        if jn.roundabout:                         # into the ring's carriageway (its curve closes the gap)
            return -(RB_ISLAND + RB_WIDTH - 1.0)
        if jn.corner is not None:                 # a curved corner: the strip ends where its curve starts
            return -jn.radius
        return max(net.roads[q].half_width for a, q in jn.arms.items() if axis_of(a) != r.axis)
    p0 = np.array([ja.x, ja.y]) - d * cross_hw(ja)
    p1 = np.array([jb.x, jb.y]) + d * cross_hw(jb)
    return shapely.LineString([p0, p1]).buffer(r.half_width + extra, cap_style="flat")


def _curve(net: Network, jn, extra: float) -> shapely.Geometry:
    """A curved corner's surface: the annulus sector between its arms' mouths, ``extra``
    wider on each side than the carriageway."""
    hw = max(net.roads[q].half_width for q in jn.arms.values()) + extra
    outer, inner = jn.corner_arc(jn.radius + hw), jn.corner_arc(jn.radius - hw)
    return shapely.Polygon(np.concatenate([outer, inner[::-1]]))


def build_layout(net: Network) -> Layout:
    p = net.params
    curves = [jn for jn in net.junctions if jn.corner is not None]
    rings = [jn for jn in net.junctions if jn.roundabout]
    islands = [shapely.Point(jn.x, jn.y).buffer(RB_ISLAND, 64) for jn in rings]
    car = unary_union([_strip(net, r.id, 0.0) for r in net.roads] + [_curve(net, jn, 0.0) for jn in curves]
                      + [shapely.Point(jn.x, jn.y).buffer(RB_ISLAND + RB_WIDTH, 64) for jn in rings])
    car = car.buffer(FILLET, join_style="round").buffer(-FILLET, join_style="round")   # kerb returns at corners
    car = car.buffer(-3.0, join_style="round").buffer(3.0, join_style="round")          # rounded outer corners
    car = car.difference(unary_union(islands)) if islands else car
    outer = unary_union([_strip(net, r.id, r.cls.sidewalk) for r in net.roads]
                        + [_curve(net, jn, max(net.roads[q].cls.sidewalk for q in jn.arms.values())) for jn in curves]
                        + [shapely.Point(jn.x, jn.y).buffer(RB_ISLAND + RB_WIDTH + net.params.local.sidewalk, 64)
                           for jn in rings])
    outer = outer.buffer(FILLET, join_style="round").buffer(-FILLET, join_style="round")
    outer = unary_union([outer, car])
    m = p.outer_belt + max(rr.half_width + rr.cls.sidewalk for rr in net.roads)
    bounds = (min(p.grid_x) - m, max(p.grid_x) + m, min(p.grid_y) - m, max(p.grid_y) + m)
    town = shapely.box(bounds[0], bounds[2], bounds[1], bounds[3])
    lots = polygons(town.difference(outer))
    blocks: List[Block] = []
    cx, cy = np.mean(p.grid_x), np.mean(p.grid_y)
    span = max(max(p.grid_x) - min(p.grid_x), max(p.grid_y) - min(p.grid_y)) / 2.0
    driveways = []
    for lot in sorted(lots, key=lambda g: (round(g.centroid.x, 1), round(g.centroid.y, 1))):
        if lot.area < 50.0:
            continue
        if len(lot.interiors):
            blocks.append(Block(len(blocks), (-1, -1), "outer", lot))
            continue
        c = lot.centroid
        i = int(np.searchsorted(p.grid_x, c.x)) - 1
        j = int(np.searchsorted(p.grid_y, c.y)) - 1
        d = math.hypot(c.x - cx, c.y - cy) / span
        kind = "downtown" if d < 0.45 else ("mixed" if d < 0.85 else "residential")
        if (i, j) == PARK_CELL:
            kind = "park"
        elif (i, j) == PARKING_CELL:
            kind = "parking"
            driveways.append(_driveway(net, lot, i, j))
        blocks.append(Block(len(blocks), (i, j), kind, lot))
    drive = unary_union(driveways) if driveways else shapely.Polygon()
    sidewalks = outer.difference(car).difference(drive)
    if islands:
        sidewalks = sidewalks.difference(unary_union(islands))
    nodes, edges = _walkways(net, blocks, drive)
    return Layout(bounds, car, sidewalks, drive, blocks, nodes, edges, islands)


def _driveway(net: Network, lot: shapely.Polygon, i: int, j: int) -> shapely.Polygon:
    """The parking lot's entrance: across the sidewalk on its east side, mid-block."""
    p = net.params
    x = p.grid_x[i + 1]
    y = (p.grid_y[j] + p.grid_y[j + 1]) / 2.0
    xmax = lot.bounds[2]
    return shapely.box(xmax - 1.0, y - DRIVEWAY / 2, x, y + DRIVEWAY / 2)


def _raised(pts: np.ndarray, drive: shapely.Geometry) -> List[List[float]]:
    """The stretches of a walkway polyline on the raised sidewalk (not across a driveway)."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if drive.is_empty:
        return [[0.0, round(float(s[-1]), 3)]]
    zone = drive.buffer(0.05)
    up = [not zone.contains(shapely.Point(p)) for p in pts]
    out, start = [], None
    for k, u in enumerate(up):
        if u and start is None:
            start = s[k]
        if not u and start is not None:
            out.append([round(float(start), 3), round(float(s[k - 1]), 3)])
            start = None
    if start is not None:
        out.append([round(float(start), 3), round(float(s[-1]), 3)])
    return out


def _walkways(net: Network, blocks: List[Block], drive: shapely.Geometry = shapely.Polygon()):
    """Walk loops along the sidewalks (one per block), split at the crosswalk landings,
    and the crosswalks between them."""
    loops = []
    for b in blocks:
        g = b.lot.buffer(WALK_OFFSET, join_style="round")
        ring = g.interiors[0] if b.kind == "outer" and len(g.interiors) else g.exterior
        loops.append(shapely.LineString(ring.coords))
    nodes: List[Tuple[float, float]] = []
    edges: List[dict] = []
    landings: Dict[int, List[Tuple[float, int]]] = {k: [] for k in range(len(loops))}
    cw_nodes = []
    marks_of: Dict[int, List[Tuple[float, int]]] = {}
    for cw in net.crosswalks:
        ends = []
        for end in (0, 1):
            kerb = cw.points[end]
            out = kerb + (kerb - cw.points[1 - end]) / np.linalg.norm(kerb - cw.points[1 - end]) * WALK_OFFSET
            pt = shapely.Point(out)
            k = int(np.argmin([lp.distance(pt) for lp in loops]))
            s = loops[k].project(pt)
            q = loops[k].interpolate(s)
            nodes.append((q.x, q.y))
            landings[k].append((s, len(nodes) - 1))
            ends.append((len(nodes) - 1, kerb))
        (na, ka), (nb, kb) = ends
        pts = np.array([nodes[na], ka, kb, nodes[nb]])
        cw_nodes.append((cw.id, na, nb, pts))
    for k, loop in enumerate(loops):
        marks = sorted(landings[k])
        if not marks:                                     # a loop without crosswalks: four nodes on it
            for f in (0.0, 0.25, 0.5, 0.75):
                q = loop.interpolate(f, normalized=True)
                nodes.append((q.x, q.y))
                marks.append((f * loop.length, len(nodes) - 1))
        marks_of[k] = marks
        for x in range(len(marks)):
            s0, n0 = marks[x]
            s1, n1 = marks[(x + 1) % len(marks)]
            if len(marks) == 1:
                s1 += loop.length
            pts = _along(loop, s0, s1)
            if len(pts) >= 2:
                edges.append({"a": n0, "b": n1, "points": [[round(a, 3), round(b, 3)] for a, b in pts],
                              "kind": "sidewalk", "crosswalk": -1, "raised": _raised(pts, drive),
                              "weight": BUSY[blocks[k].kind]})
    for k, b in enumerate(blocks):                          # through the parking lot along its aisles
        if b.kind == "parking":
            edges += _lot_walks(b.lot, nodes, [n for _, n in marks_of[k]], drive)
    for cid, na, nb, pts in cw_nodes:
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)          # landing, kerb, kerb, landing
        edges.append({"a": na, "b": nb, "points": [[round(a, 3), round(b, 3)] for a, b in pts],
                      "kind": "crosswalk", "crosswalk": cid,
                      "raised": [[0.0, round(float(seg[0]), 3)], [round(float(seg[0] + seg[1]), 3),
                                                                   round(float(seg.sum()), 3)]]})
    return nodes, edges


LOT_WALK = (3.0, 7.0)     # [m] the lot walks' legs: in from its west edge (before the bays), its east edge (the drive)


def _lot_walks(lot: shapely.Polygon, nodes: List[Tuple[float, float]], loop_nodes: List[int],
               drive: shapely.Geometry) -> List[dict]:
    """Walkways through the parking lot (``kind`` "lot"): from the sidewalk node nearest the
    west end of each aisle, into the lot clear of its bays, along the aisle's middle and out to
    the node nearest its east end (the traffic model uses them only when asked: ``lot_walk``)."""
    from doraware.worlds.plugins.town.markings import AISLE, BAY, parking_bays
    bays, _ = parking_bays(lot)
    if not bays or not loop_nodes:
        return []
    lx0, _, lx1, _ = lot.bounds
    xw, xe = lx0 + LOT_WALK[0], lx1 - LOT_WALK[1]
    rows = sorted({round(y, 3) for _, y, yaw in bays if yaw > 0})      # each aisle above a row facing it
    out = []
    for row in rows:
        ya = row + BAY[1] / 2 + AISLE / 2
        near = lambda x: min(loop_nodes, key=lambda n: math.hypot(nodes[n][0] - x, nodes[n][1] - ya))  # noqa: E731
        na, nb = near(lx0), near(lx1)
        if na == nb:
            continue
        ya0 = min(max(nodes[na][1], lot.bounds[1] + 1.0), lot.bounds[3] - 1.0)
        yb0 = min(max(nodes[nb][1], lot.bounds[1] + 1.0), lot.bounds[3] - 1.0)
        corners = np.array([nodes[na], (xw, ya0), (xw, ya), (xe, ya), (xe, yb0), nodes[nb]])
        pts = resample(corners, 1.0)
        out.append({"a": na, "b": nb, "points": [[round(a, 3), round(b, 3)] for a, b in pts], "kind": "lot",
                    "crosswalk": -1, "raised": _raised(pts, drive.union(lot)), "weight": BUSY["parking"]})
    return out


def _along(loop: shapely.LineString, s0: float, s1: float) -> np.ndarray:
    """Points of a closed loop from s0 to s1 (s1 < s0 wraps), resampled every metre."""
    if s1 <= s0:
        s1 += loop.length
    if s1 <= loop.length:
        part = np.asarray(substring(loop, s0, s1).coords)
    else:
        a = np.asarray(substring(loop, s0, loop.length).coords)
        b = np.asarray(substring(loop, 0.0, s1 - loop.length).coords)
        part = np.concatenate([a, b[1:]])
    if len(part) < 2:
        return part
    return resample(part, 1.0)


def arm_vector(arm: str) -> np.ndarray:
    return np.array(ARMS[arm])
