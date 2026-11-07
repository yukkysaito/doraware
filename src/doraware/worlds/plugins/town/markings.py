"""Road markings of a ``town`` world (map frame polygons), after the Japanese road
marking standard (道路標示), simplified:

* centre line: white (local roads; dashed 5 m / 5 m, solid within 30 m of a stop
  line) or a double yellow line (arterials: no crossing of the centre);
* lane lines between lanes of one direction: white dashed, solid near stop lines;
* edge lines (車道外側線) along the carriageway edges between the junctions, and all
  of these as arcs round the curved corners; a roundabout's ring edges (the outer
  one dashed where traffic enters and leaves) and give-way lines at its entries;
* stop lines, zebra crosswalks, diamond marks (crosswalk ahead) 30 m and 50 m
  before a crosswalk, and direction arrows on the approach lanes of arterials;
* parking bays in the parking lot.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import shapely
import shapely.ops
from shapely.ops import unary_union

from doraware.worlds.plugins.town.network import ARMS, CROSSWALK, RB_ISLAND, RB_WIDTH, SHOULDER, Network

LINE = 0.15               # [m] line width
STOP_LINE = 0.45          # [m]
STRIPE = 0.45             # [m] crosswalk stripes and gaps
DASH = (5.0, 5.0)         # [m] line, gap
SOLID_NEAR_STOP = 30.0    # [m]
BAY = (2.5, 5.0)          # [m] parking bay width, depth
AISLE = 6.5               # [m]


def _line(p0, p1, width: float) -> shapely.Polygon:
    return shapely.LineString([p0, p1]).buffer(width / 2.0, cap_style="flat")


def _dashed(p0, p1, width: float, solid_start: float, solid_end: float) -> List[shapely.Polygon]:
    """A line from p0 to p1, solid for ``solid_start`` / ``solid_end`` metres at its ends
    and dashed between (the dashes centred in the middle part)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 1e-6:
        return []
    d = (p1 - p0) / L
    out = []
    a, b = min(solid_start, L), max(L - solid_end, 0.0)
    if a > 0:
        out.append(_line(p0, p0 + d * a, width))
    if b < L:
        out.append(_line(p0 + d * b, p1, width))
    if b - a > DASH[0]:
        period = sum(DASH)
        n = int((b - a + DASH[1]) // period)
        start = a + (b - a - (n * period - DASH[1])) / 2.0
        for k in range(n):
            s = start + k * period
            out.append(_line(p0 + d * s, p0 + d * (s + DASH[0]), width))
    return out


def _curve_line(pts: np.ndarray, width: float) -> shapely.Geometry:
    return shapely.LineString(pts).buffer(width / 2.0, cap_style="flat", join_style="round")


def _curve_dashed(pts: np.ndarray, width: float) -> List[shapely.Geometry]:
    """A dashed line along a polyline (DASH line and gap by arc length, centred)."""
    line = shapely.LineString(pts)
    L = line.length
    period = sum(DASH)
    n = int((L + DASH[1]) // period)
    start = (L - (n * period - DASH[1])) / 2.0
    out = []
    for k in range(n):
        s = start + k * period
        seg = shapely.ops.substring(line, s, s + DASH[0])
        out.append(seg.buffer(width / 2.0, cap_style="flat", join_style="round"))
    return out


def _head(tip, d, length: float = 1.1, width: float = 0.9) -> shapely.Polygon:
    """An arrow head: a triangle with its tip at ``tip`` pointing along ``d``."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    base = np.asarray(tip, float) - d * length
    return shapely.Polygon([tip, base + n * width / 2, base - n * width / 2])


def _arrow(pos, d, kinds: Tuple[str, ...], side: float) -> shapely.Geometry:
    """A direction arrow (5 m long) at ``pos`` pointing along ``d``; ``kinds``: straight,
    left, right (left / right of the travel direction): a shaft with a head, and a
    branch bending off it for a turn."""
    d = np.asarray(d, float)
    n = np.array([-d[1], d[0]])

    def at(u, v):
        return np.asarray(pos, float) + d * u + n * v
    parts = [shapely.LineString([at(-2.5, 0.0), at(1.4 if "straight" in kinds else -0.2, 0.0)])
             .buffer(0.15, cap_style="flat")]
    if "straight" in kinds:
        parts.append(_head(at(2.5, 0.0), d))
    for k, sgn in (("left", 1.0), ("right", -1.0)):
        if k in kinds:
            bend = [at(-0.9, 0.0), at(-0.1, 0.35 * sgn), at(0.5, 0.95 * sgn)]
            parts.append(shapely.LineString(bend).buffer(0.15, cap_style="flat", join_style="round"))
            dirv = at(0.5, 0.95 * sgn) - at(-0.1, 0.35 * sgn)
            parts.append(_head(at(0.5, 0.95 * sgn) + dirv / np.linalg.norm(dirv) * 0.95, dirv, 1.0, 0.85))
    return unary_union(parts)


def _diamond(pos, d) -> shapely.Geometry:
    d = np.asarray(d, float)
    n = np.array([-d[1], d[0]])
    outer = shapely.Polygon([pos + d * 2.5, pos + n * 0.75, pos - d * 2.5, pos - n * 0.75])
    return outer.difference(outer.buffer(-0.2, join_style="mitre"))


def markings(net: Network, parking_lot: shapely.Polygon = None) -> Dict[str, shapely.Geometry]:
    """Marking polygons by colour (``white``, ``yellow``)."""
    side = 1.0 if net.params.drive_side == "left" else -1.0
    white: List[shapely.Geometry] = []
    yellow: List[shapely.Geometry] = []
    for r in net.roads:
        ja, jb = net.junctions[r.a], net.junctions[r.b]
        arm_a, arm_b = ("e", "w") if r.axis == "x" else ("n", "s")
        d = np.array(ARMS[arm_a])
        nl = np.array([-d[1], d[0]])
        ca, cb = np.array([ja.x, ja.y]), np.array([jb.x, jb.y])
        # the marked stretch: between the crosswalks' outer edges (stop lines of each direction inside it)
        s0, s1 = ja.mouth[arm_a][1], np.linalg.norm(cb - ca) - jb.mouth[arm_b][1]
        stop_a = ja.mouth[arm_a][2] - ja.mouth[arm_a][1]          # stop line distance into the stretch
        stop_b = jb.mouth[arm_b][2] - jb.mouth[arm_b][1]
        p0, p1 = ca + d * s0, ca + d * s1
        lw, n, cen = r.cls.lane_width, r.cls.lanes, r.cls.centre
        if r.arterial:
            for off in (-cen / 2 + 0.2, cen / 2 - 0.2):
                yellow.append(_line(p0 + nl * off, p1 + nl * off, LINE))
        else:
            white.extend(_dashed(p0, p1, LINE, SOLID_NEAR_STOP + stop_a if ja.signalised else 8.0,
                                 SOLID_NEAR_STOP + stop_b if jb.signalised else 8.0))
        hw = r.half_width
        for sgn in (1.0, -1.0):                                   # edge lines
            off = sgn * (hw - SHOULDER + LINE / 2 + 0.1)
            white.append(_line(p0 + nl * off, p1 + nl * off, LINE))
        for direction, (start, end, jn_end, stop_d) in (
                (1.0, (p0, p1, jb, stop_b)), (-1.0, (p1, p0, ja, stop_a))):
            dd = d * direction
            nn = nl * direction * side                            # towards this direction's lanes
            for k in range(1, n):                                 # lane lines
                off = cen / 2 + k * lw
                white.extend(_dashed(start + nn * off, end + nn * off, LINE, 8.0,
                                     SOLID_NEAR_STOP + stop_d if jn_end.signalised else 8.0))
            if jn_end.signalised:
                sl = end - dd * (stop_d - STOP_LINE / 2)
                white.append(_line(sl + nn * (cen / 2), sl + nn * (cen / 2 + n * lw), STOP_LINE))
                cw_edge = end                                    # the crosswalk's outer edge
                for k in range(n):
                    centre = cen / 2 + (k + 0.5) * lw
                    for dist in (30.0, 50.0):
                        if dist + 5.0 < np.linalg.norm(end - start):
                            white.append(_diamond(cw_edge - dd * dist + nn * centre, dd))
                    if r.arterial:
                        kinds = ("straight", "left") if (k == n - 1) == (side > 0) else ("straight", "right")
                        if k not in (0, n - 1):
                            kinds = ("straight",)
                        for dist in (stop_d + 8.0, stop_d + 22.0):
                            white.append(_arrow(cw_edge - dd * dist + nn * centre, dd, kinds, side))
    for jn in net.junctions:                                     # the curved corners: the same lines as arcs
        if jn.corner is None:
            continue
        r = net.roads[next(iter(jn.arms.values()))]
        lw, n, cen, hw = r.cls.lane_width, r.cls.lanes, r.cls.centre, r.half_width
        if r.arterial:
            for off in (-cen / 2 + 0.2, cen / 2 - 0.2):
                yellow.append(_curve_line(jn.corner_arc(jn.radius + off), LINE))
        else:
            white.extend(_curve_dashed(jn.corner_arc(jn.radius), LINE))
        for sgn in (1.0, -1.0):
            white.append(_curve_line(jn.corner_arc(jn.radius + sgn * (hw - SHOULDER + LINE / 2 + 0.1)), LINE))
            for k in range(1, n):
                white.extend(_curve_dashed(jn.corner_arc(jn.radius + sgn * (cen / 2 + k * lw)), LINE))
    for jn in net.junctions:                                     # roundabouts: the ring's edges, give-way lines
        if not jn.roundabout:
            continue
        c = np.array([jn.x, jn.y])

        def circle(r, k=160):
            return np.stack([c + r * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, k + 1)])
        white.append(_curve_line(circle(RB_ISLAND + 0.35), LINE))
        white.extend(_curve_dashed(circle(RB_ISLAND + RB_WIDTH - 0.35), LINE))
        for arm, rid in jn.arms.items():
            r = net.roads[rid]
            d = np.array(ARMS[arm])
            nl = np.array([-d[1], d[0]])
            at = c + d * jn.mouth[arm][0]
            inward = -side                                    # the incoming lanes' side (looking out along d)
            for k in range(int(r.cls.lanes * r.cls.lane_width / 0.9)):    # a dashed give-way line across them
                off = r.cls.centre / 2 + 0.25 + k * 0.9
                p = at + nl * inward * off
                white.append(_line(p, p + nl * inward * 0.5, 0.3))
    for cw in net.crosswalks:                                     # zebra stripes across the carriageway
        a, b = cw.points
        across = (b - a) / np.linalg.norm(b - a)
        along = np.array(ARMS[cw.arm])
        L = float(np.linalg.norm(b - a)) - 2 * SHOULDER
        k = int((L + STRIPE) // (2 * STRIPE))
        first = SHOULDER + (L - (2 * k - 1) * STRIPE) / 2.0
        mid = (cw.polygon[0] + cw.polygon[2]) / 2.0
        for i in range(k):
            t = first + i * 2 * STRIPE + STRIPE / 2
            c = a + across * t
            c = c + along * float(np.dot(mid - c, along))
            white.append(_line(c - along * (CROSSWALK / 2 - 0.25), c + along * (CROSSWALK / 2 - 0.25), STRIPE))
    if parking_lot is not None and not parking_lot.is_empty:
        white.extend(parking_bays(parking_lot)[1])
    return {"white": unary_union(white), "yellow": unary_union(yellow)}


def parking_bays(lot: shapely.Polygon, margin: float = 2.0) -> Tuple[List[Tuple[float, float, float]], List]:
    """Bays in rows along x in a (rectangular) parking lot: their centres and yaw, and the
    painted lines (a row of bays on both sides of each aisle)."""
    x0, y0, x1, y1 = lot.bounds
    x0, y0, x1, y1 = x0 + margin + 4.0, y0 + margin, x1 - margin - 10.0, y1 - margin
    bays, lines = [], []
    y = y0
    while y + 2 * BAY[1] + AISLE <= y1 + 1e-9:
        for row_y, yaw in ((y, np.pi / 2), (y + BAY[1] + AISLE, -np.pi / 2)):
            n = int((x1 - x0) // BAY[0])
            for k in range(n + 1):
                x = x0 + k * BAY[0]
                lines.append(_line((x, row_y), (x, row_y + BAY[1]), LINE))
                if k < n:
                    bays.append((x + BAY[0] / 2, row_y + BAY[1] / 2, yaw))
            back = row_y if yaw > 0 else row_y + BAY[1]
            lines.append(_line((x0, back), (x0 + n * BAY[0], back), LINE))
        y += 2 * BAY[1] + AISLE + 1.0
    return bays, lines
