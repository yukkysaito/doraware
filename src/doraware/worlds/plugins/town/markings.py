"""Road markings of a ``town`` world (map frame polygons), after the Japanese road
marking standard (道路標示), simplified:

* centre line: white (local roads; dashed 5 m / 5 m, solid within 30 m of a stop
  line) or a double yellow line (arterials with a narrow centre: no crossing); a
  lane-wide median is a hatched zebra zone (導流帯) outlined in white, giving way to the
  right-turn pockets near the junctions: a yellow line between a pocket and the
  oncoming lanes, a white line between it and lane 0, turn arrows in it and lane 0's
  arrows straight only;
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

from doraware.worlds.plugins.town.network import (ARMS, CROSSWALK, POCKET_TAPER, RB_ISLAND, RB_WIDTH, SHOULDER,
                                                  Network)

LINE = 0.15               # [m] line width
STOP_LINE = 0.45          # [m]
STRIPE = 0.45             # [m] crosswalk stripes and gaps
DASH = (5.0, 5.0)         # [m] line, gap
SOLID_NEAR_STOP = 30.0    # [m]
BAY = (2.5, 5.0)          # [m] parking bay width, depth
AISLE = 6.5               # [m]
HATCH = 2.0               # [m] spacing of a hatched zone's stripes (45 degrees)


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


def _perp(d) -> np.ndarray:
    """``d`` turned left by 90 degrees."""
    return np.array([-d[1], d[0]], float)


def _diamond(pos, d) -> shapely.Geometry:
    d = np.asarray(d, float)
    n = np.array([-d[1], d[0]])
    outer = shapely.Polygon([pos + d * 2.5, pos + n * 0.75, pos - d * 2.5, pos - n * 0.75])
    return outer.difference(outer.buffer(-0.2, join_style="mitre"))


def _hatched(zone: shapely.Geometry, d) -> List[shapely.Geometry]:
    """A hatched zone (導流帯): its outline and stripes at 45 degrees to ``d`` inside it."""
    if zone.is_empty or zone.area < 1.0:
        return []
    out = [zone.boundary.buffer(LINE / 2, cap_style="flat")]
    d = np.asarray(d, float)
    n = np.array([-d[1], d[0]])
    u = (d + n) / np.linalg.norm(d + n)
    v = np.array([-u[1], u[0]])
    c = np.asarray(zone.centroid.coords[0])
    r = float(np.sqrt(zone.envelope.area)) + float(zone.length)
    inner = zone.buffer(-0.15)
    for k in range(-int(r / HATCH) - 1, int(r / HATCH) + 2):
        mid = c + v * k * HATCH
        out.append(shapely.LineString([mid - u * r, mid + u * r]).buffer(LINE, cap_style="flat").intersection(inner))
    return out


BIKE_NAV = (10.0, 1.5, 0.75, 0.35)   # [m] bicycle navigation marks: spacing, length, width, from the kerb edge


def _bike_nav(net: Network, side: float) -> shapely.Geometry:
    """Blue bicycle navigation marks (自転車ナビマーク) along the kerb edge of the two-lane streets'
    lanes: an arrowhead (chevron) pointing the way of the traffic every BIKE_NAV[0], away from the
    junctions (no lane changes or turns are marked)."""
    out = []
    for ln in net.lanes:
        if ln.kind != "road" or ln.index < 0:
            continue
        r = net.roads[ln.road]
        if r.cls.lanes != 1:
            continue
        pts = np.asarray(ln.points, float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] < 30.0:
            continue
        for at in np.arange(12.0, s[-1] - 12.0, BIKE_NAV[0]):
            i = min(int(np.searchsorted(s, at)), len(pts) - 1)
            p = np.array([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])])
            d = pts[min(i, len(pts) - 1)] - pts[max(i - 1, 0)]
            d /= max(np.linalg.norm(d), 1e-9)
            kerb = side * np.array([-d[1], d[0]])           # towards the lane's kerb (left when driving on the left)
            c = p + kerb * (ln.width / 2 - BIKE_NAV[3] - BIKE_NAV[2] / 2)
            w, L = BIKE_NAV[2] / 2, BIKE_NAV[1]
            n = np.array([-d[1], d[0]])
            tip, back = c + d * L / 2, c - d * L / 2
            chevron = shapely.Polygon([back + n * w, tip, back - n * w, back - n * w * 0.4 + d * L * 0.35,
                                       c + d * L * 0.05, back + n * w * 0.4 + d * L * 0.35])
            if chevron.is_valid:
                out.append(chevron)
    return unary_union(out) if out else shapely.Polygon()


def markings(net: Network, parking_lot: shapely.Polygon = None) -> Dict[str, shapely.Geometry]:
    """Marking polygons by colour (``white``, ``yellow``, ``blue``: bicycle navigation marks)."""
    side = 1.0 if net.params.drive_side == "left" else -1.0
    white: List[shapely.Geometry] = []
    yellow: List[shapely.Geometry] = []
    pockets: Dict[Tuple[int, int], object] = {}                   # (road, junction ahead) -> its pocket lane
    for ln in net.lanes:
        if ln.kind == "road" and ln.index < 0:
            r = net.roads[ln.road]
            end = ln.points[-1]
            near_b = min((r.a, r.b), key=lambda j: np.hypot(net.junctions[j].x - end[0], net.junctions[j].y - end[1]))
            pockets[(r.id, near_b)] = ln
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
        median = r.arterial and cen >= 0.8 * lw
        if median:                                                # hatched, but where the pockets are
            zone = shapely.Polygon([p0 - nl * cen / 2, p1 - nl * cen / 2, p1 + nl * cen / 2, p0 + nl * cen / 2])
            for jid, toward in ((r.b, 1.0), (r.a, -1.0)):
                pk = pockets.get((r.id, jid))
                if pk is None:
                    continue
                dd = d * toward
                tip = (p1 if toward > 0 else p0)                  # the crosswalk's outer edge
                e = pk.points[-1]                                 # its stop line, then on to the crosswalk
                e2 = e + dd * float(np.dot(tip - e, dd))
                w2 = _perp(dd) * pk.width / 2
                body = shapely.LineString(pk.points).buffer(pk.width / 2, cap_style="flat").union(
                    shapely.Polygon([e - w2, e2 - w2, e2 + w2, e + w2]))
                zone = zone.difference(body.buffer(0.05))
                along = float(np.dot(pk.points[-1] - pk.points[0], dd))
                q0 = pk.points[-1] - dd * (along - POCKET_TAPER)  # where the pocket is full width
                far = -_perp(dd) * side * (pk.width / 2)          # its edge toward the oncoming lanes
                yellow.append(_line(q0 + far, pk.points[-1] + far, LINE))
                near = _perp(dd) * side * (pk.width / 2)          # its edge toward lane 0
                white.append(_line(q0 + near, pk.points[-1] + near, LINE))
                kind = ("right",) if side > 0 else ("left",)
                for dist in (6.0, 6.0 + 9.0):
                    if dist + 3.0 < along - POCKET_TAPER:
                        white.append(_arrow(pk.points[-1] - dd * dist, dd, kind, side))
                white.append(_line(e + dd * (STOP_LINE / 2) - w2, e + dd * (STOP_LINE / 2) + w2, STOP_LINE))
            white.extend(_hatched(zone, d))
        elif r.arterial:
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
                        if k not in (0, n - 1) or (k == 0 and (r.id, jn_end.id) in pockets):
                            kinds = ("straight",)             # (lane 0 beside a right-turn pocket)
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
    white_all = unary_union(white)
    clear = white_all.buffer(0.3)                                    # (not over the other markings)
    blue = unary_union([g for g in getattr(_bike_nav(net, side), "geoms", []) if not g.intersects(clear)])
    return {"white": white_all, "yellow": unary_union(yellow), "blue": blue}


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
