"""Street furniture of a ``town`` world (map frame): street trees, street lights,
vehicle and pedestrian signal heads with their poles, the park's trees, and the
pedestrian guard fences (横断防止柵) along the arterials' kerbs, bus stops on the
arterials (a pole with its sign and a shelter with a bench), and benches with
litter bins along the park's edge.
Written to ``furniture.json`` for the GUI, which builds and instances the models
(and lights the signal lamps from the simulated signal states); their trunks and
poles are collision footprints like the buildings' (a tree's ``lawn`` 1: on grass, a park's or
the open ground behind the buildings, no tree pit round it).

    {"frame": "map", "trees": [[x, y, kind, scale, yaw(, lawn)]], "lights": [[x, y, yaw, banner]],
     "signals": [{"group", "kind": "vehicle" | "pedestrian", "x", "y", "z", "yaw", "pole": [x, y]}],
     "poles": [[x, y, yaw]], "wires": [[i, j], ...], "fences": [[x0, y0, x1, y1], ...],
     "bus_stops": [[x, y, yaw, side]], "benches": [[x, y, yaw]], "bins": [[x, y]],
     "hedges": [[x0, y0, x1, y1], ...], "bicycles": [[x, y, yaw]], "hydrants": [[x, y, yaw]],
     "aircons": [[x, y, z, yaw]], "bollards": [[x, y]], "road_signs": [[x, y, yaw, kind]],
     "guide_signs": [[x, y, yaw, arm, left, straight, right]], "post_boxes": [[x, y, yaw]],
     "shrines": [[x, y, yaw]],
     "facades": [[x0, y0, x1, y1, z0, z1, windows, margin, bays, r, g, b]],
     "doors": [[x, y, ux, uy, "entrance" | "house"]], "house_walls": [[x0, y0, x1, y1], ...]}

The GUI draws bicycles, hydrants, air conditioner units and the park's bins (as the CC0
models of `doraware world assets` when downloaded, else simple shapes). ``facades`` are the
urban walls' rows of window bays (``buildings._facades``): the GUI sets window trims, sills
and shop fronts on them (Blender models of `doraware world assets`) where the facade shader
draws the windows.

``doors`` stand on the buildings' street walls ((ux, uy) along the wall; it faces right of that):
an urban building's entrance in the middle bay, a house's front door; ``house_walls`` are the
block walls in front of the houses, open at their gates (collision footprints; buildings.py meshes
them). A street light's ``banner`` is 1 on the arterials (the GUI hangs a banner on it). ``bollards``
stand at both ends of the crosswalks, beside them (collision footprints).

``hedges`` are low clipped hedges in the arterials' tree strips, between neighbouring
street trees (not across crosswalks, driveways or bus stops).

A bus stop's (x, y) is the shelter's centre on the sidewalk's kerb side (clear of the
pedestrians' walking lines), its yaw along the road, ``side`` +1 when the road is to the
right of that direction (-1: left); a bench's yaw is the way one sitting on it looks.

``fences`` are straight runs on the sidewalk along the kerb, open at the crosswalks,
driveways and street lights; the source builds their mesh (the roads layer) and
their collision footprints (the LiDAR sees them).

``poles`` are utility poles (電柱) along the local streets, ``wires`` the spans between
them (indices into ``poles``).

``yaw`` of a signal head: the direction its lamps face; of a light: its arm's.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List

import numpy as np
import shapely
from shapely.ops import unary_union

from doraware.worlds.plugins.town.layout import KERB_HEIGHT, Layout
from doraware.worlds.plugins.town.network import ARMS, CROSSWALK, OPPOSITE, Network, axis_of

TRUNK = 0.4               # [m] collision footprint of a tree trunk
POLE = 0.3                # [m] of a pole
POLE_SPACING = 30.0       # [m] utility poles
LINED_LOCAL = 0.35        # share of the local streets with street trees
SIGNAL_HEIGHT = 5.2       # [m] vehicle signal heads (bottom of the head above the road)
PED_SIGNAL_HEIGHT = 2.4   # [m]
FENCE_OFFSET = 0.45       # [m] guard fence from the carriageway edge (behind the kerb stone)
FENCE_MIN = 4.0           # [m] shorter runs are left out
FENCE_HEIGHT = 0.8        # [m] above the sidewalk
STOP_KERB = 1.2           # [m] a bus stop shelter's centre from the carriageway edge (1.3 m deep)
STOP_CLEAR = 5.0          # [m] trees, lights and fences keep this far from a bus stop
BOLLARD_OUT = 0.5         # [m] a bollard stands this far beside a crosswalk's edge,
BOLLARD_IN = 0.45         # [m] this far in from the kerb,
BOLLARD_CLEAR = 1.0       # [m] and this far from other furniture (and bollards)
SHELTER = (3.2, 1.3, 2.4) # [m] length along the road, depth, roof height
BENCH = (1.6, 0.45)       # [m] length, depth
HYDRANT_SPACING = 60.0    # [m] fire hydrants along a street
HYDRANT_KERB = 0.6        # [m] a hydrant from the carriageway edge
HEDGE_GAP = 1.0           # [m] a hedge between street trees ends this far from each trunk
HEDGE = (0.7, 0.65)       # [m] width, height above the sidewalk


SIGN_KERB = 0.45          # [m] a road sign's post from the carriageway edge (as the street lights)
SIGN_AFTER = 20.0         # [m] a speed limit sign this far past the junction it leaves (its stop line)
SIGN_TOP = 2.6            # [m] a road sign's top above the sidewalk
SIGN_CLEAR = 1.0          # [m] road signs keep this far from the other posts and trunks


def _road_signs(net: Network, keep_clear: shapely.Geometry, posts: List[list]) -> List[list]:
    """Road signs on posts at the kerb on the drive side, facing the traffic they are for:
    [x, y, yaw, kind] (yaw: the way the sign's face looks). A speed limit sign (``speed_<km/h>``)
    on every road leaving a junction, ``SIGN_AFTER`` past its stop line, a crosswalk sign
    (``crosswalk``, 横断歩道) before every crosswalk on the approach and a roundabout sign
    (``roundabout``, 環状の交差点) on the approaches of the roundabouts; nudged along the kerb
    clear of the other posts, trunks, driveways and bus stops."""
    side = 1.0 if net.params.drive_side == "left" else -1.0
    roads = {r.id: r for r in net.roads}
    taken = shapely.union_all([shapely.Point(p[0], p[1]).buffer(SIGN_CLEAR) for p in posts]) if posts \
        else shapely.Polygon()
    out: List[list] = []

    def place(c, d, kerb, s, face, kind, along, clear) -> None:
        for nudge in (0.0, along * 2.0, along * 4.0, along * 6.0):
            p = c + d * (s + nudge) + kerb
            pt = shapely.Point(p)
            if taken.contains(pt) or (clear and keep_clear.contains(pt)):
                continue
            out.append([round(float(p[0]), 3), round(float(p[1]), 3), round(math.atan2(face[1], face[0]), 4), kind])
            return
    for jn in net.junctions:
        c = np.array([jn.x, jn.y])
        for arm, rid in sorted(jn.arms.items()):
            r = roads[rid]
            d = np.array(ARMS[arm])                              # out of the junction along the road
            length = math.dist(c, (net.junctions[r.b if r.a == jn.id else r.a].x,
                                   net.junctions[r.b if r.a == jn.id else r.a].y))
            off = r.half_width + SIGN_KERB
            inbound = side * np.array([d[1], -d[0]])            # the approach's drive side
            outbound = -inbound                                 # leaving: the other kerb
            cw0, cw1, stop = jn.mouth[arm]
            if jn.signalised and stop + 2.0 < length / 2:          # before the crosswalk, for the approach
                place(c, d, inbound * off, cw1 + 1.6, d, "crosswalk", 1.0, False)
            if jn.roundabout:
                place(c, d, inbound * off, cw0 + 8.0, d, "roundabout", 1.0, True)
            if stop + SIGN_AFTER < length / 2:                       # leaving it: the road's limit
                kmh = int(round(r.cls.speed_limit * 3.6 / 10.0)) * 10
                place(c, d, outbound * off, stop + SIGN_AFTER, -d, f"speed_{kmh}", 1.0, True)
    return out


GUIDE_TOP = 7.0           # [m] its post's top above the sidewalk (the board's bottom 5 m over the road)
GUIDE_BEFORE = 25.0       # [m] an arterial's guide sign this far before the junction's stop line
GUIDE_PLACES = {"n": "北町 Kitamachi", "s": "南町 Minamimachi", "e": "東町 Higashimachi", "w": "西町 Nishimachi"}


def _guide_signs(net: Network, keep_clear: shapely.Geometry, posts: List[list]) -> List[list]:
    """Overhead guide signs (案内標識) on the arterials' approaches to the signalised junctions:
    a post at the drive-side kerb, its arm over the approach's lanes and a blue board facing the
    traffic with the places each way: [x, y, yaw, arm, left, straight, right] (the post; yaw the
    way the board's face looks; arm [m] from the post to the board's middle, positive to the left
    of yaw; a place "" where the junction has no exit that way)."""
    side = 1.0 if net.params.drive_side == "left" else -1.0
    roads = {r.id: r for r in net.roads}
    taken = shapely.union_all([shapely.Point(p[0], p[1]).buffer(SIGN_CLEAR) for p in posts]) if posts \
        else shapely.Polygon()
    by_dir = {v: k for k, v in ARMS.items()}
    out: List[list] = []
    for jn in net.junctions:
        if not jn.signalised:
            continue
        c = np.array([jn.x, jn.y])
        for arm, rid in sorted(jn.arms.items()):
            r = roads[rid]
            other = net.junctions[r.b if r.a == jn.id else r.a]
            if not r.arterial or jn.mouth[arm][2] + GUIDE_BEFORE > math.dist(c, (other.x, other.y)) / 2:
                continue
            d = np.array(ARMS[arm])
            h = -d                                                   # the approach's travel direction
            kerb = side * np.array([d[1], -d[0]])
            names = []
            for turn in (np.array([-h[1], h[0]]) * side, h, np.array([h[1], -h[0]]) * side):   # near, ahead, far
                exit_arm = by_dir.get((float(turn[0]), float(turn[1])))
                names.append(GUIDE_PLACES[exit_arm] if exit_arm in jn.arms else "")
            if side < 0:
                names = names[::-1]                                  # (left, straight, right as seen)
            span = r.cls.lanes * r.cls.lane_width
            for back in (0.0, 3.0, 6.0, 9.0):
                p = c + d * (jn.mouth[arm][2] + GUIDE_BEFORE + back) + kerb * (r.half_width + SIGN_KERB)
                pt = shapely.Point(p)
                if taken.contains(pt) or keep_clear.contains(pt):
                    continue
                out.append([round(float(p[0]), 3), round(float(p[1]), 3), round(math.atan2(d[1], d[0]), 4),
                            round(side * (SIGN_KERB + span / 2), 3)] + names)
                break
    return out


PARK_PATH = 2.4          # [m] the park's footpaths' width
PARK_PLAZA = 7.0         # [m] the radius of the round plaza in its middle


SHRINE = (3.2, 5.0, 6.5)  # [m] a shrine's torii: between its pillars; the hall behind it; its ground's radius


def _shrines(layout: Layout) -> List[list]:
    """A small shrine (神社) in each park: a torii in the quarter between two of its paths,
    facing the plaza, the hall SHRINE[1] behind it: [x, y, yaw] (the torii; yaw: the way it
    faces, towards the plaza)."""
    out = []
    for b in layout.blocks:
        if b.kind != "park":
            continue
        c = b.lot.centroid
        x0, y0, x1, y1 = b.lot.bounds
        corner = np.array([x1, y1])                           # (the north-east quarter)
        p = np.array([c.x, c.y]) + (corner - np.array([c.x, c.y])) * 0.42
        d = np.array([c.x, c.y]) - p
        yaw = math.atan2(d[1], d[0])
        out.append([round(float(p[0]), 3), round(float(p[1]), 3), round(yaw, 4)])
    return out


def park_paths(lot: shapely.Polygon) -> shapely.Polygon:
    """A park's footpaths (gravel, display only): from the middle of each side of its lot to
    a round plaza in the middle, and the plaza."""
    c = lot.centroid
    ring = np.asarray(lot.exterior.coords)
    paths = [shapely.Point(c.x, c.y).buffer(PARK_PLAZA, quad_segs=8)]
    for a, b in zip(ring[:-1], ring[1:]):
        if np.hypot(*(b - a)) < 20.0:
            continue                                      # (a corner's short side)
        m = (a + b) / 2.0
        paths.append(shapely.LineString([(m[0], m[1]), (c.x, c.y)]).buffer(PARK_PATH / 2.0, cap_style="flat"))
    return unary_union(paths).intersection(lot)


def plan_furniture(net: Network, layout: Layout, seed: int) -> Dict[str, list]:
    rng = random.Random(seed * 9973)
    side = 1.0 if net.params.drive_side == "left" else -1.0
    trees: List[list] = []
    lights: List[list] = []
    poles: List[list] = []
    wires: List[list] = []
    hedges: List[list] = []
    keep_clear = shapely.union_all([layout.driveways.buffer(2.0)] + [
        shapely.Polygon(cw.polygon).buffer(3.0) for cw in net.crosswalks])
    bus_stops = _bus_stops(net)
    if bus_stops:      # no trees, lights or fences at a stop (only the arterials': no random draws change)
        keep_clear = shapely.union_all([keep_clear] + [shapely.Point(b[0], b[1]).buffer(STOP_CLEAR)
                                                       for b in bus_stops])
    kinds = {}
    for r in net.roads:
        ja, jb = net.junctions[r.a], net.junctions[r.b]
        arm_a, arm_b = ("e", "w") if r.axis == "x" else ("n", "s")
        d = np.array(ARMS[arm_a])
        nl = np.array([-d[1], d[0]])
        ca = np.array([ja.x, ja.y])
        s0 = ja.mouth[arm_a][1] + (3.0 if ja.signalised else 2.0)
        s1 = math.dist((ja.x, ja.y), (jb.x, jb.y)) - jb.mouth[arm_b][1] - (3.0 if jb.signalised else 2.0)
        hw, sw = r.half_width, r.cls.sidewalk
        kind = kinds.setdefault((r.axis, r.arterial, round(ja.x if r.axis == "y" else ja.y)),
                                "ginkgo" if r.arterial else rng.choice(["zelkova", "zelkova", "cherry"]))
        spacing = 9.0 if r.arterial else 12.0
        lined = r.arterial or rng.random() < LINED_LOCAL       # most local streets have no trees
        scale = (0.85, 1.15) if r.arterial else (0.6, 0.8)
        for sgn in (1.0, -1.0):
            n = int((s1 - s0) // spacing)
            first = s0 + (s1 - s0 - n * spacing) / 2.0
            prev = None
            for k in range(n + 1 if lined else 0):
                s = first + k * spacing
                p = ca + d * s + nl * sgn * (hw + min(1.0, sw / 2.0))
                if keep_clear.contains(shapely.Point(p)) or (not r.arterial and rng.random() < 0.25):
                    prev = None
                    continue
                trees.append([float(p[0]), float(p[1]), kind, round(rng.uniform(*scale), 3),
                              round(rng.uniform(-math.pi, math.pi), 3)])
                if r.arterial and prev is not None:          # a hedge between neighbouring street trees
                    a, b = prev + d * HEDGE_GAP, p - d * HEDGE_GAP
                    if not keep_clear.intersects(shapely.LineString([a, b])):
                        hedges.append([round(float(a[0]), 3), round(float(a[1]), 3),
                                       round(float(b[0]), 3), round(float(b[1]), 3)])
                prev = p
            lspacing = 27.0
            if r.arterial or sgn > 0:
                n = int((s1 - s0) // lspacing)
                first = s0 + (s1 - s0 - n * lspacing) / 2.0 + spacing / 2.0
                for k in range(n):
                    s = first + k * lspacing
                    p = ca + d * s + nl * sgn * (hw + 0.45)
                    if keep_clear.contains(shapely.Point(p)):
                        continue
                    yaw = math.atan2(-sgn * nl[1], -sgn * nl[0])
                    lights.append([float(p[0]), float(p[1]), round(yaw, 4), 1 if r.arterial else 0])
            if not r.arterial and sgn < 0:                # utility poles and their wires on local streets
                n = int((s1 - s0) // POLE_SPACING)
                first = s0 + (s1 - s0 - n * POLE_SPACING) / 2.0
                prev = -1
                for k in range(n + 1):
                    p = ca + d * (first + k * POLE_SPACING) + nl * sgn * (hw + 0.35)
                    if keep_clear.contains(shapely.Point(p)):
                        prev = -1
                        continue
                    poles.append([float(p[0]), float(p[1]), round(math.atan2(d[1], d[0]), 4)])
                    if prev >= 0:
                        wires.append([prev, len(poles) - 1])
                    prev = len(poles) - 1
    for isl in layout.islands:                          # a tree in the middle of each roundabout
        c = isl.centroid
        trees.append([round(c.x, 3), round(c.y, 3), "zelkova", 1.2, 0.0])
    hydrants = _hydrants(net, keep_clear, trees, lights)
    fences = _fences(net, keep_clear, lights)
    signals = _signals(net, side)
    bollards = _bollards(net, layout, trees + lights + hydrants + [s["pole"] for s in signals], bus_stops)
    benches, bins = _park_benches(layout)
    post_boxes = _post_boxes(net, keep_clear, trees + lights + hydrants + poles + bollards
                             + [s["pole"] for s in signals])
    guide_signs = _guide_signs(net, keep_clear, trees + lights + hydrants + poles + bollards
                               + [s["pole"] for s in signals])
    road_signs = _road_signs(net, keep_clear, trees + lights + hydrants + poles + bollards
                             + [s["pole"] for s in signals])
    shrines = _shrines(layout)
    for b in layout.blocks:                                  # the park: scattered trees
        if b.kind != "park":
            continue
        area = b.lot.buffer(-3.0).difference(park_paths(b.lot).buffer(2.0))     # (not on its paths)
        for x, y, yaw in shrines:                            # (nor on its shrine's ground)
            area = area.difference(shapely.Point(x - math.cos(yaw) * SHRINE[1] / 2,
                                                 y - math.sin(yaw) * SHRINE[1] / 2).buffer(SHRINE[2]))
        x0, y0, x1, y1 = area.bounds
        placed: List[np.ndarray] = []
        for _ in range(600):
            p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            if not area.contains(shapely.Point(p)) or any(np.linalg.norm(p - q) < 7.0 for q in placed):
                continue
            placed.append(p)
            trees.append([float(p[0]), float(p[1]), rng.choice(["zelkova", "cherry", "pine"]),
                          round(rng.uniform(0.8, 1.3), 3), round(rng.uniform(-math.pi, math.pi), 3), 1])
    return {"frame": "map", "trees": trees, "lights": lights, "signals": signals, "poles": poles,
            "wires": wires, "fences": fences, "bus_stops": bus_stops, "benches": benches, "bins": bins,
            "hedges": hedges, "hydrants": hydrants, "bollards": bollards, "road_signs": road_signs,
            "guide_signs": guide_signs, "post_boxes": post_boxes,
            "shrines": shrines}


def _bollards(net: Network, layout: Layout, taken: List[list], bus_stops: List[list]) -> List[list]:
    """Bollards (車止め) on the sidewalk at both ends of every crosswalk, one each side of it
    (BOLLARD_OUT beside its edge, BOLLARD_IN in from the kerb), where nothing else stands
    within BOLLARD_CLEAR: [x, y]."""
    others = [np.array(t[:2], float) for t in taken] + [np.array(b[:2], float) for b in bus_stops]
    out: List[np.ndarray] = []
    for cw in net.crosswalks:
        a, b = np.asarray(cw.points[0], float), np.asarray(cw.points[1], float)
        c = (b - a) / np.linalg.norm(b - a)
        side = np.array([-c[1], c[0]])
        for end, inward in ((a, -c), (b, c)):
            for sgn in (1.0, -1.0):
                p = end + inward * BOLLARD_IN + side * sgn * (cw.width / 2.0 + BOLLARD_OUT)
                if layout.carriageway.buffer(0.2).contains(shapely.Point(p)) or \
                        any(np.linalg.norm(p - q) < BOLLARD_CLEAR for q in others + out):
                    continue
                out.append(p)
    return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in out]


POST_BOX = (0.5, 0.42, 1.35)   # [m] a post box (郵便ポスト): width, depth, height
POST_BOX_SPACING = 160.0       # [m] about this far apart along the streets (one side)


def _post_boxes(net: Network, keep_clear: shapely.Geometry, posts: List[list]) -> List[list]:
    """Red post boxes (郵便ポスト) at the kerb, about every POST_BOX_SPACING along a third of the
    streets on the side the hydrants are not on, clear of crosswalks, driveways, bus stops and the other posts
    and trunks: [x, y, yaw] (its slot facing the sidewalk)."""
    taken = shapely.union_all([shapely.Point(p[0], p[1]).buffer(1.2) for p in posts]) if posts \
        else shapely.Polygon()
    out: List[list] = []
    for r in net.roads:
        ja, jb = net.junctions[r.a], net.junctions[r.b]
        arm_a, arm_b = ("e", "w") if r.axis == "x" else ("n", "s")
        d = np.array(ARMS[arm_a])
        nl = np.array([-d[1], d[0]])
        ca = np.array([ja.x, ja.y])
        s0 = ja.mouth[arm_a][1] + 6.0
        s1 = math.dist((ja.x, ja.y), (jb.x, jb.y)) - jb.mouth[arm_b][1] - 6.0
        if r.id % 3:
            continue                                         # (on a third of the streets)
        sgn = -1.0 if r.id % 2 else 1.0                       # (the hydrants' other side)
        for k in range(int((s1 - s0) // POST_BOX_SPACING) + 1):
            for nudge in (0.0, 3.0, -3.0, 6.0, -6.0):
                s = s0 + min((k + 0.3) * POST_BOX_SPACING, (s1 - s0) * 0.3) + nudge
                if not s0 <= s <= s1:
                    continue
                p = ca + d * s + nl * sgn * (r.half_width + HYDRANT_KERB + 0.1)
                if keep_clear.contains(shapely.Point(p)) or taken.contains(shapely.Point(p)):
                    continue
                yaw = math.atan2(sgn * nl[1], sgn * nl[0])        # its front to the sidewalk
                out.append([round(float(p[0]), 3), round(float(p[1]), 3), round(yaw, 4)])
                break
    return out


def _hydrants(net: Network, keep_clear: shapely.Geometry, trees: List[list], lights: List[list]) -> List[list]:
    """A fire hydrant (消火栓) at the kerb about every HYDRANT_SPACING along one side of every
    street, clear of crosswalks, driveways, bus stops, trees and lights: [x, y, yaw] (it
    faces the road)."""
    taken = shapely.union_all([shapely.Point(t[0], t[1]).buffer(1.5) for t in trees + lights]) \
        if trees or lights else shapely.Polygon()
    out: List[list] = []
    for r in net.roads:
        ja, jb = net.junctions[r.a], net.junctions[r.b]
        arm_a, arm_b = ("e", "w") if r.axis == "x" else ("n", "s")
        d = np.array(ARMS[arm_a])
        nl = np.array([-d[1], d[0]])
        ca = np.array([ja.x, ja.y])
        s0 = ja.mouth[arm_a][1] + 6.0
        s1 = math.dist((ja.x, ja.y), (jb.x, jb.y)) - jb.mouth[arm_b][1] - 6.0
        sgn = 1.0 if r.id % 2 else -1.0
        for k in range(int((s1 - s0) // HYDRANT_SPACING) + 1):
            for nudge in (0.0, 4.0, -4.0, 8.0):
                s = s0 + (k + 0.5) * HYDRANT_SPACING + nudge
                if not s0 <= s <= s1:
                    continue
                p = ca + d * s + nl * sgn * (r.half_width + HYDRANT_KERB)
                if keep_clear.contains(shapely.Point(p)) or taken.contains(shapely.Point(p)):
                    continue
                yaw = math.atan2(-sgn * nl[1], -sgn * nl[0])
                out.append([round(float(p[0]), 3), round(float(p[1]), 3), round(yaw, 4)])
                break
    return out


def _bus_stops(net: Network) -> List[list]:
    """A stop on both sides of every other arterial street (staggered by 16 m about its
    middle), the shelter on the kerb side of the sidewalk."""
    out: List[list] = []
    arterials = [r for r in net.roads if r.arterial]
    for r in arterials[::2]:
        ja, jb = net.junctions[r.a], net.junctions[r.b]
        arm_a, arm_b = ("e", "w") if r.axis == "x" else ("n", "s")
        d = np.array(ARMS[arm_a])
        nl = np.array([-d[1], d[0]])
        ca = np.array([ja.x, ja.y])
        s0 = ja.mouth[arm_a][1] + CROSSWALK + STOP_CLEAR + 4.0
        s1 = math.dist((ja.x, ja.y), (jb.x, jb.y)) - jb.mouth[arm_b][1] - CROSSWALK - STOP_CLEAR - 4.0
        if s1 - s0 < 20.0 or r.cls.sidewalk < STOP_KERB + SHELTER[1] / 2 + 2.4:
            continue
        mid = (s0 + s1) / 2.0
        for sgn, shift in ((1.0, 8.0), (-1.0, -8.0)):
            p = ca + d * (mid + shift) + nl * sgn * (r.half_width + STOP_KERB)
            out.append([round(float(p[0]), 3), round(float(p[1]), 3), round(math.atan2(d[1], d[0]), 4), sgn])
    return out


def _park_benches(layout: Layout) -> tuple:
    """Benches every 18 m along the inside of the park's edge, facing into it, and a litter
    bin beside every other one."""
    benches: List[list] = []
    bins: List[list] = []
    for b in layout.blocks:
        if b.kind != "park":
            continue
        ring = shapely.geometry.polygon.orient(b.lot, 1.0).exterior
        inner = shapely.geometry.polygon.orient(b.lot.buffer(-1.2, join_style="mitre"), 1.0).exterior
        n = int(inner.length // 18.0)
        for k in range(n):
            q = inner.interpolate((k + 0.5) * 18.0)
            a = inner.interpolate((k + 0.5) * 18.0 - 0.5)
            c = inner.interpolate((k + 0.5) * 18.0 + 0.5)
            tx, ty = c.x - a.x, c.y - a.y
            if abs(tx) > 1e-6 and abs(ty) > 1e-6 or ring.distance(q) > 1.5:
                continue                                  # not on a straight edge (a corner)
            yaw = math.atan2(tx, -ty)                       # facing into the park (left of a ccw ring)
            benches.append([round(q.x, 3), round(q.y, 3), round(yaw, 4)])
            if k % 2 == 0:
                L = math.hypot(tx, ty)
                bins.append([round(q.x + tx / L * (BENCH[0] / 2 + 0.6), 3), round(q.y + ty / L * (BENCH[0] / 2 + 0.6), 3)])
    return benches, bins


def _fences(net: Network, keep_clear: shapely.Geometry, lights: List[list]) -> List[list]:
    """Guard fence runs along both kerbs of the arterials, between the junction mouths,
    open at the crosswalks and driveways (``keep_clear``) and around the street lights
    (which stand at the kerb)."""
    gaps = shapely.union_all([keep_clear] + [shapely.Point(lt[0], lt[1]).buffer(0.7) for lt in lights])
    out: List[list] = []
    for r in net.roads:
        if not r.arterial:
            continue
        ja, jb = net.junctions[r.a], net.junctions[r.b]
        arm_a, arm_b = ("e", "w") if r.axis == "x" else ("n", "s")
        d = np.array(ARMS[arm_a])
        nl = np.array([-d[1], d[0]])
        ca = np.array([ja.x, ja.y])
        s0 = ja.mouth[arm_a][1]
        s1 = math.dist((ja.x, ja.y), (jb.x, jb.y)) - jb.mouth[arm_b][1]
        for sgn in (1.0, -1.0):
            off = nl * sgn * (r.half_width + FENCE_OFFSET)
            run = shapely.LineString([ca + d * s0 + off, ca + d * s1 + off]).difference(gaps)
            for g in getattr(run, "geoms", [run]):
                if g.geom_type == "LineString" and g.length >= FENCE_MIN:
                    (x0, y0), (x1, y1) = g.coords[0], g.coords[-1]
                    out.append([round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)])
    return out


def _signals(net: Network, side: float) -> List[dict]:
    out = []
    for jn in net.junctions:
        if not jn.signalised:
            continue
        c = np.array([jn.x, jn.y])
        for arm_in, rid in sorted(jn.arms.items()):
            r = net.roads[rid]
            h = -np.array(ARMS[arm_in])                       # travel direction of this approach
            nl = np.array([-h[1], h[0]]) * side               # towards the drive side
            far = OPPOSITE[arm_in]
            if far in jn.arms:
                dist = jn.mouth[far][0] - 0.5
            else:
                dist = max(net.roads[q].half_width for a, q in jn.arms.items() if axis_of(a) != axis_of(arm_in)) + 2.5
            lat = r.cls.centre / 2 + r.cls.lanes * r.cls.lane_width / 2
            head = c + h * dist + nl * lat
            pole = c + h * dist + nl * (r.half_width + r.cls.sidewalk * 0.3 + 0.4)
            out.append({"group": f"J{jn.id}{axis_of(arm_in)}", "kind": "vehicle", "x": round(float(head[0]), 3),
                        "y": round(float(head[1]), 3), "z": SIGNAL_HEIGHT,
                        "yaw": round(math.atan2(-h[1], -h[0]), 4),
                        "pole": [round(float(pole[0]), 3), round(float(pole[1]), 3)]})
    for cw in net.crosswalks:
        along = np.array(ARMS[cw.arm])
        for end in (0, 1):
            a, b = cw.points[end], cw.points[1 - end]
            out_dir = (a - b) / np.linalg.norm(a - b)
            pole = a + out_dir * 0.6 + along * (CROSSWALK / 2 + 0.5)
            out.append({"group": cw.group, "kind": "pedestrian", "x": round(float(pole[0]), 3),
                        "y": round(float(pole[1]), 3), "z": PED_SIGNAL_HEIGHT,
                        "yaw": round(math.atan2(-out_dir[1], -out_dir[0]), 4),
                        "pole": [round(float(pole[0]), 3), round(float(pole[1]), 3)]})
    return out


def furniture_footprints(f: Dict[str, list]) -> List[dict]:
    """Collision footprints (map frame, ``collision.json`` polygons) of trunks and poles."""
    out = []

    def square(x, y, size, kind, k):
        h = size / 2
        out.append({"id": f"{kind}_{k}", "kind": kind, "points": [[x - h, y - h], [x + h, y - h], [x + h, y + h],
                                                                   [x - h, y + h]], "base": 0.0, "top": 3.0})
    for k, t in enumerate(f["trees"]):
        square(t[0], t[1], TRUNK, "tree", k)
    for k, lt in enumerate(f["lights"]):
        square(lt[0], lt[1], POLE, "light", k)
    poles = {tuple(s["pole"]) for s in f["signals"]}
    for k, (x, y) in enumerate(sorted(poles)):
        square(x, y, POLE + 0.05, "signal", k)
    for k, pl in enumerate(f.get("poles", [])):
        square(pl[0], pl[1], 0.35, "utility_pole", k)
    for k, (x0, y0, x1, y1) in enumerate(f.get("fences", [])):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * 0.03
        out.append({"id": f"fence_{k}", "kind": "fence", "points": [list(a - n), list(b - n), list(b + n), list(a + n)],
                    "base": 0.0, "top": KERB_HEIGHT + FENCE_HEIGHT})
    for k, (x, y, yaw, side) in enumerate(f.get("bus_stops", [])):
        for j, (c, yw, ln, wd, top) in enumerate(_stop_parts(x, y, yaw, side, solid=True)):
            out.append({"id": f"bus_stop_{k}_{j}", "kind": "bus_stop", "points": _rect(c, yw, ln, wd),
                        "base": 0.0, "top": KERB_HEIGHT + top})
    for k, (x, y, yaw) in enumerate(f.get("benches", [])):
        out.append({"id": f"bench_{k}", "kind": "bench", "points": _rect((x, y), yaw + math.pi / 2, BENCH[0], BENCH[1]),
                    "base": 0.0, "top": KERB_HEIGHT + 0.85})
    for k, (x, y) in enumerate(f.get("bins", [])):
        square(x, y, 0.45, "bin", k)
        out[-1]["top"] = KERB_HEIGHT + 0.9
    for k, h in enumerate(f.get("hydrants", [])):
        square(h[0], h[1], 0.3, "hydrant", k)
        out[-1]["top"] = KERB_HEIGHT + 0.8
    for k, (x0, y0, x1, y1) in enumerate(f.get("house_walls", [])):     # block walls in front of houses
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        out.append({"id": f"house_wall_{k}", "kind": "house_wall",
                    "points": _rect(c, math.atan2(y1 - y0, x1 - x0), math.hypot(x1 - x0, y1 - y0), 0.12),
                    "base": 0.0, "top": KERB_HEIGHT + 1.1})
    for k, (x, y, yaw) in enumerate(f.get("shrines", [])):      # the torii's pillars and the hall
        u, n = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        for j, side in enumerate((-1.0, 1.0)):
            q = np.array([x, y]) + n * side * SHRINE[0] / 2
            square(float(q[0]), float(q[1]), 0.35, "torii", 2 * k + j)
            out[-1]["top"] = KERB_HEIGHT + 3.4
        h = np.array([x, y]) - u * SHRINE[1]
        out.append({"id": f"shrine_{k}", "kind": "shrine", "points": _rect(h, yaw, 2.4, 2.0),
                    "base": 0.0, "top": KERB_HEIGHT + 2.6})
    for k, (x, y, yaw) in enumerate(f.get("post_boxes", [])):
        out.append({"id": f"post_box_{k}", "kind": "post_box", "points": _rect((x, y), yaw + math.pi / 2, POST_BOX[0],
                                                                            POST_BOX[1]),
                    "base": 0.0, "top": KERB_HEIGHT + POST_BOX[2]})
    for k, g in enumerate(f.get("guide_signs", [])):
        square(g[0], g[1], 0.3, "guide_sign", k)
        out[-1]["top"] = KERB_HEIGHT + GUIDE_TOP
    for k, rs in enumerate(f.get("road_signs", [])):
        square(rs[0], rs[1], 0.12, "road_sign", k)
        out[-1]["top"] = KERB_HEIGHT + SIGN_TOP
    for k, b in enumerate(f.get("bollards", [])):
        square(b[0], b[1], 0.12, "bollard", k)
        out[-1]["top"] = KERB_HEIGHT + 0.84
    for k, (x0, y0, x1, y1) in enumerate(f.get("hedges", [])):
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        out.append({"id": f"hedge_{k}", "kind": "hedge",
                    "points": _rect(c, math.atan2(y1 - y0, x1 - x0), math.hypot(x1 - x0, y1 - y0), HEDGE[0]),
                    "base": 0.0, "top": KERB_HEIGHT + HEDGE[1]})
    return out


def _rect(c, yaw: float, length: float, width: float) -> List[list]:
    u = np.array([math.cos(yaw), math.sin(yaw)]) * length / 2
    v = np.array([-math.sin(yaw), math.cos(yaw)]) * width / 2
    c = np.asarray(c, float)
    return [list(c - u - v), list(c + u - v), list(c + u + v), list(c - u + v)]


def _stop_parts(x: float, y: float, yaw: float, side: float, solid: bool = False) -> List[tuple]:
    """A bus stop's parts: (centre, yaw, length, width, top above the sidewalk[, bottom,
    material]); ``solid``: only those that reach the ground (the collision footprints)."""
    L, D, H = SHELTER
    u = np.array([math.cos(yaw), math.sin(yaw)])
    road = side * np.array([math.sin(yaw), -math.cos(yaw)])       # towards the carriageway
    c = np.array([x, y])
    back = c - road * (D / 2 - 0.03)
    parts = [(back, yaw, L, 0.06, H - 0.15, 0.1, "shelter_panel")]                  # back panel
    for e in (-1.0, 1.0):
        parts.append((c + u * e * (L / 2 - 0.05) + road * (D / 2 - 0.08), yaw, 0.08, 0.08, H, 0.0, "shelter_frame"))
        parts.append((back + u * e * (L / 2 - 0.05), yaw, 0.08, 0.08, H, 0.0, "shelter_frame"))
    pole = c + u * (L / 2 + 0.9) + road * (D / 2 + 0.1)
    parts.append((pole, yaw, 0.07, 0.07, 2.65, 0.0, "shelter_frame"))
    if solid:
        return [p[:5] for p in parts]
    parts.append((c, yaw, L + 0.3, D + 0.25, H + 0.1, H, "shelter_frame"))                     # roof
    parts.append((back + road * 0.3, yaw, L - 0.8, 0.4, 0.47, 0.4, "bench_wood"))              # bench seat
    for e in (-1.0, 1.0):
        parts.append((back + road * 0.3 + u * e * (L / 2 - 0.6), yaw, 0.06, 0.35, 0.4, 0.0, "shelter_frame"))
    parts.append((pole + road * 0.0, yaw + math.pi / 2, 0.55, 0.04, 2.65, 2.1, "sign_busstop"))  # the stop's sign
    parts.append((pole - u * 0.06, yaw, 0.04, 0.4, 1.7, 1.1, "sign_timetable"))                 # timetable
    return parts


def furniture_meshes(f: Dict[str, list], mesh) -> None:
    """The guard fences, bus stops, benches and hedges (into a ``meshkit.Builder``)."""
    fence_meshes(f.get("fences", []), mesh)
    z = KERB_HEIGHT
    for x, y, yaw, side in f.get("bus_stops", []):
        for c, yw, ln, wd, top, bottom, mat in _stop_parts(x, y, yaw, side):
            mesh.box(mat, float(c[0]), float(c[1]), yw, ln, wd, z + bottom, z + top)
    for x, y, yaw in f.get("benches", []):
        look = np.array([math.cos(yaw), math.sin(yaw)])
        along = yaw + math.pi / 2
        c = np.array([x, y])
        mesh.box("bench_wood", x, y, along, BENCH[0], BENCH[1], z + 0.40, z + 0.46)
        b = c - look * (BENCH[1] / 2 - 0.03)
        mesh.box("bench_wood", float(b[0]), float(b[1]), along, BENCH[0], 0.05, z + 0.50, z + 0.85)
        for e in (-1.0, 1.0):
            leg = c + np.array([math.cos(along), math.sin(along)]) * e * (BENCH[0] / 2 - 0.12)
            mesh.box("bench_frame", float(leg[0]), float(leg[1]), along, 0.06, BENCH[1], z, z + 0.40)
    for x0, y0, x1, y1 in f.get("hedges", []):
        mesh.box("ground_hedge", (x0 + x1) / 2, (y0 + y1) / 2, math.atan2(y1 - y0, x1 - x0),
                 math.hypot(x1 - x0, y1 - y0), HEDGE[0], z, z + HEDGE[1])


def fence_meshes(fences: List[list], mesh) -> None:
    """Guard fences (into a ``meshkit.Builder``): posts at most 2 m apart, a top and a mid rail."""
    z = KERB_HEIGHT
    for x0, y0, x1, y1 in fences:
        a, b = np.array([x0, y0]), np.array([x1, y1])
        length = float(np.linalg.norm(b - a))
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        n = max(1, int(math.ceil(length / 2.0)))
        for k in range(n + 1):
            p = a + (b - a) * k / n
            mesh.box("fence", float(p[0]), float(p[1]), yaw, 0.06, 0.06, z, z + FENCE_HEIGHT)
        c = (a + b) / 2
        mesh.box("fence", float(c[0]), float(c[1]), yaw, length, 0.05, z + FENCE_HEIGHT - 0.06, z + FENCE_HEIGHT)
        mesh.box("fence", float(c[0]), float(c[1]), yaw, length, 0.04, z + 0.38, z + 0.43)
