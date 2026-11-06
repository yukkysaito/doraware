"""Street furniture of a ``town`` world (map frame): street trees, street lights,
vehicle and pedestrian signal heads with their poles, and the park's trees.
Written to ``furniture.json`` for the GUI, which builds and instances the models
(and lights the signal lamps from the simulated signal states); their trunks and
poles are collision footprints like the buildings'.

    {"frame": "map", "trees": [[x, y, kind, scale, yaw]], "lights": [[x, y, yaw]],
     "signals": [{"group", "kind": "vehicle" | "pedestrian", "x", "y", "z", "yaw", "pole": [x, y]}],
     "poles": [[x, y, yaw]], "wires": [[i, j], ...]}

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

from doraware.worlds.plugins.town.layout import Layout
from doraware.worlds.plugins.town.network import ARMS, CROSSWALK, OPPOSITE, Network, axis_of

TRUNK = 0.4               # [m] collision footprint of a tree trunk
POLE = 0.3                # [m] of a pole
POLE_SPACING = 30.0       # [m] utility poles
LINED_LOCAL = 0.35        # share of the local streets with street trees
SIGNAL_HEIGHT = 5.2       # [m] vehicle signal heads (bottom of the head above the road)
PED_SIGNAL_HEIGHT = 2.4   # [m]


def plan_furniture(net: Network, layout: Layout, seed: int) -> Dict[str, list]:
    rng = random.Random(seed * 9973)
    side = 1.0 if net.params.drive_side == "left" else -1.0
    trees: List[list] = []
    lights: List[list] = []
    poles: List[list] = []
    wires: List[list] = []
    keep_clear = shapely.union_all([layout.driveways.buffer(2.0)] + [
        shapely.Polygon(cw.polygon).buffer(3.0) for cw in net.crosswalks])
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
            for k in range(n + 1 if lined else 0):
                s = first + k * spacing
                p = ca + d * s + nl * sgn * (hw + min(1.0, sw / 2.0))
                if keep_clear.contains(shapely.Point(p)) or (not r.arterial and rng.random() < 0.25):
                    continue
                trees.append([float(p[0]), float(p[1]), kind, round(rng.uniform(*scale), 3),
                              round(rng.uniform(-math.pi, math.pi), 3)])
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
                    lights.append([float(p[0]), float(p[1]), round(yaw, 4)])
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
    for b in layout.blocks:                                  # the park: scattered trees
        if b.kind != "park":
            continue
        area = b.lot.buffer(-3.0)
        x0, y0, x1, y1 = area.bounds
        placed: List[np.ndarray] = []
        for _ in range(600):
            p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            if not area.contains(shapely.Point(p)) or any(np.linalg.norm(p - q) < 7.0 for q in placed):
                continue
            placed.append(p)
            trees.append([float(p[0]), float(p[1]), rng.choice(["zelkova", "cherry", "pine"]),
                          round(rng.uniform(0.8, 1.3), 3), round(rng.uniform(-math.pi, math.pi), 3)])
    return {"frame": "map", "trees": trees, "lights": lights, "signals": _signals(net, side), "poles": poles,
            "wires": wires}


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
    return out
