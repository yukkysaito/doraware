"""The town's surroundings, out of reach (beyond its bounds): what a camera sees past the outer
belt instead of an empty plain.

* **Outskirts**: a grid of streets and blocks (``REACH`` beyond the bounds) built up with
  mid-rise buildings (urban facades with windows) near the town and low houses farther out,
  a few taller ones among them; streets as carriageway, blocks paved.
* **Fields** beyond them up to the hills.
* **Hills**: two rings of ridges (``HILLS``), the far one higher (the fog makes them hazy).

Plain geometry, no details: none of it is reachable (no lanes, traffic or walkways). The
buildings within ``COLLIDE`` of the bounds are collision footprints, so a LiDAR on the
perimeter road sees what the cameras see.
"""
from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np
import shapely
from shapely.ops import unary_union

from doraware.worlds.plugins.town.buildings import BAY, HOUSES, URBAN, WINDOWS, _rows, facade_material
from doraware.worlds.plugins.town.meshkit import Builder, polygons

GAP = 12.0                # [m] a street right outside the bounds (its far edge)
REACH = 420.0             # [m] the built-up outskirts beyond the bounds
PITCH = (78.0, 62.0)      # [m] street grid (x, y)
STREET = 10.0             # [m]
COLLIDE = 160.0           # [m] buildings this near the bounds are collision footprints (LiDAR: 100 m)
HILLS = ((1250.0, 1450.0, (30.0, 110.0)), (1650.0, 1900.0, (90.0, 260.0)))   # inner, ridge radius, heights [m]
HILL_STEPS = 240


def outskirts(bounds: Tuple[float, float, float, float], seed: int, mesh: Builder, houses: Builder) -> List[dict]:
    """Build the surroundings: streets, ground and hills into ``mesh``, the buildings into
    ``houses``; returns the collision footprints (collision.json rows)."""
    rng = random.Random(seed * 40507 + 3)
    x0, x1, y0, y1 = bounds
    inner = shapely.box(x0 - GAP, y0 - GAP, x1 + GAP, y1 + GAP)
    outer = shapely.box(x0 - REACH, y0 - REACH, x1 + REACH, y1 + REACH)
    ring = outer.difference(shapely.box(x0, y0, x1, y1))
    lines = []
    for k in range(-40, 41):                      # the grid, aligned with the street round the bounds
        vx, vy = x0 - GAP / 2 + k * PITCH[0], y0 - GAP / 2 + k * PITCH[1]
        if x0 - REACH < vx < x1 + REACH:
            lines.append(shapely.LineString([(vx, y0 - REACH), (vx, y1 + REACH)]))
        if y0 - REACH < vy < y1 + REACH:
            lines.append(shapely.LineString([(x0 - REACH, vy), (x1 + REACH, vy)]))
    streets = unary_union([ln.buffer(STREET / 2, cap_style="flat") for ln in lines] +
                          [inner.difference(shapely.box(x0, y0, x1, y1))]).intersection(ring)
    blocks = [b for b in polygons(ring.difference(streets).difference(inner)) if b.area > 300.0]
    mesh.flat("road_carriageway", streets, 0.0)
    footprints: List[dict] = []
    town = shapely.box(x0, y0, x1, y1)
    for blk in blocks:
        mesh.flat("ground_paving", blk, 0.02)
        d = town.distance(blk)
        urban = d < 120.0 or rng.random() < 0.25
        depth, width = ((14.0, 20.0), (12.0, 26.0)) if urban else ((9.0, 12.0), (8.0, 12.0))
        placed: List[shapely.Polygon] = []
        for fp in _rows(blk, rng, depth, width, 1.5, 2.0):
            if urban:
                floors = rng.randint(3, 9) if rng.random() > 0.08 else rng.randint(12, 24)
                height = floors * 3.3
                wall, roof = facade_material(rng.choice(URBAN), rng.randrange(WINDOWS - 1)), "roof_flat"
            else:
                height = rng.choice([5.8, 6.0, 8.6])
                wall, roof = f"wall_{rng.choice(HOUSES)}", rng.choice(["roof_tile_roof", "roof_flat"])
            if any(fp.intersection(q).area > 0.5 for q in placed):
                continue                          # (rows along a small block's sides meet at its corners:
            placed.append(fp)                     # one building there, not two in each other, flickering)
            if urban:
                houses.prism(wall, roof, fp, 0.0, height, grid=BAY)
            else:
                houses.prism(wall, roof, fp, 0.0, height)
            if town.distance(fp) < COLLIDE:
                footprints.append({"id": f"outskirts_{len(footprints)}", "kind": "building",
                                   "points": [list(c) for c in fp.exterior.coords[:-1]], "base": 0.0, "top": height})
    fields = shapely.Point((x0 + x1) / 2, (y0 + y1) / 2).buffer(HILLS[0][0] + 20.0, 64).difference(outer)
    mesh.flat("ground_garden", fields, 0.0)
    for r0, r1, (lo, hi) in HILLS:
        _ridge(mesh, ((x0 + x1) / 2, (y0 + y1) / 2), r0, r1, lo, hi, rng)
    return footprints


def _ridge(mesh: Builder, c: Tuple[float, float], r0: float, r1: float, lo: float, hi: float,
           rng: random.Random) -> None:
    """A ring of hills: from the ground at r0 up to a ridge at r1 of smooth random heights, facing
    the centre (seen from the town only)."""
    n = HILL_STEPS
    phases = [rng.uniform(0, 2 * math.pi) for _ in range(4)]
    a = np.arange(n + 1) * 2 * math.pi / n
    h = sum(np.sin(a * f + p) / f for f, p in zip((2, 3, 7, 13), phases))
    h = lo + (hi - lo) * (h - h.min()) / max(h.max() - h.min(), 1e-6)
    ca, sa = np.cos(a), np.sin(a)
    base = np.column_stack([c[0] + r0 * ca, c[1] + r0 * sa, np.zeros(n + 1)])
    top = np.column_stack([c[0] + r1 * ca, c[1] + r1 * sa, h])
    pos = np.concatenate([base, top])
    tris = []
    for i in range(n):
        p0, p1, q0, q1 = i, i + 1, n + 1 + i, n + 2 + i
        tris += [[p0, q0, p1], [p1, q0, q1]]
    tris = np.array(tris)
    nrm = np.zeros_like(pos)
    for t in tris:                                   # (area-weighted vertex normals: smooth slopes)
        f = np.cross(pos[t[1]] - pos[t[0]], pos[t[2]] - pos[t[0]])
        nrm[t] += f
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    mesh.add("ground_hill", pos, tris, nrm, pos[:, :2] / 50.0)
