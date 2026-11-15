"""Pedestrians in a city model without a lane graph (e.g. a PLATEAU world): a walkway network
built from the world's sidewalk surfaces (``surfaces.json``), each sidewalk a closed loop
``INSET`` inside its outline, at the height of the world's ground (``ground.bin``) plus the
raised sidewalk's ``KERB``. No vehicles (no lanes), no crosswalks (the data has none): the
people walk along the sidewalks and round their corners, stopping for the ego vehicle.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np

from doraware.simulation.traffic.network import TrafficNetwork, parse_network

INSET = 0.8              # [m] the walking line inside a sidewalk's outline
KERB = 0.15              # [m] a sidewalk above the ground (worlds/plugins/plateau/style.py ROAD)
MIN_LOOP = 12.0          # [m] shorter loops are left out
ISLAND = 0.7             # a sidewalk area with more of its edge than this along carriageways: an island
LANE_BODY = 1.2          # [m] half the corridor a lane's vehicles take (a car's half width and its swing)
ROAD_GAP = 0.8           # [m] the walking line keeps INSET + this from a carriageway (they walk beside it)
STEP = 1.0               # [m] the walking line's point spacing (heights per point)


class GroundHeight:
    """Heights of a world's ground (``ground.bin``: float32 triangles in the Godot frame) at map
    points: the highest triangle over each point (NaN where there is none)."""

    def __init__(self, path: Path, cell: float = 8.0):
        t = np.fromfile(path, dtype="<f4").reshape(-1, 3, 3).astype(np.float64)
        self.xy = np.stack([t[..., 0], -t[..., 2]], axis=-1)           # map x, y
        self.z = t[..., 1]
        self.cell = cell
        lo = self.xy.min(axis=1)
        hi = self.xy.max(axis=1)
        self.grid: dict = {}
        for k in range(len(t)):
            for i in range(int(lo[k, 0] // cell), int(hi[k, 0] // cell) + 1):
                for j in range(int(lo[k, 1] // cell), int(hi[k, 1] // cell) + 1):
                    self.grid.setdefault((i, j), []).append(k)

    def at(self, x: float, y: float) -> float:
        best = np.nan
        for k in self.grid.get((int(x // self.cell), int(y // self.cell)), []):
            a, b, c = self.xy[k]
            v0, v1, v2 = c - a, b - a, np.array([x, y]) - a
            d00, d01, d02 = v0 @ v0, v0 @ v1, v0 @ v2
            d11, d12 = v1 @ v1, v1 @ v2
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-12:
                continue
            u = (d11 * d02 - d01 * d12) / den
            v = (d00 * d12 - d01 * d02) / den
            if u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
                z = self.z[k, 0] + u * (self.z[k, 2] - self.z[k, 0]) + v * (self.z[k, 1] - self.z[k, 0])
                best = z if np.isnan(best) else max(best, z)
        return float(best)


def sidewalk_network(surfaces: Path, ground: Path, lanes=()) -> TrafficNetwork:
    """The walkway network of a world's sidewalks (no lanes, signals or crosswalks), off its
    carriageways and (``lanes``: the lane graph's centre lines, arrays of points) off where its
    vehicles drive (an estimated lane graph crosses areas the data has as sidewalks where its
    carriageways do not meet)."""
    import shapely
    from shapely.geometry import Polygon
    allp = json.loads(Path(surfaces).read_text(encoding="utf-8"))["polygons"]
    polys = [p for p in allp if p["class"] == "sidewalk"]
    drive = []                                          # the carriageways: no walking there (where the data's
    for p in allp:                                      # sidewalk and carriageway areas overlap)
        if p["class"] in ("carriageway", "parking"):
            try:
                drive.append(Polygon(p["points"], p.get("holes") or []).buffer(0))
            except (ValueError, shapely.errors.GEOSException):
                continue
    tree = shapely.STRtree(drive)
    ways = [shapely.LineString(p).buffer(LANE_BODY, cap_style="flat") for p in lanes if len(p) >= 2]
    way_tree = shapely.STRtree(ways) if ways else None
    gh = GroundHeight(ground)
    nodes: List[List[float]] = []
    edges = []
    for p in polys:
        try:
            g = Polygon(p["points"], p.get("holes") or []).buffer(0)
            hits = [drive[int(k)] for k in tree.query(g.buffer(0.5), predicate="intersects")]
            if hits:
                road = shapely.unary_union(hits)
                if g.exterior.intersection(road.buffer(0.5)).length > ISLAND * g.exterior.length:
                    continue                                 # a traffic island: nobody walks round it
                g = g.difference(road.buffer(ROAD_GAP))      # (people keep off the kerb)
            if way_tree is not None:
                near = [ways[int(k)] for k in way_tree.query(g.buffer(ROAD_GAP), predicate="intersects")]
                if near:
                    g = g.difference(shapely.unary_union(near).buffer(ROAD_GAP))
            g = g.buffer(-INSET)
        except (ValueError, shapely.errors.GEOSException):
            continue
        for part in getattr(g, "geoms", [g]):
            if part.is_empty or part.exterior.length < MIN_LOOP:
                continue
            ring = part.exterior.simplify(0.2)
            n = max(int(ring.length / STEP), 8)
            pts = np.array([ring.interpolate(i / n, normalized=True).coords[0] for i in range(n + 1)])
            zs = np.array([gh.at(x, y) for x, y in pts])
            if np.isnan(zs).all():
                continue                                     # off the ground
            zs = np.where(np.isnan(zs), np.nanmedian(zs), zs) + KERB
            k = len(nodes)
            nodes.append([float(pts[0, 0]), float(pts[0, 1])])
            edges.append({"a": k, "b": k, "kind": "sidewalk", "points": pts.round(3).tolist(),
                          "z": zs.round(3).tolist(), "weight": 1.0})
    return parse_network({"format": 1, "frame": "map", "lanes": [], "walkways": {"nodes": nodes, "edges": edges}})
