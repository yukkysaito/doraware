"""Road surfaces of a ``plateau`` world: the CityGML transportation objects' surface
polygons in the map frame, by display class, with their roads and, where the data has
heights (LOD3), their measured vertices."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import shapely
import shapely.geometry

from doraware.worlds.plugins.plateau.citygml import CityObject
from doraware.worlds.plugins.plateau.ground import plane_grade
from doraware.worlds.plugins.plateau.params import MapFrame
from doraware.worlds.plugins.plateau.style import road_surface

FACE_GRADE = 1.0     # a measured road polygon steeper than 45 degrees is a face (kerb, wall), not a surface


@dataclass
class RoadSurface:
    """One road surface polygon (map frame) of road ``owner`` (index into the roads)."""
    owner: int
    cls: str
    poly: shapely.Polygon
    gml_id: str
    ring: Optional[np.ndarray] = None     # measured: the surface's own vertices (map x, y, z on the datum)


def road_polygons(objs: List[CityObject], frame: MapFrame, road_lod: int, stats
                  ) -> Tuple[List[RoadSurface], List[CityObject], Dict[int, List[np.ndarray]]]:
    """Road surface polygons inside the extent, their roads, and per road (index)
    the measured surface vertices (map x, y, T.P. z) if the data has heights (LOD3).
    A road is placed as a whole (measured or at grade, ``elevation.RoadHeights``):
    per surface, the measured heights and the DEM disagree by more than a step in
    too many places (Shinjuku: thousands of surfaces) to tell decks apart."""
    roads: List[RoadSurface] = []
    owners: List[CityObject] = []
    raw: Dict[int, List[np.ndarray]] = {}
    for obj in objs:
        if obj.type != "road":
            continue
        lod = obj.best_lod(road_lod)
        if lod is None:
            continue
        mine, mine_raw, seen = [], [], set()
        for p in obj.lods[lod]:
            x, y = frame.proj.to_map(p.rings[0][:, 0], p.rings[0][:, 1])
            ext = np.stack([x, y], axis=1)
            if not frame.inside(ext):
                continue
            key = p.rings[0].tobytes()
            if key in seen:                               # the same surface listed again (LOD3 data)
                stats["duplicate_surfaces"] += 1
                continue
            seen.add(key)
            holes = [np.stack(frame.proj.to_map(r[:, 0], r[:, 1]), axis=1) for r in p.rings[1:]]
            poly = shapely.Polygon(ext, holes)
            if not poly.is_valid:
                poly = shapely.make_valid(poly)
            parts = [g for g in getattr(poly, "geoms", [poly]) if isinstance(g, shapely.Polygon) and g.area > 1e-3]
            if not parts:
                stats["skipped_polygons"] += 1
                continue
            cls = road_surface(p.kind, p.function)
            ring = None
            if lod >= 3 and np.any(p.rings[0][:, 2] != 0.0):
                ring = np.column_stack([ext, p.rings[0][:, 2]])
                if plane_grade(ring) > FACE_GRADE:        # a kerb or wall face of the data, not a surface
                    stats["measured_faces"] += 1
                    continue
                mine_raw.append(ring)
            mine += [(cls, shapely.geometry.polygon.orient(g, 1.0), ring) for g in parts]
        if not mine:
            continue
        owners.append(obj)
        if mine_raw:
            raw[len(owners) - 1] = mine_raw
        roads += [RoadSurface(len(owners) - 1, cls, g, obj.gml_id, ring) for cls, g, ring in mine]
    return roads, owners, raw
