"""Checks of a prepared world against its definition (no simulator needed).

* every spawn point's vehicle footprint lies on drivable surfaces
  (``carriageway``, ``parking``) and keeps ``SPAWN_CLEARANCE`` from building
  walls, so a drive never starts on a sidewalk or inside a building. Run by
  ``doraware world prepare`` (default vehicle) and again by the city scenario
  source with the run's vehicle, so edited spawn points are checked too.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import shapely
from shapely.ops import unary_union

from doraware.interfaces import VehicleParameters
from doraware.worlds.manifest import WorldManifest

DRIVABLE = ("carriageway", "parking")
SPAWN_CLEARANCE = 0.5     # [m] minimum distance of the vehicle footprint from a building wall


def vehicle_footprint(x: float, y: float, yaw: float, vp: VehicleParameters) -> shapely.Polygon:
    """Footprint of a vehicle whose base_link (rear axle centre) is at (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for px, py in ((-vp.rear_overhang, -vp.wheel_tread / 2 - vp.right_overhang),
                   (vp.wheel_base + vp.front_overhang, -vp.wheel_tread / 2 - vp.right_overhang),
                   (vp.wheel_base + vp.front_overhang, vp.wheel_tread / 2 + vp.left_overhang),
                   (-vp.rear_overhang, vp.wheel_tread / 2 + vp.left_overhang)):
        pts.append((x + c * px - s * py, y + s * px + c * py))
    return shapely.Polygon(pts)


VEHICLE_BOX_OFFSET = 0.05     # [m] the vehicle's collision box starts this far above the ground (vehicle.gd)
DECK_MARGIN = 0.15            # [m] room kept above the box under decks (elevation.ROOM)


def check_spawn_points(definition: Dict[str, Any], directory: Path, manifest: WorldManifest,
                       vehicle: VehicleParameters = VehicleParameters(),
                       clearance: float = SPAWN_CLEARANCE) -> List[str]:
    """Problems with the definition's spawn points (empty list: all good)."""
    problems = []
    top = vehicle.vehicle_height + VEHICLE_BOX_OFFSET           # the simulator's collision box (vehicle.gd)
    if manifest.deck_room and top + DECK_MARGIN > manifest.deck_room + 1e-9:
        problems.append(f"vehicle: {top:.2f} m high (collision box), the world leaves {manifest.deck_room:.2f} m "
                        f"under its decks (with {DECK_MARGIN} m to spare): it would hit them")
    spawns = definition.get("spawn_points") or []
    if not spawns:
        return ["no spawn_points defined"]
    drivable = walls = None
    if manifest.surfaces:
        data = json.loads((Path(directory) / manifest.surfaces).read_text(encoding="utf-8"))
        polys = [shapely.Polygon(p["points"], p.get("holes") or []).buffer(0)
                 for p in data["polygons"] if p["class"] in DRIVABLE and p.get("level", "ground") == "ground"]
        drivable = unary_union(polys) if polys else shapely.Polygon()
    if manifest.collision:
        data = json.loads((Path(directory) / manifest.collision).read_text(encoding="utf-8"))
        walls = unary_union([shapely.Polygon(p["points"], p.get("holes") or []).buffer(0) for p in data["polygons"]]
                            + [shapely.LineString(b["points"]) for b in data.get("barriers", [])
                               if len(b["points"]) > 1])          # deck barriers (conservative: at any height)
    for sp in spawns:
        fp = vehicle_footprint(float(sp["x"]), float(sp["y"]), float(sp["yaw"]), vehicle)
        name = sp.get("name", "?")
        if drivable is None:
            problems.append(f"spawn {name}: the world has no surfaces to check against")
        elif not drivable.buffer(1e-6).contains(fp):
            problems.append(f"spawn {name}: the vehicle footprint is not on a drivable surface")
        if walls is not None and walls.distance(fp) < clearance:
            problems.append(f"spawn {name}: closer than {clearance} m to a building wall or deck barrier")
    return problems
