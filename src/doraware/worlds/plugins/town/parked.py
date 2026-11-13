"""Parked cars in the generated town's parking lot and the houses' parking spaces: scenery
for drives and routes (the town
parking scenarios place their own, ``evaluation/scenarios/town_parking.py``).

Seeded: ``share`` of the bays hold a car, a passenger car of the traffic's kinds and sizes
(``simulation/traffic/model.py``), most reversed in (nose to the aisle, as is usual in
Japan), in the middle of the bay. Scene builders turn them into stationary actors.
"""
from __future__ import annotations

import math
import random
from typing import List, Tuple

import shapely

# kind: length, width, height, weight (the traffic's passenger cars, model.VEHICLE_TYPES)
CARS = {"sedan": (4.5, 1.76, 1.45, 0.34), "kei": (3.4, 1.48, 1.68, 0.26), "minivan": (4.7, 1.72, 1.85, 0.16),
        "suv": (4.6, 1.85, 1.70, 0.14), "van": (4.7, 1.70, 1.98, 0.10)}
NOSE_OUT = 0.8          # share reversed in (nose to the aisle)


def lot_geometry(params: dict):
    """The parking lot (polygon), its bays ((x, y, yaw facing the aisle)) and the bay size,
    from the town's generator (the same geometry as its markings); ``params`` is the world
    definition's ``town`` section."""
    from doraware.worlds.plugins.town.layout import build_layout
    from doraware.worlds.plugins.town.markings import BAY, parking_bays
    from doraware.worlds.plugins.town.network import build_network
    from doraware.worlds.plugins.town.params import TownParams
    layout = build_layout(build_network(TownParams.parse(params)))
    lot: shapely.Polygon = next(b.lot for b in layout.blocks if b.kind == "parking")
    bays, _ = parking_bays(lot)
    return lot, bays, BAY


def carport_cars(params: dict, share: float, seed: int) -> List[Tuple[str, float, float, float, float, float, float]]:
    """(kind, x, y, yaw, length, width, height) of the cars in the houses' parking spaces
    (``share`` of them; buildings.py ``CARPORT``), nose in; kei cars and compacts most."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"parked cars: share {share} not in [0, 1]")
    if share == 0.0:
        return []
    from doraware.worlds.plugins.town.buildings import plan_buildings
    from doraware.worlds.plugins.town.layout import build_layout
    from doraware.worlds.plugins.town.network import build_network
    from doraware.worlds.plugins.town.params import TownParams
    tp = TownParams.parse(params)
    houses = [bd for bd in plan_buildings(build_layout(build_network(tp)).blocks, tp.seed) if bd.carport]
    rng = random.Random(seed * 4421 + 5)
    kinds = ["kei", "sedan", "minivan", "suv"]
    out = []
    for bd in houses:
        if rng.random() >= share:
            continue
        kind = rng.choices(kinds, [0.45, 0.2, 0.2, 0.15])[0]
        L, W, H, _ = CARS[kind]
        x, y, yaw = bd.carport
        out.append((kind, x, y, yaw, L, W, H))
    return out


def parked_cars(params: dict, share: float, seed: int) -> List[Tuple[str, float, float, float, float, float, float]]:
    """(kind, x, y, yaw, length, width, height) of the cars parked in the lot (centre of the box)."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"parked cars: share {share} not in [0, 1]")
    if share == 0.0:
        return []
    _, bays, _ = lot_geometry(params)
    rng = random.Random(seed * 6151 + 17)
    kinds = list(CARS)
    weights = [CARS[k][3] for k in kinds]
    out = []
    for x, y, yaw in bays:
        if rng.random() >= share:
            continue
        kind = rng.choices(kinds, weights)[0]
        L, W, H, _ = CARS[kind]
        if rng.random() >= NOSE_OUT:
            yaw += math.pi
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        out.append((kind, float(x), float(y), float(yaw), L, W, H))
    return out
