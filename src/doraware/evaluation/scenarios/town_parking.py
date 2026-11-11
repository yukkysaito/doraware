"""Town parking scenario source: parking in the generated town's parking lot (``town``
world) with the parking pipeline (the path planner, e.g. State Lattice, and the MPC),
among parked cars and with the town's traffic and pedestrians around the lot.

    P1  reverse into a free bay of the lot's lower row, parked cars on both sides
    P2  reverse into a free bay of the opposite row
    P3  a tight gap: both neighbouring bays taken, cars across the aisle too
    TP-<n>  random (seeded by n): a bay of either row of any aisle, 30-100 % of the bays taken

The parked cars are stationary actors (car models in the GUI, ground truth objects,
collisions) and occupied cells of the planner's grid; so is everything outside the
lot (its kerbs). The start is in the aisle; the goal is the bay, nose out.
Run with ``configs/town_parking.yaml``.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import numpy as np
import shapely

from doraware.evaluation.scenarios.bundle import FEASIBLE, ExpectedBehavior, ScenarioBundle
from doraware.evaluation.scenarios.city import traffic_counts
from doraware.evaluation.scenarios.road import _vehicle
from doraware.interfaces import (Header, ObjectClass, OccupancyGrid, PlanningRequest, Pose2D, SimulationScene)
from doraware.worlds.registry import load_definition, require_world

WORLD = "town"
RESOLUTION = 0.1          # [m] the planner's grid
CAR = (4.5, 1.8, 1.5)     # parked cars: length, width, height
# id: (title, row (0 lower / 1 upper of the chosen aisle), aisle index, bay index in the row, share of bays taken)
SCENES: Dict[str, Tuple[str, int, int, int, float]] = {
    "P1": ("Reverse into a bay of the lower row", 0, 1, 12, 0.7),
    "P2": ("Reverse into a bay of the upper row", 1, 1, 14, 0.7),
    "P3": ("A tight gap: both neighbours and the bays across taken", 0, 2, 10, 1.0),
}


def lot_geometry():
    """The parking lot (polygon) and its bays (x, y, yaw facing the aisle) and the aisles'
    centre lines (y), from the town's own generator (the same geometry as its markings)."""
    from doraware.worlds.plugins.town.layout import build_layout
    from doraware.worlds.plugins.town.markings import AISLE, BAY, parking_bays
    from doraware.worlds.plugins.town.network import build_network
    from doraware.worlds.plugins.town.params import TownParams
    d = load_definition(WORLD)
    layout = build_layout(build_network(TownParams.parse(d["town"])))
    lot = next(b.lot for b in layout.blocks if b.kind == "parking")
    bays, _ = parking_bays(lot)
    rows = sorted({round(b[1], 3) for b in bays})
    aisles = [(rows[k] + rows[k + 1]) / 2 for k in range(0, len(rows) - 1, 2)]
    return lot, bays, rows, aisles, BAY, AISLE


def random_scene(k: int) -> Tuple[str, int, int, int, float]:
    """Random scene ``TP-<k>`` (seeded by k): a bay of either row of any aisle, far enough along
    the row for the start 11 m before it, among 30-100 % of the bays taken (100 %: the tight gap)."""
    rng = random.Random(1_000_003 * k + 101)
    row, aisle_k, bay_k = rng.randrange(2), rng.randrange(4), rng.randint(5, 22)
    taken = min(rng.uniform(0.3, 1.1), 1.0)
    side = "lower" if row == 0 else "upper"
    return (f"Reverse into bay {bay_k} of the {side} row of aisle {aisle_k} ({taken:.0%} taken)", row, aisle_k, bay_k,
            taken)


class TownParkingScenarios:
    """Scenario source ``town_parking``. Suites: ``fixed`` (P1-P3), ``random`` (``TP-000`` ...,
    seeded random bays and neighbours) and ``all``."""

    def suite(self, name: str, n_random: int = 0) -> List[str]:
        if name not in ("fixed", "random", "all"):
            raise ValueError("town parking scenarios: suites 'fixed', 'random' and 'all'")
        out = sorted(SCENES) if name in ("fixed", "all") else []
        if name in ("random", "all") or n_random:
            out += [f"TP-{k:03d}" for k in range(n_random or 20)]
        return out

    def build(self, scenario_id: str, seed: int, cfg: dict) -> ScenarioBundle:
        if scenario_id.startswith("TP-") and scenario_id[3:].isdigit():
            title, row, aisle_k, bay_k, taken = random_scene(int(scenario_id[3:]))
        elif scenario_id in SCENES:
            title, row, aisle_k, bay_k, taken = SCENES[scenario_id]
        else:
            raise ValueError(f"unknown town parking scenario {scenario_id!r}; available: {sorted(SCENES)}, TP-<n>")
        d = load_definition(WORLD)
        directory, manifest = require_world(WORLD)
        lot, bays, rows, aisles, bay_size, _ = lot_geometry()
        aisle_y = aisles[aisle_k]
        row_y = rows[2 * aisle_k + row]
        mine = sorted([b for b in bays if abs(b[1] - row_y) < 1e-3], key=lambda b: b[0])
        target = mine[bay_k]
        planner_vehicle, sim_vehicle = _vehicle(cfg)
        vp = planner_vehicle
        # goal: nose out (facing the aisle), the rear 0.3 m from the bay's back line
        yaw = target[2]
        back = target[1] - math.sin(yaw) * bay_size[1] / 2
        goal = Pose2D(target[0], back + math.sin(yaw) * (0.3 + vp.rear_overhang), yaw)
        start = Pose2D(target[0] - 11.0, aisle_y, 0.0)
        # parked cars: the bays of the aisle's two rows near the target
        rng = random.Random(seed * 7 + bay_k)
        parked = []
        for b in bays:
            if abs(b[1] - target[1]) > 12.0 or abs(b[0] - target[0]) > 16.0 or b is target:
                continue
            if abs(b[0] - target[0]) < 1e-6 and abs(b[1] - target[1]) < 1e-6:
                continue
            neighbour = abs(b[1] - target[1]) < 1e-3 and abs(abs(b[0] - target[0]) - bay_size[0]) < 1e-3
            if (taken >= 1.0 and (neighbour or abs(b[0] - target[0]) < bay_size[0] * 1.5)) or rng.random() < taken:
                parked.append(b)
        # the planner's grid: a window around start and goal; outside the lot and the parked cars occupied
        x0, x1 = start.x - 8.0, target[0] + 16.0
        y0, y1 = min(aisle_y, target[1]) - 12.0, max(aisle_y, target[1]) + 12.0
        w, h = int(round((x1 - x0) / RESOLUTION)), int(round((y1 - y0) / RESOLUTION))
        xs = x0 + (np.arange(w) + 0.5) * RESOLUTION
        ys = y0 + (np.arange(h) + 0.5) * RESOLUTION
        gx, gy = np.meshgrid(xs, ys)
        occ = ~shapely.contains_xy(lot.buffer(-0.2), gx, gy)
        boxes = []
        for b in parked:
            L, W = (CAR[0], CAR[1])
            c, s = math.cos(b[2]), math.sin(b[2])
            u = (gx - b[0]) * c + (gy - b[1]) * s
            v = -(gx - b[0]) * s + (gy - b[1]) * c
            occ |= (np.abs(u) <= L / 2) & (np.abs(v) <= W / 2)
            boxes.append((b[0], b[1], b[2]))
        grid = OccupancyGrid(header=Header(frame_id="map"), resolution=RESOLUTION, width=w, height=h,
                             origin_x=float(x0), origin_y=float(y0), data=(occ.astype(np.uint8) * 100).reshape(-1))
        vehicles, pedestrians = traffic_counts(d, manifest, cfg)
        n = len(boxes)
        scene = SimulationScene(
            header=Header(frame_id="map"), scenario_id=scenario_id, map_xmin=float(x0), map_xmax=float(x1),
            map_ymin=float(y0), map_ymax=float(y1), initial_pose=start, goal_pose=goal, vehicle=sim_vehicle,
            world=WORLD, traffic_vehicles=vehicles, traffic_pedestrians=pedestrians,
            traffic_seed=int(cfg["simulation"]["traffic"].get("seed") or 0),
            actor_id=np.arange(n, dtype=np.int64), actor_class=np.full(n, int(ObjectClass.CAR), dtype=np.int8),
            actor_length=np.full(n, CAR[0]), actor_width=np.full(n, CAR[1]), actor_height=np.full(n, CAR[2]),
            waypoint_actor=np.arange(n, dtype=np.int64), waypoint_time=np.zeros(n),
            waypoint_x=np.array([b[0] for b in boxes], float), waypoint_y=np.array([b[1] for b in boxes], float),
            waypoint_yaw=np.array([b[2] for b in boxes], float))
        request = PlanningRequest(header=Header(frame_id="map"), request_id=f"{scenario_id}/0", start=start, goal=goal,
                                  map=grid, vehicle=planner_vehicle)
        expected = ExpectedBehavior(FEASIBLE, True)
        return ScenarioBundle(scenario_id, title, "town_parking", f"{title} (doraware Town's parking lot)", scene,
                              request, expected, tags=("town", "parking"),
                              extra={"world": WORLD, "attribution": manifest.attribution})
