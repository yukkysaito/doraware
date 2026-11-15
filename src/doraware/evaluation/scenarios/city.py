"""City scenario source: free driving in a prepared world (a city model).

Scenario ids are world names (``data/worlds/<name>.yaml``), optionally with a
spawn point: ``kamata`` (the first spawn point) or ``kamata/east_exit``.
The scene loads the world (``SimulationScene.world``; prepare it first with
``doraware world prepare <name>``), the vehicle starts at the spawn point in
PARK (checked to be on a carriageway and clear of buildings for the run's
vehicle), among the world's traffic if it has a lane graph (``simulation.traffic``;
the definition's ``traffic`` gives the default counts), and there is no goal: a human operator drives (``dataflows/manual.yml``,
``doraware drive``) and the run is judged as a free drive (collision-free,
inside the world's bounds, command path working: no command timeouts,
commands within the vehicle limits, controller rate and compute budget,
no gear change while moving). Autonomous scenarios in a world (lanes, routes,
goals) are future work (docs/worlds.md).
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from doraware.evaluation.scenarios.bundle import FREE_DRIVE, ExpectedBehavior, ScenarioBundle
from doraware.evaluation.scenarios.road import _vehicle
from doraware.interfaces import Header, OccupancyGrid, PlanningRequest, Pose2D, SimulationScene
from doraware.worlds.check import check_spawn_points
from doraware.worlds.registry import available_worlds, load_definition, require_world

GRID_RESOLUTION = 1.0     # [m] the (empty) static map of the request; the world's walls are physical


def traffic_counts(definition: dict, manifest, cfg: dict) -> Tuple[int, int]:
    """NPC vehicles and pedestrians of a drive: ``simulation.traffic`` (null: the world
    definition's ``traffic`` defaults). A world without a lane graph has no vehicles (asking
    for them is an error); a city model with sidewalk surfaces can have pedestrians on them."""
    defaults = definition.get("traffic") or {}
    tc = cfg["simulation"]["traffic"]
    out = []
    for key in ("vehicles", "pedestrians"):
        n = tc.get(key)
        n = int(defaults.get(key, 0) if n is None else n)
        if n < 0:
            raise ValueError(f"simulation.traffic.{key} must be >= 0")
        sidewalks = key == "pedestrians" and bool(manifest.surfaces and manifest.ground)   # simulation/traffic/city.py
        if n and not manifest.traffic and not sidewalks:
            if tc.get(key) is not None:
                raise ValueError(f"world {definition['name']!r} has no lane graph for traffic "
                                 f"(simulation.traffic.{key}={n})")
            n = 0
        out.append(n)
    return out[0], out[1]


def street_parked(definition: dict, cfg: dict) -> int:
    """Cars parked at the kerb of two-lane streets in the traffic of a drive: ``simulation.traffic.street_parked``
    (null: the definition's ``traffic`` default, else 0)."""
    n = cfg["simulation"]["traffic"].get("street_parked")
    n = int((definition.get("traffic") or {}).get("street_parked", 0) if n is None else n)
    if n < 0:
        raise ValueError("simulation.traffic.street_parked must be >= 0")
    return n


def parked_actors(definition: dict, cfg: dict) -> dict:
    """Stationary actors (SimulationScene fields) for the cars parked in a generated town's
    parking lot and its houses' parking spaces: ``simulation.traffic.parked`` of them (null: the definition's ``traffic``
    default), seeded by ``simulation.traffic.seed``. Other worlds: none."""
    tc = cfg["simulation"]["traffic"]
    share = tc.get("parked")
    share = float((definition.get("traffic") or {}).get("parked", 0.0) if share is None else share)
    if definition.get("source") != "town" or share <= 0.0:
        if share < 0.0:
            raise ValueError("simulation.traffic.parked must be in [0, 1]")
        return {}
    from doraware.interfaces import ObjectClass
    from doraware.worlds.plugins.town.parked import carport_cars, parked_cars
    seed = int(tc.get("seed") or 0)
    cars = parked_cars(definition["town"], share, seed) + carport_cars(definition["town"], share, seed)
    n = len(cars)
    col = lambda k: np.array([c[k] for c in cars], float)   # noqa: E731
    return dict(actor_id=np.arange(n, dtype=np.int64), actor_class=np.full(n, int(ObjectClass.CAR), dtype=np.int8),
                actor_length=col(4), actor_width=col(5), actor_height=col(6),
                waypoint_actor=np.arange(n, dtype=np.int64), waypoint_time=np.zeros(n),
                waypoint_x=col(1), waypoint_y=col(2), waypoint_yaw=col(3))


class CityScenarios:
    """Scenario source ``city``. Suites: ``fixed`` / ``all`` (every defined world)."""

    def suite(self, name: str, n_random: int = 0) -> List[str]:
        if name not in ("fixed", "all") or n_random:
            raise ValueError("city scenarios: suites 'fixed' and 'all', no random scenes")
        return available_worlds()

    def build(self, scenario_id: str, seed: int, cfg: dict) -> ScenarioBundle:
        name, _, spawn_name = scenario_id.partition("/")
        d = load_definition(name)
        spawns = {s["name"]: s for s in d["spawn_points"]}
        if not spawns:
            raise ValueError(f"world {name!r} defines no spawn_points")
        if spawn_name and spawn_name not in spawns:
            raise ValueError(f"world {name!r} has no spawn point {spawn_name!r}; available: {sorted(spawns)}")
        spawn = spawns[spawn_name] if spawn_name else d["spawn_points"][0]
        directory, manifest = require_world(name)
        planner_vehicle, sim_vehicle = _vehicle(cfg)
        problems = check_spawn_points(dict(d, spawn_points=[spawn]), directory, manifest, sim_vehicle)
        if problems:
            raise ValueError(f"world {name!r}: " + "; ".join(problems))
        xmin, xmax, ymin, ymax = manifest.bounds
        start = Pose2D(float(spawn["x"]), float(spawn["y"]), float(spawn["yaw"]))
        w, h = int(math.ceil((xmax - xmin) / GRID_RESOLUTION)), int(math.ceil((ymax - ymin) / GRID_RESOLUTION))
        grid = OccupancyGrid(header=Header(frame_id="map"), resolution=GRID_RESOLUTION, width=w, height=h,
                             origin_x=float(xmin), origin_y=float(ymin), data=np.zeros(w * h, dtype=np.uint8))
        sid = f"{name}/{spawn['name']}"
        vehicles, pedestrians = traffic_counts(d, manifest, cfg)
        scene = SimulationScene(header=Header(frame_id="map"), scenario_id=sid, map_xmin=float(xmin),
                                map_xmax=float(xmin + w * GRID_RESOLUTION), map_ymin=float(ymin),
                                map_ymax=float(ymin + h * GRID_RESOLUTION), initial_pose=start, goal_pose=start,
                                vehicle=sim_vehicle, world=name, traffic_vehicles=vehicles,
                                traffic_pedestrians=pedestrians,
                                traffic_seed=int(cfg["simulation"]["traffic"].get("seed") or 0),
                                traffic_street_parked=street_parked(d, cfg) if vehicles else 0,
                                **parked_actors(d, cfg))
        request = PlanningRequest(header=Header(frame_id="map"), request_id=f"{sid}/0", start=start, goal=start,
                                  map=grid, vehicle=planner_vehicle)
        expected = ExpectedBehavior(FREE_DRIVE, None, notes="free drive by a human operator")
        return ScenarioBundle(sid, d["title"], "city", f"free drive in {d['title']}", scene, request, expected,
                              tags=("city", "manual"), extra={"world": name, "attribution": manifest.attribution})
