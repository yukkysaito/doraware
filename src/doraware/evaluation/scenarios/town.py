"""Town scenario source: autonomous drives through the generated town (``town`` world,
``doraware world prepare town``) among its traffic and signals, with the world's lane
graph as the planner's ``LaneMap`` (maps loader ``traffic``) and a route of lanes.

    T1  along the avenue through three signalised junctions
    T2  the avenue, then the near turn (left, driving on the left) into the centre street
    T3  the avenue's inner lane, its right-turn pocket, then the far turn (right) across the oncoming traffic
    T4  a local street north, straight through two junctions

    TR-000 ...  random routes (``--suite random --random N``): a seeded road lane to start
        from (12 m into it) and 2 to 4 junctions with seeded movements, for data collection

Each starts at rest in its lane and must reach its goal (30 m into the last road lane)
without a collision; the traffic (``simulation.traffic``) and the lights are the world's.
Run with ``configs/town.yaml`` (the lane_follow trajectory planner, which stops at red
lights from ``sim_bridge/traffic_lights``).
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import numpy as np

from doraware.evaluation.scenarios.bundle import FEASIBLE, ExpectedBehavior, ScenarioBundle
from doraware.evaluation.scenarios.city import GRID_RESOLUTION, parked_actors, traffic_counts
from doraware.evaluation.scenarios.road import _vehicle
from doraware.interfaces import (Header, LaneMap, OccupancyGrid, PlanningRequest, Pose2D, Route,
                                 SimulationScene)
from doraware.worlds.registry import load_definition, require_world

WORLD = "town"
GOAL_INTO = 30.0          # [m] the goal: this far into the last road lane
START_BACK = 12.0         # [m] the start: this far (rear axle) from the first lane's start
# id: (title, (x, y) on the first lane, movements at the junctions)
ROUTES: Dict[str, Tuple[str, Tuple[float, float], List[str]]] = {
    "T1": ("Avenue through three signalised junctions", (-180.0, 6.5), ["straight", "straight", "straight"]),
    "T2": ("Avenue, then a near (left) turn into the centre street", (-80.0, 6.5), ["near"]),
    "T3": ("Avenue inner lane, then a far (right) turn from its pocket across oncoming traffic", (-80.0, 3.25),
           ["far"]),
    "T4": ("Local street north through two junctions", (-101.65, -180.0), ["straight", "straight"]),
}


def _lanes(lanes: LaneMap):
    """Per lane id: centre line, kind info from the map (successors) and the lane map index."""
    succ: Dict[int, List[int]] = {}
    for f, t, ty in zip(lanes.relation_from, lanes.relation_to, lanes.relation_type):
        if ty == 0:
            succ.setdefault(int(lanes.lane_id[f]), []).append(int(lanes.lane_id[t]))
    return succ


def movements(by_id: dict, lane: dict) -> Dict[str, List[int]]:
    """The movements at the junction ahead of a road lane: {turn: the lanes from its
    successors to the connector} (through a road's split, e.g. into a right-turn pocket)."""
    out: Dict[str, List[int]] = {}
    for s in lane["successors"]:
        nxt = by_id[s]
        if nxt["kind"] == "connector":
            out.setdefault(nxt["turn"], [s])
        else:
            for turn, path in movements(by_id, nxt).items():
                out.setdefault(turn, [s] + path)
    return out


def plan_route(traffic: dict, lanes: LaneMap, start_xy, moves: List[str]):
    """The lanes from the road lane nearest ``start_xy`` through the given movements, and
    start / goal poses on them."""
    by_id = {int(ln["id"]): ln for ln in traffic["lanes"]}
    roads = [ln for ln in traffic["lanes"] if ln["kind"] == "road" and int(ln.get("index", 0)) >= 0]   # no pocket

    def dist(ln):
        p = np.asarray(ln["points"])
        return float(np.min(np.hypot(p[:, 0] - start_xy[0], p[:, 1] - start_xy[1])))
    first = min(roads, key=dist)
    route = [int(first["id"])]
    for mv in moves:
        cur = by_id[route[-1]]
        path = movements(by_id, cur).get(mv)
        if not path:
            raise ValueError(f"no {mv} movement from lane {cur['id']}")
        route += path + [by_id[path[-1]]["successors"][0]]
    p0 = np.asarray(first["points"])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p0, axis=0).T))])
    k = int(np.argmin(np.hypot(p0[:, 0] - start_xy[0], p0[:, 1] - start_xy[1])))
    k = max(k, int(np.searchsorted(s, START_BACK)))
    d0 = p0[min(k + 1, len(p0) - 1)] - p0[k]
    start = Pose2D(float(p0[k, 0]), float(p0[k, 1]), math.atan2(d0[1], d0[0]))
    last = np.asarray(by_id[route[-1]]["points"])
    sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(last, axis=0).T))])
    j = int(np.searchsorted(sl, min(GOAL_INTO, sl[-1] - 1.0)))
    d1 = last[min(j + 1, len(last) - 1)] - last[j]
    goal = Pose2D(float(last[j, 0]), float(last[j, 1]), math.atan2(d1[1], d1[0]))
    return route, start, goal


def random_route(traffic: dict, k: int) -> Tuple[str, Tuple[float, float], List[str]]:
    """Route ``TR-<k>``: a seeded road lane (long enough to start in) and 2-4 seeded
    movements that exist from the lanes reached, not ending on the first lane (four near
    turns round a block: the goal would be behind the start) (title, a point on the first
    lane, moves)."""
    rng = random.Random(1_000_003 * (k + 1))
    by_id = {int(ln["id"]): ln for ln in traffic["lanes"]}
    roads = sorted((ln for ln in traffic["lanes"] if ln["kind"] == "road" and len(ln["points"]) > 50
                    and int(ln.get("index", 0)) >= 0),
                   key=lambda ln: int(ln["id"]))
    for _ in range(100):
        first = rng.choice(roads)
        lane, moves = first, []
        for _ in range(rng.randint(2, 4)):
            opts = {mv: path for mv, path in movements(by_id, lane).items()     # (not round a dead end's loop)
                    if by_id[by_id[path[-1]]["successors"][0]].get("road", -1) != lane.get("road", -2)}
            if not opts:
                break
            mv = rng.choice(sorted(opts))
            moves.append(mv)
            lane = by_id[by_id[opts[mv][-1]]["successors"][0]]
        if len(moves) >= 2 and len(lane["points"]) > 70 and lane is not first:   # not round a block to the start
            p = first["points"][len(first["points"]) // 2]
            return f"Random route {k}: " + ", ".join(moves), (float(p[0]), float(p[1])), moves
    raise ValueError(f"no random route {k}")


class TownScenarios:
    """Scenario source ``town``. Suites: ``fixed`` (T1-T4), ``random`` (``TR-000`` ...,
    seeded random routes) and ``all``. As source ``routes`` (``evaluation.routes.world``) the
    same random routes in another world with a lane graph, e.g. a city model's estimated one
    (``worlds/plugins/plateau/lanes.py``; its fixed routes are the town's only)."""

    def __init__(self, world: str = WORLD):
        self.world = str(world)

    def suite(self, name: str, n_random: int = 0) -> List[str]:
        if name not in ("fixed", "random", "all"):
            raise ValueError("town scenarios: suites 'fixed', 'random' and 'all'")
        out = sorted(ROUTES) if name in ("fixed", "all") and self.world == WORLD else []
        if name in ("random", "all") or n_random:
            out += [f"TR-{k:03d}" for k in range(n_random or 20)]
        return out

    def build(self, scenario_id: str, seed: int, cfg: dict) -> ScenarioBundle:
        import json
        from doraware.maps.registry import load_lane_map
        d = load_definition(self.world)
        directory, manifest = require_world(self.world)
        if not manifest.traffic:
            raise RuntimeError(f"world {self.world!r} has no lane graph")
        traffic = json.loads((directory / manifest.traffic).read_text(encoding="utf-8"))
        if scenario_id.startswith("TR-") and scenario_id[3:].isdigit():
            title, start_xy, moves = random_route(traffic, int(scenario_id[3:]))
        elif scenario_id in ROUTES and self.world == WORLD:
            title, start_xy, moves = ROUTES[scenario_id]
        else:
            raise ValueError(f"unknown town scenario {scenario_id!r}; available: {sorted(ROUTES)}, TR-<n>")
        lanes = load_lane_map(str(directory / manifest.traffic), "traffic")
        route, start, goal = plan_route(traffic, lanes, start_xy, moves)
        planner_vehicle, sim_vehicle = _vehicle(cfg)
        xmin, xmax, ymin, ymax = manifest.bounds
        w, h = int(math.ceil((xmax - xmin) / GRID_RESOLUTION)), int(math.ceil((ymax - ymin) / GRID_RESOLUTION))
        grid = OccupancyGrid(header=Header(frame_id="map"), resolution=GRID_RESOLUTION, width=w, height=h,
                             origin_x=float(xmin), origin_y=float(ymin), data=np.zeros(w * h, dtype=np.uint8))
        vehicles, pedestrians = traffic_counts(d, manifest, cfg)
        scene = SimulationScene(header=Header(frame_id="map"), scenario_id=scenario_id, map_xmin=float(xmin),
                                map_xmax=float(xmin + w * GRID_RESOLUTION), map_ymin=float(ymin),
                                map_ymax=float(ymin + h * GRID_RESOLUTION), initial_pose=start, goal_pose=goal,
                                vehicle=sim_vehicle, world=self.world, traffic_vehicles=vehicles,
                                traffic_pedestrians=pedestrians,
                                traffic_seed=int(cfg["simulation"]["traffic"].get("seed") or 0),
                                traffic_street_parked=int(cfg["simulation"]["traffic"].get("street_parked") or 0),
                                traffic_lot_walk=float(cfg["simulation"]["traffic"].get("lot_walk") or 0.0)
                                if vehicles else 0,
                                **parked_actors(d, cfg))
        request = PlanningRequest(header=Header(frame_id="map"), request_id=f"{scenario_id}/0", start=start,
                                  goal=goal, map=grid, vehicle=planner_vehicle, lanes=lanes,
                                  route=Route(lane_ids=np.asarray(route, dtype=np.int64)))
        expected = ExpectedBehavior(FEASIBLE, True, max_direction_changes=0)
        where = "doraware Town" if self.world == WORLD else d["title"]
        return ScenarioBundle(scenario_id, title, "town", f"{title} ({where}, among its traffic)", scene,
                              request, expected, tags=("town", "road"),
                              extra={"world": self.world, "attribution": manifest.attribution})
