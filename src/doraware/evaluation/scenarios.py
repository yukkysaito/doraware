"""Scenario source: converts the planner repository's test scenarios into the
system's generic messages, without modifying them.

This is the only module (besides the planner adapter) that imports the
planner repository. Start, goal, occupancy grid, vehicle geometry, planner
overrides and expectations are taken verbatim from ``scenarios.py``.

Simulator obstacles are generated from the planner's occupancy grid (merged
occupied cells), so the simulated world equals the planner's map exactly.
"""
from __future__ import annotations

import dataclasses
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..common.config import REPO_ROOT
from ..interfaces.messages import (Header, OccupancyGrid, PlanningRequest, Pose2D, SimulationScene,
                                   VehicleParameters)

PLANNER_REPO = REPO_ROOT / "third_party" / "state_lattice_based_valet_parking"


def ensure_planner_on_path() -> None:
    p = str(PLANNER_REPO)
    if p not in sys.path:
        sys.path.insert(0, p)


# ------------------------------------------------------------ classification
FEASIBLE = "feasible"            # a plan is expected; the vehicle must reach the goal
INFEASIBLE = "infeasible"        # the planner must fail; the vehicle must stay stopped
INVALID_INPUT = "invalid_input"  # malformed input must be detected; vehicle stays stopped
PARAMETER = "parameter"          # sweep / open-ended: no planner expectation (closed loop must be safe)
RANDOMIZED = "randomized"        # seeded random scene with a product spec


@dataclass
class ExpectedBehavior:
    """What the closed-loop run must show (derived from the original Expectation)."""
    scenario_class: str
    plan_expected: Optional[bool]            # True / False / None (don't care)
    expected_status: Optional[str] = None    # planner status string of the original test (e.g. "no_path")
    max_direction_changes: Optional[int] = None
    min_direction_changes: Optional[int] = None
    allowed_directions: Optional[str] = None
    rejection_allowed: bool = False          # random/spec scenes: a fast rejection is acceptable
    spec_max_switches: Optional[int] = None
    max_planning_time: Optional[float] = None
    position_tolerance: float = 0.10         # planner goal tolerance of this scenario [m]
    yaw_tolerance: float = math.radians(2.0)
    notes: str = ""


@dataclass
class ScenarioBundle:
    scenario_id: str
    name: str
    category: str
    description: str
    scene: SimulationScene
    request: PlanningRequest
    expected: ExpectedBehavior
    tags: Tuple[str, ...] = ()
    difficulty: str = ""
    vehicle_name: str = ""
    planner_vehicle_valid: bool = True
    extra: Dict = field(default_factory=dict)


def classify(sc) -> ExpectedBehavior:
    e = sc.expectation
    cfg = sc.make_config()
    common = dict(max_direction_changes=e.max_direction_changes, min_direction_changes=e.min_direction_changes,
                  allowed_directions=e.allowed_directions, spec_max_switches=sc.spec_max_switches,
                  rejection_allowed=bool(sc.spec_reject_ok), max_planning_time=e.max_time,
                  position_tolerance=cfg.position_tolerance, yaw_tolerance=cfg.yaw_tolerance, notes=e.notes)
    if sc.category == "random":
        return ExpectedBehavior(RANDOMIZED, None, **common)
    if e.expect_exception:
        return ExpectedBehavior(INVALID_INPUT, False, expected_status="invalid_input", **common)
    if e.expected_status in ("start_in_collision", "goal_in_collision"):
        return ExpectedBehavior(INVALID_INPUT, False, expected_status=e.expected_status, **common)
    if e.success is True:
        return ExpectedBehavior(FEASIBLE, True, **common)
    if e.success is False:
        return ExpectedBehavior(INFEASIBLE, False, expected_status=e.expected_status, **common)
    return ExpectedBehavior(PARAMETER, None, **common)


# ------------------------------------------------------------ grid -> boxes
def grid_to_boxes(data: np.ndarray, resolution: float, origin: Tuple[float, float]) -> np.ndarray:
    """Cover the occupied cells of ``data[y, x]`` exactly with axis-aligned
    rectangles: horizontal runs per row, merged with identical runs of the
    following rows. Returns (N, 4) [xmin, ymin, xmax, ymax] in world coords."""
    occ = np.asarray(data) > 0
    h, w = occ.shape
    open_runs: Dict[Tuple[int, int], int] = {}   # (x0, x1) -> start row
    rects: List[Tuple[int, int, int, int]] = []
    for iy in range(h + 1):
        runs = set()
        if iy < h:
            row = occ[iy]
            if row.any():
                padded = np.concatenate([[False], row, [False]])
                d = np.diff(padded.astype(np.int8))
                starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
                runs = set(zip(starts.tolist(), ends.tolist()))
        for run in list(open_runs):
            if run not in runs:
                rects.append((run[0], open_runs.pop(run), run[1], iy))
        for run in runs:
            open_runs.setdefault(run, iy)
    out = np.array([[origin[0] + x0 * resolution, origin[1] + y0 * resolution,
                     origin[0] + x1 * resolution, origin[1] + y1 * resolution]
                    for x0, y0, x1, y1 in rects], dtype=float).reshape(-1, 4)
    return out


def boxes_to_grid(boxes: np.ndarray, shape: Tuple[int, int], resolution: float,
                  origin: Tuple[float, float]) -> np.ndarray:
    """Inverse of :func:`grid_to_boxes` (used to verify the conversion)."""
    g = np.zeros(shape, dtype=np.uint8)
    for xmin, ymin, xmax, ymax in boxes:
        x0, x1 = int(round((xmin - origin[0]) / resolution)), int(round((xmax - origin[0]) / resolution))
        y0, y1 = int(round((ymin - origin[1]) / resolution)), int(round((ymax - origin[1]) / resolution))
        g[y0:y1, x0:x1] = 1
    return g


# ------------------------------------------------------------ conversion
def vehicle_parameters(params: dict, dynamics: dict) -> VehicleParameters:
    """Scenario geometry (planner VehicleInfo kwargs) + configured dynamics.
    No validation here: invalid inputs must reach the planner unchanged."""
    v = VehicleParameters()
    fields = asdict(v)
    for k, val in params.items():
        if k in fields:
            setattr(v, k, val)
    for k, val in (dynamics or {}).items():
        if k in fields and k not in params:
            setattr(v, k, val)
    return v


def _json_default(o):
    if isinstance(o, tuple):
        return list(o)
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def build_bundle(scenario_id: str, seed: int = 42, dynamics: Optional[dict] = None,
                 obstacle_height: float = 1.5) -> ScenarioBundle:
    ensure_planner_on_path()
    from scenarios import build_scenario  # planner repository
    from vehicle import InvalidVehicleParameterError, default_vehicle  # planner repository
    from scenarios import vehicle_params_of

    sc = build_scenario(scenario_id, seed=seed)
    grid = sc.grid
    header = Header(stamp=0, frame_id="map")
    valid = True
    try:
        sc.make_vehicle()
    except (InvalidVehicleParameterError, ValueError):
        valid = False
    planner_vehicle = vehicle_parameters(sc.vehicle_params, dynamics or {})
    # The simulated car must be physical: for an invalid-parameter test (G6)
    # only the planner input is corrupted, the simulated vehicle is the default one.
    sim_vehicle = planner_vehicle if valid else vehicle_parameters(vehicle_params_of(default_vehicle()),
                                                                     dynamics or {})
    margin = float((dynamics or {}).get("steering_control_margin", 0.0))
    if margin:
        sim_vehicle = dataclasses.replace(sim_vehicle, max_steer_angle=sim_vehicle.max_steer_angle + margin)
    xmin, xmax, ymin, ymax = grid.extent
    boxes = grid_to_boxes(grid.data, grid.resolution, grid.origin)
    scene = SimulationScene(
        header=header, scenario_id=sc.id, map_xmin=xmin, map_xmax=xmax, map_ymin=ymin, map_ymax=ymax,
        obstacles_cx=(boxes[:, 0] + boxes[:, 2]) / 2, obstacles_cy=(boxes[:, 1] + boxes[:, 3]) / 2,
        obstacles_yaw=np.zeros(len(boxes)), obstacles_length=boxes[:, 2] - boxes[:, 0],
        obstacles_width=boxes[:, 3] - boxes[:, 1], obstacle_height=obstacle_height,
        initial_pose=Pose2D(*map(float, sc.start)), goal_pose=Pose2D(*map(float, sc.goal)), vehicle=sim_vehicle)
    occ = OccupancyGrid(header=header, resolution=grid.resolution, width=grid.width, height=grid.height,
                        origin_x=grid.origin[0], origin_y=grid.origin[1],
                        data=np.ascontiguousarray(grid.data, dtype=np.uint8).reshape(-1))
    request = PlanningRequest(header=header, request_id=f"{sc.id}/0", start=Pose2D(*map(float, sc.start)),
                              goal=Pose2D(*map(float, sc.goal)), map=occ, vehicle=planner_vehicle,
                              planner_config=json.dumps(sc.planner_overrides or {}, default=_json_default))
    return ScenarioBundle(sc.id, sc.name, sc.category, sc.description, scene, request, classify(sc),
                          tags=tuple(sc.tags), difficulty=sc.difficulty, vehicle_name=planner_vehicle.name,
                          planner_vehicle_valid=valid, extra={"meta": dict(sc.meta)})


def fixed_scenario_ids() -> List[str]:
    ensure_planner_on_path()
    from scenarios import scenario_ids
    return scenario_ids()


def random_scenario_ids(n: int) -> List[str]:
    return [f"N-{i:03d}" for i in range(n)]
