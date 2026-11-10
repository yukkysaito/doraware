"""Parameters of a ``town`` world (its definition's ``town`` section, validated).

A town is a procedurally generated, original city (no external data): a grid of
streets with junctions, lanes, markings, sidewalks, signals, street furniture
and buildings, all derived deterministically from these parameters and the seed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

DRIVE_SIDES = ("left", "right")


@dataclass
class RoadClass:
    lanes: int              # per direction
    lane_width: float       # [m]
    centre: float           # [m] width between the two directions (centre line(s))
    sidewalk: float         # [m]
    speed_limit: float      # [m/s]


@dataclass
class TownParams:
    seed: int = 1
    drive_side: str = "left"                               # Japan: keep left
    grid_x: Tuple[float, ...] = (-200.0, -100.0, 0.0, 100.0, 200.0)   # [m] x of the north-south streets
    grid_y: Tuple[float, ...] = (-200.0, -100.0, 0.0, 100.0, 200.0)   # [m] y of the east-west streets
    arterial_x: Tuple[int, ...] = (2,)                     # indices into grid_x of arterial streets
    arterial_y: Tuple[int, ...] = (2,)                     # indices into grid_y of arterial avenues
    arterial: RoadClass = field(default_factory=lambda: RoadClass(2, 3.25, 3.25, 4.5, 40 / 3.6))   # a lane-wide
                                                           # hatched median: right-turn pockets (network.py)
    local: RoadClass = field(default_factory=lambda: RoadClass(1, 3.0, 0.3, 3.0, 30 / 3.6))
    outer_belt: float = 45.0                               # [m] built-up land outside the perimeter road
    roundabouts: Tuple[Tuple[int, int], ...] = ()          # junctions (i, j) of local streets that are roundabouts
    corner_radius: float = 30.0                            # [m] centre line radius of the curves at the
                                                           # town's corners (two-arm junctions); 0: square
    attribution: List[str] = field(default_factory=list)

    @staticmethod
    def parse(p: Dict[str, Any]) -> "TownParams":
        p = dict(p or {})
        known = {"seed", "drive_side", "grid_x", "grid_y", "arterial_x", "arterial_y", "arterial", "local",
                 "outer_belt", "corner_radius", "roundabouts", "attribution"}
        unknown = set(p) - known
        if unknown:
            raise ValueError(f"town world: unknown parameters {sorted(unknown)}")
        out = TownParams()
        if "seed" in p:
            out.seed = int(p["seed"])
        if "drive_side" in p:
            out.drive_side = str(p["drive_side"])
        for key in ("grid_x", "grid_y"):
            if key in p:
                setattr(out, key, tuple(float(v) for v in p[key]))
        for key in ("arterial_x", "arterial_y"):
            if key in p:
                setattr(out, key, tuple(int(v) for v in p[key]))
        for key in ("arterial", "local"):
            if key in p:
                base = getattr(out, key)
                q = dict(p[key])
                bad = set(q) - {"lanes", "lane_width", "centre", "sidewalk", "speed_limit_kmh"}
                if bad:
                    raise ValueError(f"town world: unknown {key} parameters {sorted(bad)}")
                setattr(out, key, RoadClass(int(q.get("lanes", base.lanes)), float(q.get("lane_width", base.lane_width)),
                                            float(q.get("centre", base.centre)),
                                            float(q.get("sidewalk", base.sidewalk)),
                                            float(q.get("speed_limit_kmh", base.speed_limit * 3.6)) / 3.6))
        if "outer_belt" in p:
            out.outer_belt = float(p["outer_belt"])
        if "corner_radius" in p:
            out.corner_radius = float(p["corner_radius"])
        if "roundabouts" in p:
            out.roundabouts = tuple((int(a), int(b)) for a, b in p["roundabouts"])
        out.attribution = [str(a) for a in p.get("attribution") or []]
        out.validate()
        return out

    def validate(self) -> None:
        if self.drive_side not in DRIVE_SIDES:
            raise ValueError(f"town world: drive_side must be one of {DRIVE_SIDES}")
        for key in ("grid_x", "grid_y"):
            g = getattr(self, key)
            if len(g) < 2 or any(b - a < 60.0 for a, b in zip(g, g[1:])):
                raise ValueError(f"town world: {key} needs >= 2 increasing values at least 60 m apart")
        for key, g in (("arterial_x", self.grid_x), ("arterial_y", self.grid_y)):
            if any(not 0 <= i < len(g) for i in getattr(self, key)):
                raise ValueError(f"town world: {key} indices out of range")
        for rc in (self.arterial, self.local):
            if not (1 <= rc.lanes <= 3 and 2.5 <= rc.lane_width <= 4.0 and 0.0 <= rc.centre <= 4.0
                    and 1.5 <= rc.sidewalk <= 8.0 and 2.0 <= rc.speed_limit <= 25.0):
                raise ValueError(f"town world: road class out of range: {rc}")
        if self.corner_radius != 0.0 and not 15.0 <= self.corner_radius <= 25.0 + min(
                min(b - a for a, b in zip(g, g[1:])) for g in (self.grid_x, self.grid_y)) / 4.0:
            raise ValueError("town world: corner_radius must be 0 or in [15, 25 + a quarter of the grid spacing] m")
        for i, j in self.roundabouts:
            if not (0 < i < len(self.grid_x) - 1 and 0 < j < len(self.grid_y) - 1) or i in self.arterial_x \
                    or j in self.arterial_y or self.local.lanes != 1:
                raise ValueError("town world: roundabouts must be inner junctions of one-lane local streets")
        if not 20.0 <= self.outer_belt <= 120.0:
            raise ValueError("town world: outer_belt must be in [20, 120] m")
        if not self.attribution:
            raise ValueError("town world: attribution is required")
