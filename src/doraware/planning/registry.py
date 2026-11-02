"""Planner registry: maps ``planner.type`` (config) to a planner factory.

A planner is any object with ``plan(PlanningRequest) -> PlanningResult``.
To add one, write an adapter module under ``doraware.planning`` and register
its factory here; the rest of the stack is planner-agnostic.
"""
from __future__ import annotations

from typing import Callable, Dict


def _state_lattice():
    from doraware.planning.plugins.state_lattice.adapter import StateLatticeAdapter
    return StateLatticeAdapter()


PLANNERS: Dict[str, Callable[[], object]] = {
    "state_lattice": _state_lattice,
}


def make_planner(cfg: dict):
    """Instantiate the planner selected by ``cfg["planner"]["type"]``."""
    name = (cfg.get("planner") or {}).get("type", "state_lattice")
    try:
        return PLANNERS[name]()
    except KeyError:
        raise ValueError(f"unknown planner.type {name!r}; available: {sorted(PLANNERS)}") from None
