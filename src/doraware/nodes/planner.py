"""Dora node: PlanningRequest -> PlanningResult (+ diagnostics).

The planning algorithm is selected by config ``planner.type`` (default: the
State Lattice adapter); the node itself is planner-agnostic.
"""
from __future__ import annotations

import json
import time

from ..interfaces.messages import DiagnosticLevel, PlanningRequest, PlanningResult, PlanningStatus
from .runtime import NodeRuntime


def make_planner(cfg: dict):
    from ..planning.state_lattice_adapter import StateLatticeAdapter
    return StateLatticeAdapter()


def main() -> None:
    rt = NodeRuntime("planner", {"planning_request": PlanningRequest})
    planner = make_planner(rt.cfg)
    for ev in rt.events():
        if ev["type"] != "INPUT":
            continue
        req: PlanningRequest = rt.decode(ev)
        base = dict(rt.cfg.get("planner", {}).get("base_config") or {})
        req.planner_config = json.dumps({**base, **json.loads(req.planner_config or "{}")})
        t0 = time.perf_counter()
        try:
            res: PlanningResult = planner.plan(req)
        except Exception as exc:  # report, never crash silently
            rt.log.exception("planner crashed")
            res = PlanningResult(request_id=req.request_id, status=PlanningStatus.ERROR,
                                 message=f"{type(exc).__name__}: {exc}", goal=req.goal)
        res.header = rt.header(req.header.stamp, "planning_result")
        res.request_id = req.request_id
        wall = time.perf_counter() - t0
        rt.send("planning_result", res)
        level = DiagnosticLevel.OK if res.success else DiagnosticLevel.WARN
        rt.diagnose(req.header.stamp, level, f"planning {res.status.name}: {res.message[:200]}",
                    status=res.status.name, planning_time=res.planning_time, wall_time=wall, points=len(res.path))


if __name__ == "__main__":
    main()
