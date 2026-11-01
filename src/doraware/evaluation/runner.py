"""Closed-loop scenario runner: one `dora run` per scenario (Dora + Godot),
optionally many in parallel, with structured results.

    python -m doraware.evaluation.runner --scenario B2 [--gui] [--set timing.controller_hz=20]
    python -m doraware.evaluation.runner --suite fixed --random 100 --workers 6 --out results/runs/full

Every run directory contains config.yaml, dataflow.yml, dora.log, godot.log,
scenario.json, result.json and recording.mcap.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from ..common.config import REPO_ROOT, apply_overrides, load_config
from .scenarios import fixed_scenario_ids, random_scenario_ids

DATAFLOW_TEMPLATE = REPO_ROOT / "dataflows" / "closed_loop.yml"


def render_dataflow(record: bool) -> str:
    text = DATAFLOW_TEMPLATE.read_text().replace("${PYTHON}", sys.executable)
    if not record:
        start, end = text.index("#RECORDER_BEGIN"), text.index("#RECORDER_END")
        text = text[:start] + text[end:]
    return text


def run_scenario(scenario_id: str, out_dir: Path, overrides: List[str] = (), gui: bool = False, seed: int = 42,
                 record: Optional[bool] = None, wall_timeout: float = 1800.0) -> Dict:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(overrides=overrides)
    if record is None:
        record = bool(cfg["recording"]["enabled"])
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out_dir / "dataflow.yml").write_text(render_dataflow(record))
    for stale in ("result.json", "scenario.json"):
        (out_dir / stale).unlink(missing_ok=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)   # keep host (e.g. ROS) packages out of the nodes
    env.update(DORAWARE_CONFIG=str(out_dir / "config.yaml"), DORAWARE_SCENARIO=scenario_id,
               DORAWARE_RUN_DIR=str(out_dir), DORAWARE_SEED=str(seed), DORAWARE_GUI="1" if gui else "0",
               PATH=f"{Path(sys.executable).parent}:{env.get('PATH', '')}")
    t0 = time.time()
    with open(out_dir / "dora.log", "w") as log:
        try:
            proc = subprocess.run(["dora", "run", str(out_dir / "dataflow.yml")], cwd=out_dir, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, timeout=wall_timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "wall_timeout"
    wall = time.time() - t0
    res_path = out_dir / "result.json"
    if res_path.exists():
        result = json.loads(res_path.read_text())
    else:
        result = {"scenario_id": scenario_id, "passed": False, "outcome": "no_result",
                  "reasons": [f"no result.json (dora exit {code}); see {out_dir / 'dora.log'}"]}
    result.update(run_dir=str(out_dir), dora_exit=code, run_wall_time=wall, seed=seed, overrides=list(overrides))
    if code not in (0, "0") and result.get("passed"):
        result["passed"] = False
        result.setdefault("reasons", []).append(f"dataflow exited with {code}")
    res_path.write_text(json.dumps(result, indent=2, default=str))
    return result


def run_suite(ids: List[str], out_root: Path, overrides: List[str], workers: int, seed: int,
              record: Optional[bool], progress=lambda s: print(s, flush=True)) -> List[Dict]:
    results: List[Dict] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_scenario, sid, out_root / sid, overrides, False, seed, record): sid for sid in ids}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            sid = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:  # the runner must not die on one case
                r = {"scenario_id": sid, "passed": False, "outcome": "runner_error", "reasons": [repr(exc)]}
            results.append(r)
            m = r.get("metrics") or {}
            progress(f"[{i:>3}/{len(ids)}] {'PASS' if r.get('passed') else 'FAIL'} {sid:<16} "
                     f"{r.get('outcome', ''):<13} pos={m.get('final_position_error', float('nan')):.3f} "
                     f"yaw={m.get('final_yaw_error_deg', float('nan')):.2f} "
                     f"wall={r.get('run_wall_time', 0):.0f}s {'; '.join(r.get('reasons', []))[:140]}")
    order = {sid: i for i, sid in enumerate(ids)}
    return sorted(results, key=lambda r: order.get(r.get("scenario_id"), 1e9))


def select_ids(suite: str, n_random: int, ids: Optional[List[str]]) -> List[str]:
    if ids:
        return ids
    out = []
    if suite in ("fixed", "all"):
        out += fixed_scenario_ids()
    if suite in ("random", "all") or n_random:
        out += random_scenario_ids(n_random or 100)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", "-s", nargs="*", help="scenario id(s)")
    ap.add_argument("--suite", choices=["fixed", "random", "all"], default=None)
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.path=value")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    apply_overrides(load_config(), a.set)   # fail fast on typos
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(a.out or REPO_ROOT / "results" / "runs" / stamp)
    record = False if a.no_record else None
    if a.scenario and len(a.scenario) == 1 and not a.suite:
        r = run_scenario(a.scenario[0], out / a.scenario[0], a.set, a.gui, a.seed, record)
        print(json.dumps({k: r.get(k) for k in ("scenario_id", "passed", "outcome", "reasons", "run_dir")},
                         indent=2))
        m = r.get("metrics") or {}
        for k in ("final_position_error", "final_yaw_error_deg", "final_speed", "lateral_error_max",
                  "lateral_error_rms", "min_clearance_actual", "min_clearance_planned", "mpc_solve_time_mean_ms",
                  "sim_duration"):
            if k in m:
                print(f"  {k:<26} {m[k]}")
        return 0 if r.get("passed") else 1
    ids = select_ids(a.suite or "fixed", a.random, a.scenario)
    results = run_suite(ids, out, a.set, a.workers, a.seed, record)
    from .report import write_reports
    summary = write_reports(results, out, a.set)
    print(json.dumps(summary["totals"], indent=2))
    return 0 if summary["totals"]["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
