"""``doraware drive <world>``: drive a prepared world with the keyboard.

    doraware world prepare kamata
    doraware drive kamata [--spawn station_east] [--set key=value ...]

A shortcut for ``doraware run --config configs/drive.yaml --scenario <world>[/<spawn>] --gui``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from doraware.core.config import REPO_ROOT
from doraware.evaluation.suite.runner import run_scenario
from doraware.worlds.registry import load_definition, require_world

DRIVE_CONFIG = REPO_ROOT / "configs" / "drive.yaml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doraware drive", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("world", help="a world in data/worlds (doraware world list)")
    ap.add_argument("--spawn", default="", help="spawn point name (default: the world's first)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.path=value")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = load_definition(a.world)
    require_world(d["name"])                     # fail before starting Dora if the world is not prepared
    sid = f"{d['name']}/{a.spawn}" if a.spawn else d["name"]
    out = a.out or REPO_ROOT / "results" / "drives" / time.strftime("%Y%m%d_%H%M%S")
    r = run_scenario(sid, out, a.set, gui=True, config=DRIVE_CONFIG, wall_timeout=4 * 3600.0)
    print(json.dumps({k: r.get(k) for k in ("scenario_id", "passed", "outcome", "reasons", "run_dir")}, indent=2))
    return 0 if r.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
