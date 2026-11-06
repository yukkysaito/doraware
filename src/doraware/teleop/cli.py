"""``doraware drive <world>``: drive a prepared world with the keyboard.

    doraware world prepare kamata
    doraware drive kamata [--spawn east_exit] [--set key=value ...]

The app (``doraware``) starting with this drive: Esc opens its menu (another world
or spawn point, a scenario to watch), closing the window ends it. Each drive is a
run of ``configs/drive.yaml`` (``doraware run --config configs/drive.yaml
--scenario <world>[/<spawn>] --gui``), in ``results/drives/<time>/``.
"""
from __future__ import annotations

import argparse
import sys

from doraware.app import main as app
from doraware.worlds.registry import load_definition, require_world


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doraware drive", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("world", help="a world in data/worlds (doraware world list)")
    ap.add_argument("--spawn", default="", help="spawn point name (default: the world's first)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.path=value")
    ap.add_argument("--out", default=None, help="directory of the runs (default: results/)")
    a = ap.parse_args(argv)
    d = load_definition(a.world)
    require_world(d["name"])                     # fail before starting Dora if the world is not prepared
    args = ["--drive", f"{d['name']}/{a.spawn}" if a.spawn else d["name"], "--set", *a.set]
    return app.main(args + (["--out", a.out] if a.out else []))


if __name__ == "__main__":
    sys.exit(main())
