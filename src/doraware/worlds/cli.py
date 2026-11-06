"""``doraware world``: prepare and inspect worlds (city models).

    doraware world list                      # defined worlds and whether they are prepared
    doraware world prepare kamata [--force]  # download (cached) + convert into the cache
    doraware world info kamata               # manifest summary, attribution
    doraware world path kamata               # the prepared world's directory
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from typing import Callable

from doraware.worlds.check import check_spawn_points
from doraware.worlds.registry import (available_worlds, load_definition, make_world_source, prepared_world,
                                      world_dir)


def prepare(name: str, force: bool = False, log: Callable[[str], None] = print) -> int:
    """Prepare world ``name`` (0: done or already prepared, 1: its spawn points fail
    the checks: no manifest is written). ``log`` gets every progress and error line."""
    d = load_definition(name)
    out = world_dir(d["name"])
    if prepared_world(d["name"]) is not None and not force:
        log(f"world {d['name']!r} is already prepared in {out} (--force to rebuild)")
        return 0
    if out.exists():
        shutil.rmtree(out)
    t0 = time.monotonic()
    log(f"preparing world {d['name']!r} ({d['title']}) with source {d['source']!r} -> {out}")
    manifest = make_world_source(d).prepare(out, log)
    manifest.validate(out)
    problems = check_spawn_points(d, out, manifest)
    if problems:                        # no manifest: the world does not count as prepared
        for p in problems:
            log(f"error: {p}")
        log(f"world {d['name']!r}: fix the spawn_points of its definition and prepare it again")
        return 1
    manifest.save(out)
    tris = sum(layer.triangles for layer in manifest.layers)
    log(f"done in {time.monotonic() - t0:.0f} s: {len(manifest.layers)} layers, {tris} triangles, "
        f"bounds {manifest.bounds}")
    log("attribution (show it with any use of this world):")
    for line in manifest.attribution:
        log(f"  {line}")
    return 0


def _console(line: str) -> None:
    """The command line's log: errors (and how to fix them) on stderr, as before."""
    error = line.startswith("error:") or "fix the spawn_points" in line
    print(line, file=sys.stderr if error else sys.stdout)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doraware world", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("prepare")
    p.add_argument("name", nargs="+")
    p.add_argument("--force", action="store_true", help="rebuild even if prepared (downloads stay cached)")
    for c in ("info", "path"):
        sub.add_parser(c).add_argument("name")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for n in available_worlds():
            d = load_definition(n)
            print(f"{n:<12} {'prepared' if prepared_world(n) else 'not prepared':<13} {d['title']}")
        return 0
    if a.cmd == "prepare":
        return max(prepare(n, a.force, _console) for n in a.name)
    d = load_definition(a.name)
    if a.cmd == "path":
        print(world_dir(d["name"]))
        return 0
    m = prepared_world(d["name"])
    if m is None:
        print(f"world {d['name']!r} is not prepared: doraware world prepare {d['name']}", file=sys.stderr)
        return 1
    print(f"{m.name}: {m.title}\n  origin {m.origin_lat}, {m.origin_lon}; bounds {m.bounds}")
    for layer in m.layers:
        print(f"  layer {layer.name} ({layer.kind}): {layer.file}, {layer.triangles} triangles")
    for line in m.notes:
        print(f"  note: {line}")
    for line in m.attribution:
        print(f"  attribution: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
