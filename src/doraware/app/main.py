"""``doraware`` (no command) / ``doraware app``: the menu and the runs it starts.

    doraware                         # the menu: drive a city, watch a scenario
    doraware app --drive kamata      # start driving right away (Esc: the menu)

The loop: the menu (the simulator's window in menu mode, no Dora) writes the
user's choice to a file and closes; the app starts that run (``run_scenario``,
the simulator's window again, with the menu behind Esc) and, when the run ends,
reads the next choice written from that menu; a run that ends on its own (goal
reached, collision, time limit) returns to the menu. Closing a window ends the app.
Preparing a world (a download, after the user saw the data's terms in the menu)
runs here while the menu stays open and shows its progress.

Files of a session (in a temporary directory): ``catalog.json`` (what the menu
offers, :mod:`doraware.app.catalog`), ``choice.json`` (written by the menu:
``{"action": "drive", "world", "spawn"}``, ``{"action": "watch", "scenario",
"config"}``, ``{"action": "prepare", "world"}``, ``{"action": "menu"}``; a run's window
writes ``{"action": "quit"}`` when it is closed; a run that ends on its own leaves the
menu) and
``status.json`` (written here while a world is prepared: ``{"world", "request",
"state": running | done | failed, "log": [...]}``; ``request`` echoes the menu's
``prepare`` choice, so it never takes an old status for its new request). The menu
writes its choice to ``choice.json.part`` and renames it; the app renames it away
before reading it.

Exit code: 1 if the app itself failed (the menu, a preparation) or a run failed on its
own (not one the user ended: from the menu or by closing its window, a drive is
recorded ``ended_by_operator``, a scenario ``aborted``, "stopped by its user").
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from doraware.app.catalog import catalog
from doraware.core.config import REPO_ROOT, load_config

DRIVE_CONFIG = REPO_ROOT / "configs" / "drive.yaml"
LOG_LINES = 12          # lines of the preparation log shown in the menu


class Session:
    """The files shared with the simulator's menu."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.catalog = self.dir / "catalog.json"
        self.choice = self.dir / "choice.json"
        self.status = self.dir / "status.json"
        self.failures: List[str] = []         # what failed in the app itself (menu, preparation, a run)

    def write_catalog(self) -> None:
        _write_json(self.catalog, catalog())

    def take_choice(self) -> Optional[Dict[str, Any]]:
        """The menu's choice (removed once read), or None."""
        taken = self.choice.with_suffix(".taken")
        try:
            self.choice.replace(taken)          # atomic: a choice written meanwhile is not lost
        except FileNotFoundError:
            return None
        try:
            return json.loads(taken.read_text(encoding="utf-8"))
        except json.JSONDecodeError:            # the writer renames a complete file into place
            self.failures.append(f"unreadable menu choice: {taken.read_text(errors='replace')!r}")
            return None
        finally:
            taken.unlink(missing_ok=True)

    def overrides(self) -> List[str]:
        """Config overrides that give a run's window the menu behind Esc."""
        return [f"simulation.godot.menu={self.catalog}", f"simulation.godot.choice={self.choice}"]


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)                          # never a half-written file for the menu


class Preparation:
    """Prepares a world in a thread, reporting its log to ``status.json``."""

    def __init__(self, session: Session, world: str, prepare: Callable[[str, Callable[[str], None]], None],
                 request: Any = None):
        self.session, self.world, self.lines, self.request = session, world, [], request
        self.done = threading.Event()
        self.state = "running"
        self._write()
        self.thread = threading.Thread(target=self._run, args=(prepare,), daemon=True)
        self.thread.start()

    def _log(self, line: str) -> None:
        print(line, flush=True)
        self.lines = (self.lines + [str(line)])[-LOG_LINES:]
        self._write()

    def _run(self, prepare) -> None:
        try:
            prepare(self.world, self._log)
            self.state = "done"
        except Exception as e:                  # reported in the menu and the terminal, never hidden
            self._log(f"FAILED: {e}")
            self.state = "failed"
            self.session.failures.append(f"preparing {self.world} failed: {e}")
        self.session.write_catalog()
        self._write()
        self.done.set()

    def _write(self) -> None:
        _write_json(self.session.status, {"world": self.world, "request": self.request, "state": self.state,
                                          "log": self.lines})


def prepare_world(name: str, log: Callable[[str], None]) -> None:
    """``doraware world prepare <name> --force`` with its log to ``log``."""
    from doraware.worlds.cli import prepare
    if prepare(name, force=True, log=log) != 0:
        raise RuntimeError(f"world {name!r} could not be prepared (see the log)")


def godot_command(session: Session) -> List[str]:
    cfg = load_config()["simulation"]["godot"]
    binary = (REPO_ROOT / cfg["binary"]).resolve()
    project = (REPO_ROOT / cfg["project_dir"]).resolve()
    return [str(binary), "--path", str(project), "--",
            f"--menu={session.catalog}", f"--choice={session.choice}", f"--status={session.status}"]


def show_menu(session: Session, prepare=prepare_world, popen=subprocess.Popen) -> Optional[Dict[str, Any]]:
    """Shows the menu until it is closed; prepares the worlds asked for meanwhile.
    Returns the choice to run, or None (the window was closed)."""
    session.write_catalog()
    session.status.unlink(missing_ok=True)
    session.choice.unlink(missing_ok=True)
    log = open(session.dir / "menu.log", "w")
    proc = popen(godot_command(session), stdout=log, stderr=subprocess.STDOUT)
    job: Optional[Preparation] = None
    choice = None
    while True:
        c = session.take_choice()
        if c is not None:
            if c.get("action") == "prepare":
                if job is None or job.done.is_set():
                    job = Preparation(session, str(c.get("world", "")), prepare, c.get("request"))
                else:                           # the menu disables Prepare meanwhile: never expected
                    print(f"ignored: preparing {c.get('world')} while {job.world} is prepared", file=sys.stderr)
            else:
                choice = c
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    log.close()
    if proc.poll():                              # the menu failed: show why, never hide it
        print((session.dir / "menu.log").read_text(errors="replace")[-3000:], file=sys.stderr)
        session.failures.append(f"the menu exited with code {proc.poll()}")
    if job is not None and not job.done.is_set():
        print(f"waiting for the preparation of {job.world} to finish ...", flush=True)
        job.done.wait()
    choice = choice or session.take_choice()
    return None if choice is None or choice.get("action") == "prepare" else choice


def start_run(choice: Dict[str, Any], session: Session, overrides: List[str], out_root: Path,
              run=None) -> Optional[Dict[str, Any]]:
    """Runs a drive or a scenario chosen in the menu; returns its result."""
    if run is None:
        from doraware.evaluation.suite.runner import run_scenario as run
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if choice["action"] == "drive":
        sid = choice["world"] + (f"/{choice['spawn']}" if choice.get("spawn") else "")
        return run(sid, out_root / "drives" / stamp, list(overrides) + session.overrides(), gui=True,
                   config=DRIVE_CONFIG, wall_timeout=4 * 3600.0)
    if choice["action"] == "watch":
        config = REPO_ROOT / choice["config"] if choice.get("config") else None
        return run(choice["scenario"], out_root / "watch" / stamp,
                   list(overrides) + ["timing.realtime_factor=1.0"] + session.overrides(), gui=True, config=config)
    raise ValueError(f"unknown menu action {choice!r}")


def loop(first: Optional[Dict[str, Any]], session: Session, overrides: List[str], out_root: Path,
         menu=show_menu, run=None) -> Optional[Dict[str, Any]]:
    """Menu and runs until a window is closed; returns the last run's result."""
    choice, last = first or {"action": "menu"}, None
    while choice is not None:
        if choice.get("action") == "menu":
            choice = menu(session)
            continue
        session.choice.unlink(missing_ok=True)
        last = start_run(choice, session, overrides, out_root, run)
        if last is not None:
            print(json.dumps({k: last.get(k) for k in ("scenario_id", "passed", "outcome", "reasons", "run_dir")}),
                  flush=True)
        choice = session.take_choice()          # chosen in the run's menu (Esc) or "quit" (window closed)
        if choice is None:                      # the run ended on its own (goal, collision, time limit): the menu
            choice = {"action": "menu"}
            if last is None or not last.get("passed"):
                session.failures.append(f"run {last.get('scenario_id') if last else '?'} failed"
                                        f" ({last.get('outcome') if last else 'no result'})")
        elif choice.get("action") == "quit":
            choice = None
        # (a run the user ended, from the menu or by closing its window, is recorded as such:
        # a drive ended_by_operator, a scenario aborted "stopped by its user"; not an app failure)
    return last


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="doraware app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive", default=None, metavar="WORLD[/SPAWN]", help="start driving this world")
    ap.add_argument("--watch", default=None, metavar="SCENARIO", help="start watching this scenario")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.path=value (every run)")
    ap.add_argument("--out", default=None, help="run directories (default: results/)")
    a = ap.parse_args(argv)
    first = None
    if a.drive:
        from doraware.worlds.registry import require_world
        world, _, spawn = a.drive.partition("/")
        require_world(world)                    # a clear error before any window if it is not prepared
        first = {"action": "drive", "world": world, "spawn": spawn}
    elif a.watch:
        road = {s["id"]: s for s in catalog()["scenarios"]}.get(a.watch, {})
        first = {"action": "watch", "scenario": a.watch, "config": road.get("config", "")}
    with tempfile.TemporaryDirectory(prefix="doraware_app_") as tmp:
        session = Session(Path(tmp))
        session.write_catalog()
        loop(first, session, a.set, Path(a.out) if a.out else REPO_ROOT / "results")
    for f in session.failures:
        print(f"FAILED: {f}", file=sys.stderr)
    return 1 if session.failures else 0


if __name__ == "__main__":
    sys.exit(main())
