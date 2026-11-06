"""The app's loop: menu -> run -> (Esc menu) -> ...; preparing a world from the menu."""
import json
import time

import pytest

from doraware.app import main as app


@pytest.fixture()
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "catalog", lambda: {"worlds": [], "scenarios": []})
    s = app.Session(tmp_path)
    s.write_catalog()
    return s


def test_loop_runs_what_the_menus_choose_until_a_window_is_closed(session, tmp_path):
    menus, runs = [], []
    choices = iter([{"action": "drive", "world": "kamata", "spawn": "west_exit"}, None])

    def menu(s):
        menus.append(1)
        return next(choices)

    def run(sid, out, overrides, gui, config=None, wall_timeout=None):
        runs.append((sid, overrides, gui, config))
        if len(runs) == 1:                                   # Esc in the run: watch R3
            session.choice.write_text(json.dumps({"action": "watch", "scenario": "R3", "config": "configs/road.yaml"}))
        elif len(runs) == 2:                                 # Esc: back to the main menu
            session.choice.write_text(json.dumps({"action": "menu"}))
        return {"scenario_id": sid, "passed": True}
    last = app.loop(None, session, ["vehicle.x=1"], tmp_path / "out", menu=menu, run=run)
    assert len(menus) == 2 and [r[0] for r in runs] == ["kamata/west_exit", "R3"]
    drive, watch = runs
    assert drive[2] and drive[3] == app.DRIVE_CONFIG and "vehicle.x=1" in drive[1]
    assert f"simulation.godot.menu={session.catalog}" in drive[1]
    assert f"simulation.godot.choice={session.choice}" in drive[1]
    assert watch[3].name == "road.yaml" and "timing.realtime_factor=1.0" in watch[1]
    assert last == {"scenario_id": "R3", "passed": True}


def test_closing_a_run_window_ends_the_app_a_run_that_ends_returns_to_the_menu(session, tmp_path):
    runs, menus = [], []

    def run(sid, *a, **k):
        runs.append(sid)
        if len(runs) == 2:                                   # the user closes the second run's window
            session.choice.write_text(json.dumps({"action": "quit"}))
        return {"passed": True}                              # the first one ends on its own (goal reached)

    def menu(s):
        menus.append(1)
        return {"action": "watch", "scenario": "B2", "config": ""}
    app.loop({"action": "drive", "world": "kamata", "spawn": ""}, session, [], tmp_path, menu=menu, run=run)
    assert runs == ["kamata", "B2"] and len(menus) == 1


class _Window:
    """A menu window: writes the given choices on successive polls, then closes."""

    def __init__(self, session, script):
        self.session, self.script, self.polls = session, list(script), 0

    def poll(self):
        self.polls += 1
        if self.script:
            step = self.script.pop(0)
            if step is not None:
                self.session.choice.write_text(json.dumps(step))
            return None
        return 0


def test_the_menu_prepares_worlds_and_returns_the_choice(session, monkeypatch):
    prepared = []

    def prepare(name, log):
        log(f"preparing {name}")
        time.sleep(0.8)                             # still running when the window closes: waited for
        prepared.append(name)
    catalogs = []
    monkeypatch.setattr(app, "catalog", lambda: catalogs.append(1) or {"worlds": [], "scenarios": []})
    window = _Window(session, [{"action": "prepare", "world": "nishishinjuku", "request": 3}, None, None,
                               {"action": "drive", "world": "nishishinjuku", "spawn": "tocho_west"}])
    choice = app.show_menu(session, prepare=prepare, popen=lambda cmd, **kw: window)
    assert choice == {"action": "drive", "world": "nishishinjuku", "spawn": "tocho_west"}
    assert prepared == ["nishishinjuku"]
    status = json.loads(session.status.read_text())
    assert status == {"world": "nishishinjuku", "request": 3, "state": "done", "log": ["preparing nishishinjuku"]}
    assert session.failures == []
    assert len(catalogs) >= 2                       # rewritten after the preparation: the menu shows it prepared


def test_a_failed_preparation_is_reported(session):
    def prepare(name, log):
        raise RuntimeError("no network")
    window = _Window(session, [{"action": "prepare", "world": "kamata"}, None, None])
    assert app.show_menu(session, prepare=prepare, popen=lambda cmd, **kw: window) is None
    status = json.loads(session.status.read_text())
    assert status["state"] == "failed" and status["log"][-1] == "FAILED: no network"
    assert session.failures == ["preparing kamata failed: no network"]          # the app exits with 1


def test_doraware_without_a_command_starts_the_app(monkeypatch):
    from doraware import cli
    seen = []
    monkeypatch.setattr(app, "main", lambda argv: seen.append(argv) or 0)
    assert cli.main([]) == 0 and seen == [[]]
    assert cli.main(["--drive", "kamata"]) == 0 and seen[-1] == ["--drive", "kamata"]


class _Failing(_Window):
    def poll(self):
        return None if super().poll() is None else 3


def test_a_failed_menu_is_an_app_failure(session):
    assert app.show_menu(session, popen=lambda cmd, **kw: _Failing(session, [None])) is None
    assert session.failures == ["the menu exited with code 3"]


def test_a_prepare_left_pending_when_the_menu_closes_is_not_run(session):
    window = _Window(session, [])
    original = session.take_choice
    calls = []

    def take():                                  # the menu asks and closes before the app saw the request
        calls.append(1)
        if len(calls) == 1:
            session.choice.write_text(json.dumps({"action": "prepare", "world": "kamata"}))
            return None
        return original()
    session.take_choice = take
    assert app.show_menu(session, prepare=lambda n, log: None, popen=lambda cmd, **kw: window) is None
    assert len(calls) == 2


def test_only_runs_that_fail_on_their_own_are_app_failures(session, tmp_path):
    results = iter([{"scenario_id": "B2", "passed": False, "outcome": "aborted"},          # the user ends it
                    {"scenario_id": "B3", "passed": False, "outcome": "collision"}])       # ends on its own

    def run(sid, *a, **k):
        r = next(results)
        if r["scenario_id"] == "B2":
            session.choice.write_text(json.dumps({"action": "watch", "scenario": "B3", "config": ""}))
        return r
    menus = iter([None])
    app.loop({"action": "watch", "scenario": "B2", "config": ""}, session, [], tmp_path,
             menu=lambda s: next(menus), run=run)
    assert session.failures == ["run B3 failed (collision)"]


def test_the_exit_code_reports_app_failures(monkeypatch, tmp_path):
    def loop(first, session, *a, **k):
        session.failures.append("the menu exited with code 1")
    monkeypatch.setattr(app, "loop", loop)
    monkeypatch.setattr(app, "catalog", lambda: {"worlds": [], "scenarios": []})
    assert app.main(["--out", str(tmp_path)]) == 1
    monkeypatch.setattr(app, "loop", lambda *a, **k: None)
    assert app.main(["--out", str(tmp_path)]) == 0


def test_a_choice_is_taken_once_and_atomically(session):
    session.choice.write_text(json.dumps({"action": "menu"}))
    assert session.take_choice() == {"action": "menu"}
    assert session.take_choice() is None and not session.choice.with_suffix(".taken").exists()


def test_the_catalog_offers_the_town_scenarios_once_the_town_is_prepared(tmp_path, monkeypatch):
    from doraware.app.catalog import scenarios
    from doraware.worlds.cli import prepare
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert not [s for s in scenarios() if s["source"] == "town"]
    assert prepare("town") == 0
    town = {s["id"]: s["config"] for s in scenarios() if s["source"] == "town"}
    assert town["T1"] == "configs/town.yaml" and town["P3"] == "configs/town_parking.yaml" and len(town) == 7
