"""A prepared (hand-written) world end to end in Python: the CLI, the city
scenario source and the simulator's reset request."""
import yaml

import plateau_fixture as fx  # noqa: E402 (tests/unit/worlds is on sys.path)
import pytest

import doraware.simulation.plugins.godot.frame as gf
from doraware.core.config import load_config
from doraware.evaluation.scenarios.bundle import FREE_DRIVE
from doraware.evaluation.scenarios.city import CityScenarios
from doraware.interfaces import Gear, TurnIndicator
from doraware.worlds.cli import prepare
from doraware.worlds.registry import available_worlds, require_world


@pytest.fixture()
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DORAWARE_WORLDS_PATH", str(tmp_path / "defs"))
    d = fx.definition(fx.make_archive(tmp_path))
    (tmp_path / "defs").mkdir()
    (tmp_path / "defs" / "testworld.yaml").write_text(yaml.safe_dump({k: v for k, v in d.items() if k != "name"}))
    return d


def test_unprepared_worlds_are_reported(world):
    assert "testworld" in available_worlds() and "kamata" in available_worlds()
    with pytest.raises(RuntimeError, match="doraware world prepare testworld"):
        require_world("testworld")


def test_city_scenario_and_reset_request(world, capsys):
    assert prepare("testworld") == 0
    assert "attribution" in capsys.readouterr().out
    b = CityScenarios().build("testworld", 0, load_config())
    assert b.scenario_id == "testworld/road" and b.expected.scenario_class == FREE_DRIVE
    assert b.scene.world == "testworld" and b.scene.goal_pose == b.scene.initial_pose
    assert b.scene.map_xmin <= -20 and b.scene.map_xmax >= 40
    with pytest.raises(ValueError, match="no spawn point"):
        CityScenarios().build("testworld/nowhere", 0, load_config())
    req = gf.reset_request(b.scene, {}, 100.0, 0, world=gf.world_request(*require_world("testworld")),
                           keyboard_operator=True)
    w = req["scene"]["world"]
    assert "goal" not in req["scene"] and req["keyboard_operator"] is True    # free drive: no goal shown
    assert [layer["kind"] for layer in w["layers"]] == ["buildings", "terrain", "roads", "bridges"]
    assert all(layer["file"].startswith("/") for layer in w["layers"]) and w["ground"].startswith("/")
    buildings = [wall for wall in w["walls"] if wall["closed"]]
    assert len(buildings) == 2                                               # the canopy has no walls
    assert min(p[1] for wall in buildings for p in wall["points"]) == pytest.approx(-13.0, abs=0.05)  # Z = -map y
    for wall in buildings:                                                   # from below the base to the top
        base = fx.BASE - 2.5
        assert wall["bottom"] == pytest.approx([base - gf.WALL_BELOW] * len(wall["points"]), abs=1e-3)
        assert min(wall["top"]) >= base + gf.WALL_MIN_HEIGHT - 1e-3
    barriers = [wall for wall in w["walls"] if not wall["closed"]]           # bridge sides, expressway
    assert barriers and all(len(b["points"]) == len(b["bottom"]) == len(b["top"]) for b in barriers)
    assert w["attribution"] == ["test data, no attribution needed"] and w["estimated"] is True


def test_operator_from_a_state_reply():
    assert gf.state_to_operator({"time": 1.0}) is None
    op = gf.state_to_operator({"time": 1.5, "operator": {
        "steering": 0.25, "accelerator": 0.5, "brake": 0.0, "gear": 4, "turn_indicator": 1,
        "hazard_lights": True, "active": True, "device": "keyboard"}})
    assert op.header.stamp == 1_500_000_000 and op.steering == 0.25 and op.gear == Gear.DRIVE
    assert op.turn_indicator == TurnIndicator.LEFT and op.hazard_lights and op.active and op.device == "keyboard"


def test_bad_spawn_points_are_refused_at_prepare_and_at_drive(world, tmp_path):
    import yaml as y
    from doraware.worlds.registry import definition_path
    p = definition_path("testworld")
    d = y.safe_load(p.read_text())
    good = d["spawn_points"]
    d["spawn_points"] = [{"name": "sidewalk", "x": 0.0, "y": 5.0, "yaw": 0.0}]
    p.write_text(y.safe_dump(d))
    assert prepare("testworld") == 1
    with pytest.raises(RuntimeError, match="not prepared"):                 # a failed check leaves no world
        require_world("testworld")
    d["spawn_points"] = good
    p.write_text(y.safe_dump(d))
    assert prepare("testworld") == 0
    d["spawn_points"] = good + [{"name": "inside", "x": 7.0, "y": 7.0, "yaw": 0.0}]   # edited afterwards
    p.write_text(y.safe_dump(d))
    with pytest.raises(ValueError, match="drivable"):
        CityScenarios().build("testworld/inside", 0, load_config())


def test_worlds_prepared_by_an_older_doraware_are_prepared_again(world):
    import json as j
    from doraware.worlds.registry import prepared_world, world_dir
    assert prepare("testworld") == 0
    mp = world_dir("testworld") / "manifest.json"
    d = j.loads(mp.read_text())
    d["format"] = 1
    mp.write_text(j.dumps(d))
    assert prepared_world("testworld") is None
    with pytest.raises(RuntimeError, match="--force"):
        require_world("testworld")
    assert prepare("testworld") == 0 and prepared_world("testworld") is not None     # rebuilt without --force
