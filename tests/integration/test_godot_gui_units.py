"""GDScript unit tests of the GUI (keyboard operator, camera mouse controls, runtime glTF loading of buildings, roads and the
painted terrain), run headless."""
import subprocess
import sys

import pytest

from doraware.core.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "tests" / "unit" / "worlds"))
import plateau_fixture as fx  # noqa: E402

pytestmark = pytest.mark.godot


def test_gui_units(tmp_path, monkeypatch):
    from doraware.worlds.plugins.plateau.source import PlateauSource
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    d = fx.definition(fx.make_archive(tmp_path))
    m = PlateauSource(d["plateau"], d).prepare(tmp_path / "world", log=lambda s: None)
    glb = tmp_path / "world" / [layer.file for layer in m.layers if layer.kind == "buildings"][0]
    roads = tmp_path / "world" / [layer.file for layer in m.layers if layer.kind == "roads"][0]
    terrain = tmp_path / "world" / [layer.file for layer in m.layers if layer.kind == "terrain"][0]
    out = subprocess.run([str(REPO_ROOT / "tools" / "godot"), "--headless", "--path",
                          str(REPO_ROOT / "simulator" / "godot"), "--script", "res://tests/test_gui_units.gd", "--",
                          f"--glb={glb}", f"--roads={roads}", f"--terrain={terrain}"], capture_output=True, text=True, timeout=120)
    log = out.stdout + out.stderr
    errors = [line for line in log.splitlines() if "SCRIPT ERROR" in line or line.startswith("ERROR:")]
    assert out.returncode == 0 and not errors and "PASS" in out.stdout, log[-3000:]
