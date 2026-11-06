"""The README states the source of every built-in world exactly as its definition does
(PLATEAU site policy: source and modification must be stated); generated worlds have
no dataset, only their credit line."""
from doraware.core.config import REPO_ROOT
from doraware.worlds.registry import available_worlds, load_definition


def test_every_world_attribution_and_dataset_is_in_the_readme():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    worlds = [w for w in available_worlds() if (REPO_ROOT / "data" / "worlds" / f"{w}.yaml").is_file()]
    assert worlds
    for w in worlds:
        d = load_definition(w)
        source = d[d["source"]]
        if "dataset" in source:
            assert source["dataset"]["url"] in readme, w
        for line in source["attribution"]:
            assert line in readme, (w, line)
