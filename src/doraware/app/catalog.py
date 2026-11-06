"""What the menu offers: the defined worlds (prepared or not, spawn points, the data
and its terms) and the scenarios that can be watched. Written as JSON for the
simulator's menu (``simulator/godot/scripts/gui/menu.gd``)."""
from __future__ import annotations

from typing import Any, Dict, List

from doraware.core.config import REPO_ROOT
from doraware.worlds.registry import available_worlds, load_definition, prepared_world

ROAD_CONFIG = "configs/road.yaml"
TOWN_CONFIG = "configs/town.yaml"
TOWN_PARKING_CONFIG = "configs/town_parking.yaml"


def worlds() -> List[Dict[str, Any]]:
    out = []
    for name in available_worlds():
        d = load_definition(name)
        src = d.get(d.get("source", ""), {}) or {}
        data = src.get("dataset", {}) or {}
        m = prepared_world(name)
        out.append({"name": name, "title": d["title"], "prepared": m is not None,
                    "spawns": [s["name"] for s in d.get("spawn_points", [])],
                    "generated": not data,           # made on this computer (no data to download)
                    "dataset": data.get("title", ""), "terms": data.get("terms", ""), "url": data.get("url", ""),
                    "attribution": list(m.attribution) if m is not None else []})
    return out


def scenarios() -> List[Dict[str, Any]]:
    from doraware.evaluation.scenarios.parking import fixed_scenario_ids
    from doraware.evaluation.scenarios.road import descriptions
    out = [{"id": sid, "source": "parking", "title": f"Parking {sid}", "config": ""} for sid in fixed_scenario_ids()]
    out += [{"id": sid, "source": "road", "title": f"{sid}: {text}", "config": ROAD_CONFIG}
            for sid, text in descriptions().items()]
    if prepared_world("town") is not None:          # the town's scenarios need the generated town
        from doraware.evaluation.scenarios.town import ROUTES
        from doraware.evaluation.scenarios.town_parking import SCENES
        out += [{"id": sid, "source": "town", "title": f"{sid}: {r[0]}", "config": TOWN_CONFIG}
                for sid, r in sorted(ROUTES.items())]
        out += [{"id": sid, "source": "town", "title": f"{sid}: parking, {s[0][0].lower()}{s[0][1:]}",
                 "config": TOWN_PARKING_CONFIG} for sid, s in sorted(SCENES.items())]
    return out


def catalog() -> Dict[str, Any]:
    return {"version": 1, "worlds": worlds(), "scenarios": scenarios(), "repo": str(REPO_ROOT)}
