"""Test helpers: write a recording.mcap from messages; a route request on a small
generated town (lane map, route, start and goal)."""
from __future__ import annotations

import json

import numpy as np
from mcap.writer import Writer

from doraware.interfaces import codec


def write_mcap(path, msgs) -> None:
    """``msgs``: (topic, message) pairs in time order, written as the recorder does (JSON)."""
    with open(path, "wb") as f:
        w = Writer(f)
        w.start(profile="", library="test")
        schemas, chans = {}, {}
        for topic, m in msgs:
            name = type(m).__name__
            if name not in schemas:
                schemas[name] = w.register_schema(name=name, encoding="jsonschema",
                                                  data=json.dumps(codec.json_schema(type(m))).encode())
            if topic not in chans:
                chans[topic] = w.register_channel(topic=topic, message_encoding="json", schema_id=schemas[name])
            st = int(m.header.stamp)
            w.add_message(chans[topic], log_time=st, publish_time=st, data=codec.dumps_json(m))
        w.finish()


def town_request(turn: str = "straight", start_y: float = 5.375):
    """A PlanningRequest through a signalised junction of a small generated town (as
    tests/unit/planning/test_lane_follow.py's planner)."""
    from doraware.evaluation.scenarios.road import RoadScenarios
    from doraware.core.config import load_config
    from doraware.evaluation.scenarios.town import plan_route
    from doraware.interfaces import PlanningRequest, Route
    from doraware.maps.plugins.traffic_lanes import lane_map_from_traffic
    from doraware.worlds.plugins.town.layout import build_layout
    from doraware.worlds.plugins.town.network import build_network, to_json
    from doraware.worlds.plugins.town.params import TownParams
    p = TownParams.parse({"grid_x": [-120, 0, 120], "grid_y": [-120, 0, 120], "arterial_x": [], "arterial_y": [1],
                          "attribution": ["test"]})
    net = build_network(p)
    traffic = to_json(net, build_layout(net).walkways_json())
    lanes = lane_map_from_traffic(traffic)
    route, start, goal = plan_route(traffic, lanes, (-80.0, start_y), [turn])
    b = RoadScenarios().build("R1", 42, load_config(path="configs/road.yaml"))
    return PlanningRequest(request_id="t", start=start, goal=goal, map=b.request.map, vehicle=b.request.vehicle,
                           lanes=lanes, route=Route(lane_ids=np.asarray(route, dtype=np.int64)))
