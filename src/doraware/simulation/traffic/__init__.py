"""Simulated traffic (NPC vehicles and pedestrians) on a world's lane graph: plain
Python, stepped by the sim bridge (``simulation/node.py``); see ``model.py``."""
from __future__ import annotations

import math

from doraware.interfaces import SimulationScene, VehicleParameters, VehicleState


def ego_box(state: VehicleState, vp: VehicleParameters):
    """The ego vehicle's box (centre, size, speed) from its base_link state."""
    from doraware.simulation.traffic.model import Ego
    x, y, yaw = state.pose.xyyaw()
    fwd = (vp.wheel_base + vp.front_overhang - vp.rear_overhang) / 2.0
    left = (vp.left_overhang - vp.right_overhang) / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    return Ego(x + c * fwd - s * left, y + s * fwd + c * left, yaw,
               vp.wheel_base + vp.front_overhang + vp.rear_overhang,
               vp.wheel_tread + vp.left_overhang + vp.right_overhang, state.speed)


def make_traffic(scene: SimulationScene):
    """The traffic of a scene (None without any): its world's lane graph with the scene's
    counts, placed clear of the ego vehicle's start."""
    if scene.traffic_vehicles <= 0 and scene.traffic_pedestrians <= 0:
        return None
    from doraware.interfaces import Pose
    from doraware.simulation.traffic.model import TrafficModel
    from doraware.simulation.traffic.network import load_network
    from doraware.worlds.registry import require_world
    if not scene.world:
        raise ValueError("traffic needs a world with a lane graph (SimulationScene.world)")
    directory, manifest = require_world(scene.world)
    if not manifest.traffic:
        raise ValueError(f"world {scene.world!r} has no lane graph for traffic")
    start = VehicleState(pose=Pose.from_xyyaw(scene.initial_pose.x, scene.initial_pose.y, scene.initial_pose.yaw))
    return TrafficModel(load_network(directory / manifest.traffic), scene.traffic_vehicles,
                        scene.traffic_pedestrians, scene.traffic_seed, ego_box(start, scene.vehicle))
