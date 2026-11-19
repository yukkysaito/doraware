"""Simulated traffic (NPC vehicles and pedestrians) on a world's lane graph: plain
Python, stepped by the sim bridge (``simulation/node.py``); see ``model.py``."""
from __future__ import annotations

import math

from doraware.interfaces import SimulationScene, VehicleParameters, VehicleState


def ego_box(state: VehicleState, vp: VehicleParameters):
    """The ego vehicle's box (centre, size, speed, yaw rate, steering curvature) from its base_link state."""
    from doraware.simulation.traffic.model import Ego
    x, y, yaw = state.pose.xyyaw()
    fwd = (vp.wheel_base + vp.front_overhang - vp.rear_overhang) / 2.0
    left = (vp.left_overhang - vp.right_overhang) / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    return Ego(x + c * fwd - s * left, y + s * fwd + c * left, yaw,
               vp.wheel_base + vp.front_overhang + vp.rear_overhang,
               vp.wheel_tread + vp.left_overhang + vp.right_overhang, state.speed, float(state.twist.angular.z),
               math.tan(state.steering_angle) / vp.wheel_base)


def make_traffic(scene: SimulationScene, weather: str = "clear"):
    """The traffic of a scene: its world's lane graph with the scene's counts (also none:
    the signals still run), placed clear of the ego vehicle's start; a city model's lane graph
    (worlds/plugins/plateau/lanes.py) with the walkways of its sidewalks. None without a world
    with a lane graph; asking for traffic in one without is an error. ``weather``
    (``simulation.environment.weather``): in rain and fog the drivers take more care."""
    from doraware.interfaces import Pose
    from doraware.simulation.traffic.model import TrafficModel
    from doraware.simulation.traffic.network import load_network
    from doraware.worlds.registry import require_world
    wants = scene.traffic_vehicles > 0 or scene.traffic_pedestrians > 0
    if not scene.world:
        if wants:
            raise ValueError("traffic needs a world with a lane graph (SimulationScene.world)")
        return None
    directory, manifest = require_world(scene.world)
    if manifest.traffic:
        net = load_network(directory / manifest.traffic)
        if not net.walkways.edges and manifest.surfaces and manifest.ground:
            from doraware.simulation.traffic.city import sidewalk_network   # a city model's lane graph: its
            net.walkways = sidewalk_network(directory / manifest.surfaces,  # people on the sidewalks,
                                            directory / manifest.ground,    # off the lanes
                                            [ln.points for ln in net.lanes]).walkways
    elif scene.traffic_pedestrians > 0 and scene.traffic_vehicles == 0 and manifest.surfaces and manifest.ground:
        from doraware.simulation.traffic.city import sidewalk_network   # a city model: people on its sidewalks
        net = sidewalk_network(directory / manifest.surfaces, directory / manifest.ground)
    else:
        if wants:
            raise ValueError(f"world {scene.world!r} has no lane graph for traffic (a city model with sidewalks "
                             "takes pedestrians only: simulation.traffic.vehicles=0)")
        return None
    start = VehicleState(pose=Pose.from_xyyaw(scene.initial_pose.x, scene.initial_pose.y, scene.initial_pose.yaw))
    g, s0 = scene.goal_pose, scene.initial_pose
    goal = (g.x, g.y) if math.hypot(g.x - s0.x, g.y - s0.y) > 1e-6 else None    # (equal to the start: none)
    return TrafficModel(net, scene.traffic_vehicles, scene.traffic_pedestrians, scene.traffic_seed,
                        ego_box(start, scene.vehicle), weather=weather, street_parked=scene.traffic_street_parked,
                        goal=goal, lot_walk=float(getattr(scene, "traffic_lot_walk", 0.0)))
