"""What an end-to-end driving policy observes at a planner tick.

The e2e planner builds it online (``observe``) and ``doraware dataset export``
writes the same fields into each sample (``Observation.from_sample`` reads them
back with the sensor files), both with the functions here, so a policy trained on
exported samples sees exactly the inputs it gets in closed loop.

Frames: the **ego frame** is base_link (x forward, y left, z up) at the tick.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROUTE_STEP = 1.0          # [m] spacing of the route points
ROUTE_LENGTH = 60.0       # [m] route ahead in an observation


@dataclass
class Observation:
    t: float                                   # [s, sim]
    speed: float                               # [m/s] signed
    steering: float                            # [rad] front wheel angle
    acceleration: float                        # [m/s^2]
    route: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    """(n, 2) the route centreline ahead in the ego frame, ROUTE_STEP apart along it, from
    the projection of base_link; ends at the goal (shorter near it)."""
    goal: float = math.inf                     # [m] along the route from base_link's projection to the goal
    lights: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    """(m, 2) the stop lines ahead on the route whose light state is known: distance along
    the route from base_link's projection [m] and ``TrafficLightState``."""
    lidar: Optional[np.ndarray] = None         # (N, 3) float32 returns in the ego frame (no labels)
    radar: Optional[np.ndarray] = None
    """(N, 4) float32 radar detections: x, y, z in the ego frame and the range rate [m/s] (no labels)."""
    camera: Optional[bytes] = None             # the front camera's JPEG
    objects: Optional[List[Dict[str, Any]]] = None   # ground truth (privileged), ego frame, ``objects_in_ego``
    vehicle: Dict[str, float] = field(default_factory=dict)
    """The ego vehicle's size (``vehicle_size``): ``front`` / ``rear`` [m] from base_link to the
    bumpers, ``width``, ``wheel_base``."""

    def to_json(self) -> Dict[str, Any]:
        """The fields a dataset sample stores inline (the sensors go to files)."""
        return {"route": np.round(self.route, 3).tolist(), "goal": None if math.isinf(self.goal) else self.goal,
                "lights_ahead": self.lights.tolist()}

    @classmethod
    def from_sample(cls, sample: Dict[str, Any], root: Path, lidar_mount: Sequence[float] = (0.0, 0.0, 0.0),
                    load_camera: bool = False, vehicle: Optional[Dict[str, float]] = None,
                    radar_mount: Sequence[float] = (0.0, 0.0, 0.0)) -> "Observation":
        """An exported sample (``samples.jsonl`` line of the dataset directory ``root``; the
        run's ``meta.json`` has the sensor mounts and the vehicle size)."""
        ego = sample["ego"]
        goal = sample.get("goal")
        obs = cls(t=float(sample["t"]), speed=float(ego["speed"]), steering=float(ego["steering"]),
                  acceleration=float(ego["acceleration"]),
                  route=np.asarray(sample.get("route") or np.zeros((0, 2)), float).reshape(-1, 2),
                  goal=math.inf if goal is None else float(goal),
                  lights=np.asarray(sample.get("lights_ahead") or np.zeros((0, 2)), float).reshape(-1, 2),
                  objects=sample.get("objects"), vehicle=dict(vehicle or {}))
        if sample.get("lidar"):
            obs.lidar = lidar_to_ego(np.load(Path(root) / sample["lidar"])["xyz"], lidar_mount)
        if sample.get("radar"):
            z = np.load(Path(root) / sample["radar"])
            obs.radar = radar_to_ego(z["range"], z["azimuth"], z["elevation"], z["range_rate"], radar_mount)
        if load_camera and sample.get("camera"):
            obs.camera = (Path(root) / sample["camera"]).read_bytes()
        return obs


def lidar_to_ego(xyz: np.ndarray, mount: Sequence[float]) -> np.ndarray:
    """Sensor-frame points (x forward, y left, z up; the sensor mounted level, facing
    forward) -> the ego frame."""
    return (np.asarray(xyz, np.float32).reshape(-1, 3) + np.asarray(mount[:3], np.float32)).astype(np.float32)


def radar_to_ego(rng, azimuth, elevation, range_rate, mount: Sequence[float]) -> np.ndarray:
    """Sensor-frame polar detections (the sensor mounted level, facing forward) -> (N, 4)
    float32: x, y, z in the ego frame and the range rate."""
    r, a, e = (np.asarray(v, np.float64) for v in (rng, azimuth, elevation))
    m = np.asarray(mount[:3], np.float64)
    xyz = np.stack([r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)], 1) + m
    return np.column_stack([xyz, np.asarray(range_rate, np.float64)]).astype(np.float32).reshape(-1, 4)


def to_ego(x: float, y: float, yaw: float, px, py):
    """Map points -> the ego frame of the pose (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = np.asarray(px, float) - x, np.asarray(py, float) - y
    return c * dx + s * dy, -s * dx + c * dy


def route_ahead(path, x: float, y: float, yaw: float) -> tuple:
    """(route points (n, 2) in the ego frame, distance to the goal [m]) for a dense route
    centreline ``path`` (``s``, ``x``, ``y`` arrays; ends at the goal)."""
    s0 = float(path.project_s(x, y))
    end = float(path.s[-1])
    ss = np.arange(s0, min(s0 + ROUTE_LENGTH, end) + 1e-9, ROUTE_STEP)
    if ss[-1] < min(s0 + ROUTE_LENGTH, end) - 1e-6:
        ss = np.append(ss, min(s0 + ROUTE_LENGTH, end))       # the goal itself
    ex, ey = to_ego(x, y, yaw, np.interp(ss, path.s, path.x), np.interp(ss, path.s, path.y))
    return np.stack([ex, ey], 1), end - s0


def lights_ahead(path, stop_lines: Sequence[tuple], lights: Optional[Dict[int, int]], x: float, y: float) -> np.ndarray:
    """(m, 2) [distance along the route from base_link's projection, state] of the stop
    lines ``(lane id, x, y)`` (ends of route lanes) ahead whose light state is known."""
    if not lights:
        return np.zeros((0, 2))
    s0, end = float(path.project_s(x, y)), float(path.s[-1])
    out = []
    for lid, lx, ly in stop_lines:
        state = lights.get(int(lid))
        if state is None:
            continue
        s_line = float(path.project_s(lx, ly))
        if s_line >= s0 - 5.0 and s_line < end - 1e-6:            # just passed ones too (a long car is still in it)
            out.append((s_line - s0, float(state)))
    return np.asarray(sorted(out), float).reshape(-1, 2)


def objects_in_ego(o, x: float, y: float, yaw: float) -> List[Dict[str, Any]]:
    """Ground truth ``PerceivedObjects`` in the ego frame of (x, y, yaw), as dataset dicts."""
    if o is None or not len(o.object_id):
        return []
    ex, ey = to_ego(x, y, yaw, o.x, o.y)
    vx, vy = to_ego(0.0, 0.0, yaw, o.velocity_x, o.velocity_y)
    return [{"id": int(o.object_id[i]), "class": int(o.classification[i]),
             "x": float(ex[i]), "y": float(ey[i]), "z": float(o.z[i]),
             "yaw": float((o.yaw[i] - yaw + math.pi) % (2 * math.pi) - math.pi),
             "length": float(o.length[i]), "width": float(o.width[i]),
             "height": float(o.height[i]), "vx": float(vx[i]), "vy": float(vy[i])}
            for i in range(len(o.object_id))]


def stop_lines_of(lanes, route) -> List[tuple]:
    """(lane id, x, y) of the end of every route lane (where a light may stop the vehicle)."""
    out = []
    for lid in route.lane_ids:
        c = lanes.centerline(lanes.index_of(int(lid)))
        out.append((int(lid), float(c[-1, 0]), float(c[-1, 1])))
    return out


def vehicle_size(vp) -> Dict[str, float]:
    """``VehicleParameters`` -> the ``Observation.vehicle`` fields."""
    return {"front": float(vp.wheel_base + vp.front_overhang), "rear": float(vp.rear_overhang),
            "width": float(vp.vehicle_width), "wheel_base": float(vp.wheel_base)}


def observe(t: float, state, path, stop_lines, lights: Optional[Dict[int, int]] = None,
            lidar=None, lidar_mount: Sequence[float] = (0.0, 0.0, 0.0), camera=None, objects=None,
            vehicle: Optional[Dict[str, float]] = None, radar=None,
            radar_mount: Sequence[float] = (0.0, 0.0, 0.0)) -> Observation:
    """The observation at sim time ``t`` from the vehicle state, the dense route path and
    the latest messages (``PointCloud``, ``CameraImage``, ``PerceivedObjects``, ``RadarScan``;
    None when absent)."""
    x, y, yaw = state.pose.xyyaw()
    route, goal = route_ahead(path, x, y, yaw)
    obs = Observation(t=t, speed=float(state.speed), steering=float(state.steering_angle),
                      acceleration=float(state.acceleration.x), route=route, goal=goal,
                      lights=lights_ahead(path, stop_lines, lights, x, y), vehicle=dict(vehicle or {}))
    if lidar is not None:
        obs.lidar = lidar_to_ego(np.stack([lidar.x, lidar.y, lidar.z], 1), lidar_mount)
    if radar is not None:
        obs.radar = radar_to_ego(radar.range, radar.azimuth, radar.elevation, radar.range_rate, radar_mount)
    if camera is not None:
        obs.camera = camera.data.astype(np.uint8).tobytes()
    if objects is not None:
        obs.objects = objects_in_ego(objects, x, y, yaw)
    return obs
