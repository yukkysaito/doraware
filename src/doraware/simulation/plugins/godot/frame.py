"""Explicit map <-> Godot frame conversions (docs/architecture.md §5).

This module is the *only* place where the two frames meet.

* ``map``: x east, y north, z up, yaw CCW about +z.
* Godot (Y up): ``X_g = x``, ``Y_g = z``, ``Z_g = -y``; rotation about +Y_g
  (``rot_y``) equals map yaw.
* Vehicle local axes in Godot: +X forward, +Y up, -Z left. Hence a vector in
  base_link (x fwd, y left, z up) maps to Godot local ``(x, z, -y)``.
* Steering angle and yaw rate are scalars about the vertical axis with the
  same sign in both frames (+ = CCW / left).
* World meshes (worlds/manifest.py) are written in these Godot / glTF axes by
  the world sources (``worlds.mesh.map_to_godot``, the same mapping); the
  world's collision footprints are converted here.

Pure functions, no Godot or Dora imports.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from doraware.core.geometry import wrap_angle
from doraware.interfaces import (CameraImage, Gear, Header, LaneMap, OperatorInput, PerceivedObjects, PointCloud, Pose,
                                 RadarScan,
                                 Quaternion,
                                 SimulationScene,
                                 TurnIndicator, Twist,
                                 Vector3,
                                 VehicleParameters, VehicleSignalCommand, VehicleSignalStatus, VehicleState,
                                 to_ns)


def _wrap(a: float) -> float:
    """Wrap to [-pi, pi), leaving in-range values bit-exact."""
    a = float(a)
    return a if -math.pi <= a < math.pi else float(wrap_angle(a))


def camera_pose(pose) -> list:
    """A camera pose [x, y, z, yaw_deg, pitch_deg] (map frame; yaw counter-clockwise from +x, pitch
    up) -> Godot [X, Y, Z, rot_y, rot_x] (a Godot camera looks along its -Z)."""
    x, y, z, yaw, pitch = (float(v) for v in pose)
    return [x, z, -y, _wrap(math.radians(yaw) - math.pi / 2.0), math.radians(pitch)]


# ------------------------------------------------------------------ points / poses
def map_to_godot_point(x: float, y: float) -> Tuple[float, float]:
    """Map (x, y) -> Godot (X, Z) on the ground plane."""
    return float(x), float(-y)


def godot_to_map_point(gx: float, gz: float) -> Tuple[float, float]:
    return float(gx), float(-gz)


def map_to_godot_pose(x: float, y: float, yaw: float) -> Dict[str, float]:
    """base_link pose in map -> Godot body pose ``{"x", "z", "rot_y"}`` (rear axle)."""
    gx, gz = map_to_godot_point(x, y)
    return {"x": gx, "z": gz, "rot_y": _wrap(yaw)}


def godot_to_map_pose(gx: float, gz: float, rot_y: float) -> Tuple[float, float, float]:
    x, y = godot_to_map_point(gx, gz)
    return x, y, _wrap(rot_y)


def map_to_godot_polyline(points: Iterable[Sequence[float]]) -> List[List[float]]:
    """[(x, y), ...] (map) -> [[X, Z], ...] (Godot)."""
    return [list(map_to_godot_point(p[0], p[1])) for p in points]


# ------------------------------------------------------------------ vectors
def base_link_to_godot_local(v: Sequence[float]) -> Tuple[float, float, float]:
    """Vector in base_link (x fwd, y left, z up) -> Godot vehicle local (X fwd, Y up, Z right)."""
    return float(v[0]), float(v[2]), float(-v[1])


def godot_local_to_base_link(v: Sequence[float]) -> Tuple[float, float, float]:
    """Godot vehicle-local vector (X fwd, Y up, -Z left) -> base_link (x, y, z)."""
    return float(v[0]), float(-v[2]), float(v[1])


def map_to_godot_vector(v: Sequence[float]) -> Tuple[float, float, float]:
    """World vector map (x, y, z) -> Godot world (X, Y, Z)."""
    return float(v[0]), float(v[2]) if len(v) > 2 else 0.0, float(-v[1])


def godot_to_map_vector(v: Sequence[float]) -> Tuple[float, float, float]:
    return float(v[0]), float(-v[2]), float(v[1])


def vehicle_to_map(x: float, y: float, yaw: float, px: float, py: float) -> Tuple[float, float]:
    """Point (px, py) in base_link of a vehicle at map pose (x, y, yaw) -> map."""
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * px - s * py, y + s * px + c * py


def godot_vehicle_to_world(gx: float, gz: float, rot_y: float, lx: float, lz: float) -> Tuple[float, float]:
    """Point (lx, lz) in Godot vehicle local axes -> Godot world (X, Z).
    Rotation about +Y by rot_y: X' = X cos + Z sin, Z' = -X sin + Z cos."""
    c, s = math.cos(rot_y), math.sin(rot_y)
    return gx + c * lx + s * lz, gz - s * lx + c * lz


# ------------------------------------------------------------------ scene
def obstacle_boxes(scene: SimulationScene) -> List[Dict[str, float]]:
    """Scene obstacle rectangles (map, center/yaw/length along yaw/width) -> Godot boxes."""
    out = []
    for cx, cy, yaw, length, width in zip(scene.obstacles_cx, scene.obstacles_cy, scene.obstacles_yaw,
                                          scene.obstacles_length, scene.obstacles_width):
        p = map_to_godot_pose(cx, cy, yaw)
        out.append({"x": p["x"], "z": p["z"], "rot_y": p["rot_y"], "length": float(length),
                    "width": float(width), "height": float(scene.obstacle_height)})
    return out


def actor_specs(scene: SimulationScene) -> List[Dict]:
    """Scene actors (map) -> Godot actors ``{id, cls, length, width, height,
    waypoints: [[t, X, Z, rot_y], ...]}`` sorted by time (the motion model of
    ``doraware.simulation.actors`` is applied on the Godot side)."""
    from doraware.simulation.actors import actor_waypoints
    out = []
    for i in range(len(scene.actor_id)):
        wps = []
        for t, x, y, yaw in actor_waypoints(scene, i):
            p = map_to_godot_pose(x, y, yaw)
            wps.append([float(t), p["x"], p["z"], p["rot_y"]])
        out.append({"id": int(scene.actor_id[i]), "cls": int(scene.actor_class[i]),
                    "length": float(scene.actor_length[i]), "width": float(scene.actor_width[i]),
                    "height": float(scene.actor_height[i]), "waypoints": wps})
    return out


def map_bounds_to_godot(xmin: float, xmax: float, ymin: float, ymax: float) -> List[float]:
    """Map bounds -> ``[xmin, xmax, zmin, zmax]`` in Godot (z = -y)."""
    return [float(xmin), float(xmax), float(-ymax), float(-ymin)]


def vehicle_params_dict(vp: VehicleParameters) -> Dict[str, float]:
    return {k: (v if isinstance(v, str) else float(v)) for k, v in dataclasses.asdict(vp).items()}


def actuator_dict(actuator: Dict, vp: VehicleParameters) -> Dict:
    """Actuator config with ``steering_angle_limit: null`` resolved to the
    vehicle's ``max_steer_angle`` (the Godot side also handles null)."""
    out = dict(actuator)
    if out.get("steering_angle_limit") is None:
        out["steering_angle_limit"] = float(vp.max_steer_angle)
    return out


WALL_BELOW = 1.0      # [m] building walls reach this far below the building's base (survey differences)
WALL_MIN_HEIGHT = 3.0  # [m] at least this tall above the base (taller than the vehicle)


def world_request(directory, manifest) -> Dict:
    """A prepared world (``worlds.manifest.WorldManifest`` in ``directory``) ->
    the ``world`` of a reset request: absolute GLB paths (already in the Godot
    frame), the ground file, and the walls as Godot ``{"points": [[X, Z], ...],
    "bottom": [Y, ...], "top": [Y, ...], "closed"}``: building footprint rings
    (outer rings and holes) from below their base to their top, and the deck
    barriers; its street furniture (trees ``[X, Z, kind, scale, rot_y]``, lights
    ``[X, Z, rot_y]``, signal heads ``{group, kind, x, y, z, rot_y, pole: [X, Z]}``, utility
    poles ``[X, Z, rot_y]`` and the wires between them ``[i, j]``, parked bicycles ``[X, Z, rot_y]``);
    credits and whether the world contains estimated heights."""
    import json
    from pathlib import Path
    directory = Path(directory)
    walls = []
    if manifest.collision:
        data = json.loads((directory / manifest.collision).read_text(encoding="utf-8"))
        if data.get("frame") != "map":
            raise ValueError(f"world {manifest.name!r}: collision polygons must be in the map frame")
        for p in data["polygons"]:
            base = float(p.get("base", 0.0))
            top = max(float(p.get("top", base)), base + WALL_MIN_HEIGHT)
            for ring in [p["points"], *p.get("holes", [])]:
                walls.append({"points": map_to_godot_polyline(ring), "bottom": [base - WALL_BELOW] * len(ring),
                              "top": [top] * len(ring), "closed": True})
        for b in data.get("barriers", []):
            walls.append({"points": map_to_godot_polyline(b["points"]), "bottom": [float(v) for v in b["bottom"]],
                          "top": [float(v) for v in b["top"]], "closed": False})
    furniture = {}
    if manifest.furniture:
        f = json.loads((directory / manifest.furniture).read_text(encoding="utf-8"))
        if f.get("frame") != "map":
            raise ValueError(f"world {manifest.name!r}: furniture must be in the map frame")
        furniture = {
            "trees": [[float(t[0]), float(-t[1]), str(t[2]), float(t[3]), _wrap(t[4])] + [int(v) for v in t[5:6]]
                      for t in f.get("trees", [])],
            "lights": [[float(t[0]), float(-t[1]), _wrap(t[2]), int(t[3]) if len(t) > 3 else 0]
                       for t in f.get("lights", [])],
            "bollards": [[float(t[0]), float(-t[1])] for t in f.get("bollards", [])],
            "doors": [[float(t[0]), float(-t[1]), float(t[2]), float(-t[3]), str(t[4])] for t in f.get("doors", [])],
            "signals": [{"group": str(g["group"]), "kind": str(g["kind"]), "x": float(g["x"]), "y": float(g["z"]),
                         "z": float(-g["y"]), "rot_y": _wrap(g["yaw"]),
                         "pole": [float(g["pole"][0]), float(-g["pole"][1])]} for g in f.get("signals", [])],
            "poles": [[float(t[0]), float(-t[1]), _wrap(t[2])] for t in f.get("poles", [])],
            "wires": [[int(a), int(b)] for a, b in f.get("wires", [])],
            "bicycles": [[float(t[0]), float(-t[1]), _wrap(t[2])] for t in f.get("bicycles", [])],
            "hydrants": [[float(t[0]), float(-t[1]), _wrap(t[2])] for t in f.get("hydrants", [])],
            "shrines": [[float(t[0]), float(-t[1]), _wrap(t[2])] for t in f.get("shrines", [])],
            "post_boxes": [[float(t[0]), float(-t[1]), _wrap(t[2])] for t in f.get("post_boxes", [])],
            "road_signs": [[float(t[0]), float(-t[1]), _wrap(t[2]), str(t[3])] for t in f.get("road_signs", [])],
            "guide_signs": [[float(t[0]), float(-t[1]), _wrap(t[2]), float(t[3]), *(str(v) for v in t[4:7])]
                            for t in f.get("guide_signs", [])],
            "bins": [[float(t[0]), float(-t[1]), 0.0] for t in f.get("bins", [])],
            "aircons": [[float(t[0]), float(-t[1]), float(t[2]), _wrap(t[3])] for t in f.get("aircons", [])],
            "facades": [[float(t[0]), float(-t[1]), float(t[2]), float(-t[3]), *(float(v) for v in t[4:])]
                        for t in f.get("facades", [])]}
    return {"name": manifest.name, "title": manifest.title,
            "layers": [{"kind": layer.kind, "file": str((directory / layer.file).resolve())}
                       for layer in manifest.layers],
            "furniture": furniture,
            "ground": str((directory / manifest.ground).resolve()) if manifest.ground else "",
            "walls": walls, "attribution": list(manifest.attribution),
            "estimated": bool(manifest.estimated_heights),
            "textures": _assets()[0], "models": _assets()[1]}


def _assets():
    """The downloaded photo textures and prop models by role (worlds/textures.py; empty
    without them)."""
    from doraware.worlds.textures import available, models
    try:
        return available(), models()
    except OSError:
        return {}, {}


def reset_request(scene: SimulationScene, actuator: Dict, physics_hz: float, seed: int,
                  initial_gear: Optional[int] = None, world: Optional[Dict] = None,
                  keyboard_operator: bool = False, traffic=None, lidar: Optional[Dict] = None,
                  camera: Optional[Dict] = None, environment: Optional[Dict] = None,
                  radar: Optional[Dict] = None) -> Dict:
    """Build the ``reset`` request (architecture §7) from a map-frame scene;
    ``world``: :func:`world_request` of the scene's world, if it has one. A goal
    equal to the start pose (free driving) is not sent: there is no goal to show."""
    goal = None
    if (scene.goal_pose.x, scene.goal_pose.y, scene.goal_pose.yaw) != (
            scene.initial_pose.x, scene.initial_pose.y, scene.initial_pose.yaw):
        goal = map_to_godot_pose(scene.goal_pose.x, scene.goal_pose.y, scene.goal_pose.yaw)
    init = map_to_godot_pose(scene.initial_pose.x, scene.initial_pose.y, scene.initial_pose.yaw)
    if initial_gear is not None:
        init["gear"] = int(initial_gear)
    return {
        "type": "reset",
        "physics_hz": float(physics_hz),
        "seed": int(seed),
        "vehicle": vehicle_params_dict(scene.vehicle),
        "actuator": actuator_dict(actuator, scene.vehicle),
        "scene": {
            "bounds": map_bounds_to_godot(scene.map_xmin, scene.map_xmax, scene.map_ymin, scene.map_ymax),
            "obstacles": obstacle_boxes(scene),
            "actors": actor_specs(scene),
            **({"goal": goal} if goal is not None else {}),
            **({"world": world} if world else {}),
            **({"traffic": traffic_spec(traffic)} if traffic is not None else {}),
            **({"environment": dict(environment)} if environment else {}),
        },
        "initial": init,
        "keyboard_operator": bool(keyboard_operator),
        **({"lidar": dict(lidar)} if lidar else {}),
        **({"camera": dict(camera)} if camera else {}),
        **({"radar": dict(radar)} if radar else {}),
    }


# ------------------------------------------------------------------ traffic
def traffic_poses(frame, signals: bool = True) -> Dict:
    """A ``TrafficFrame`` (map) -> Godot ``{"v": [[X, Z, rot_y, speed, lights, Y], ...],
    "p": [[X, Z, rot_y, speed, Y, activity], ...], "signals": {group: [vehicle, pedestrian]}}``
    (``signals`` only if asked for; a pedestrian row without its activity gets 0)."""
    def rows(a, extra):
        a = np.asarray(a, float).reshape(-1, 3 + extra)
        out = np.column_stack([a[:, 0], -a[:, 1], [_wrap(y) for y in a[:, 2]], a[:, 3:]])
        return [[float(v) for v in r] for r in out]
    peds = np.asarray(frame.pedestrians, float)
    peds = peds.reshape(-1, peds.shape[-1] if peds.size else 6)
    if peds.shape[1] == 5:
        peds = np.column_stack([peds, np.zeros(len(peds))])
    msg = {"v": rows(frame.vehicles, 3), "p": rows(peds, 3)}
    if signals:
        msg["signals"] = {g: [int(a), int(b)] for g, (a, b) in frame.signals.items()}
    return msg


def traffic_spec(agents) -> Dict:
    """``TrafficAgents`` -> the ``traffic`` of a reset request (models and first poses)."""
    return {"vehicles": [dict(v) for v in agents.vehicles], "pedestrians": [dict(p) for p in agents.pedestrians],
            **traffic_poses(agents.frame)}


# ------------------------------------------------------------------ state
def state_to_point_cloud(state: Dict) -> Optional[PointCloud]:
    """The ``lidar`` scan of a ``state`` reply -> :class:`PointCloud` stamped ``state.time``
    (points stay in the sensor frame; the sensor pose goes to the map frame); None if none."""
    import base64
    sc = state.get("lidar")
    if sc is None:
        return None
    xyz = np.frombuffer(base64.b64decode(sc["xyz"]), dtype="<f4").reshape(-1, 3)
    gx, gy, gz, rot = (float(v) for v in sc["pose"])
    x, y, yaw = godot_to_map_pose(gx, gz, rot)
    return PointCloud(header=Header(stamp=to_ns(float(state["time"])), frame_id="lidar"),
                      sensor_pose=Pose(Vector3(x, y, gy), Quaternion.from_yaw(yaw)),
                      x=xyz[:, 0].copy(), y=xyz[:, 1].copy(), z=xyz[:, 2].copy(),
                      ring=np.frombuffer(base64.b64decode(sc["ring"]), dtype=np.uint8).copy(),
                      label=np.frombuffer(base64.b64decode(sc["label"]), dtype=np.uint8).copy())


def state_to_radar_scan(state: Dict) -> Optional[RadarScan]:
    """The ``radar`` scan of a ``state`` reply -> :class:`RadarScan` stamped ``state.time``
    (detections in the sensor frame; the sensor pose goes to the map frame); None if none."""
    import base64
    sc = state.get("radar")
    if sc is None:
        return None

    def f32(key):
        return np.frombuffer(base64.b64decode(sc[key]), dtype="<f4").copy()
    gx, gy, gz, rot = (float(v) for v in sc["pose"])
    x, y, yaw = godot_to_map_pose(gx, gz, rot)
    return RadarScan(header=Header(stamp=to_ns(float(state["time"])), frame_id="radar"),
                     sensor_pose=Pose(Vector3(x, y, gy), Quaternion.from_yaw(yaw)),
                     range=f32("range"), azimuth=f32("azimuth"), elevation=f32("elevation"),
                     range_rate=f32("range_rate"),
                     label=np.frombuffer(base64.b64decode(sc["label"]), dtype=np.uint8).copy())


def state_to_camera_image(state: Dict) -> Optional[CameraImage]:
    """The ``camera`` frame of a ``state`` reply -> :class:`CameraImage` stamped ``state.time``."""
    import base64
    c = state.get("camera")
    if not c:
        return None
    gx, gy, gz, rot = (float(v) for v in c["pose"])
    x, y, yaw = godot_to_map_pose(gx, gz, rot)
    return CameraImage(header=Header(stamp=to_ns(float(state["time"])), frame_id="camera"),
                       sensor_pose=Pose(Vector3(x, y, gy), Quaternion.from_yaw(yaw)), width=int(c["width"]),
                       height=int(c["height"]), fov=float(c["fov"]), encoding="jpeg",
                       data=np.frombuffer(base64.b64decode(c["jpeg"]), dtype=np.uint8).copy())


def state_to_depth_image(state: Dict) -> Optional[CameraImage]:
    """The ``camera`` frame's ``depth`` (gzipped big-endian 16-bit centimetres, from
    gui/sensor_camera.gd) -> a depth :class:`CameraImage` (``DEPTH_ENCODING``) at the camera's pose."""
    import base64
    import gzip
    import zlib
    from doraware.interfaces.sensing import DEPTH_ENCODING
    c = state.get("camera")
    if not c or "depth" not in c:
        return None
    w, h = int(c["width"]), int(c["height"])
    cm = np.frombuffer(gzip.decompress(base64.b64decode(c["depth"])), dtype=">u2").reshape(h, w)
    im = state_to_camera_image(state)
    data = np.frombuffer(zlib.compress(cm.astype("<u2").tobytes(), 1), dtype=np.uint8).copy()
    return dataclasses.replace(im, encoding=DEPTH_ENCODING, data=data)


def state_to_segmentation_image(state: Dict) -> Optional[CameraImage]:
    """The ``camera`` frame's ``segmentation`` red bytes (the class, gui/seg_view.gd) -> a
    segmentation :class:`CameraImage` (``LABEL_ENCODING``) at the camera's pose."""
    import zlib
    from doraware.interfaces.sensing import LABEL_ENCODING
    c = state.get("camera")
    if not c or "segmentation" not in c:
        return None
    ids = _segmentation_rgb(c)[..., 0]
    data = np.frombuffer(zlib.compress(np.ascontiguousarray(ids).tobytes(), 1), dtype=np.uint8).copy()
    return dataclasses.replace(state_to_camera_image(state), encoding=LABEL_ENCODING, data=data)


def _segmentation_rgb(c: Dict) -> np.ndarray:
    import base64
    import gzip
    w, h = int(c["width"]), int(c["height"])
    return np.frombuffer(gzip.decompress(base64.b64decode(c["segmentation"])), dtype=np.uint8).reshape(h, w, 3)


def state_to_instance_image(state: Dict) -> Optional[CameraImage]:
    """The ``camera`` frame's ``segmentation`` green and blue bytes (the instance number) -> an
    instance :class:`CameraImage` (``INSTANCE_ENCODING``) at the camera's pose."""
    import zlib
    from doraware.interfaces.sensing import INSTANCE_ENCODING
    c = state.get("camera")
    if not c or "segmentation" not in c:
        return None
    rgb = _segmentation_rgb(c)
    inst = (rgb[..., 1].astype(np.uint16) << 8) | rgb[..., 2]
    data = np.frombuffer(zlib.compress(inst.astype("<u2").tobytes(), 1), dtype=np.uint8).copy()
    return dataclasses.replace(state_to_camera_image(state), encoding=INSTANCE_ENCODING, data=data)


def state_to_operator(state: Dict, header: Optional[Header] = None) -> Optional[OperatorInput]:
    """The ``operator`` of a ``state`` reply (GUI keyboard) -> :class:`OperatorInput`
    stamped ``state.time``; None if the reply has none. Steering is +left in both frames."""
    op = state.get("operator")
    if op is None:
        return None
    if header is None:
        header = Header(stamp=to_ns(float(state["time"])), frame_id="base_link")
    return OperatorInput(header=header, steering=float(op["steering"]), accelerator=float(op["accelerator"]),
                         brake=float(op["brake"]), gear=Gear(int(op["gear"])),
                         turn_indicator=TurnIndicator(int(op["turn_indicator"])),
                         hazard_lights=bool(op["hazard_lights"]), active=bool(op["active"]),
                         device=str(op.get("device", "")))


def state_pose_map(state: Dict) -> Tuple[float, float, float]:
    """(x, y, yaw) of base_link in map from a ``state`` reply."""
    return godot_to_map_pose(state["x"], state["z"], state["rot_y"])


def state_to_vehicle_state(state: Dict, header: Optional[Header] = None) -> VehicleState:
    """Godot ``state`` reply -> :class:`VehicleState` (base_link in map).

    ``twist.linear``/``acceleration`` are those of the rear-axle point in
    base_link: ``linear.y = -v_local.z``; ``angular.z = ang_vel_y``.
    If ``header`` is None, a SIM-clock header stamped ``state.time`` is made.
    """
    if header is None:
        header = Header(stamp=to_ns(float(state["time"])), frame_id="map")
    x, y, yaw = state_pose_map(state)
    v = godot_local_to_base_link(state["v_local"])
    a = godot_local_to_base_link(state["accel_local"])
    # height of the rear axle point on the ground and the grade (Godot: nose-up angle; REP 103: nose down)
    pose = Pose(Vector3(x, y, float(state.get("y", 0.0))), Quaternion.from_yaw_pitch(yaw, -float(state.get("pitch", 0.0))))
    return VehicleState(
        header=header,
        pose=pose,
        twist=Twist(linear=Vector3(*v), angular=Vector3(0.0, 0.0, float(state["ang_vel_y"]))),
        acceleration=Vector3(*a),
        steering_angle=float(state["steer"]),
        gear=Gear(int(state["gear"])),
    )


def lane_polylines(lanes: LaneMap, route_lane_ids=()) -> List[Dict]:
    """Lane map (map) -> Godot polylines per lane ``{id, center, left, right, route}``."""
    route = {int(i) for i in route_lane_ids}
    out = []
    for i in range(len(lanes)):
        sel = np.asarray(lanes.point_lane) == i
        pts = lambda xs, ys: map_to_godot_polyline(zip(np.asarray(xs)[sel], np.asarray(ys)[sel]))  # noqa: E731
        out.append({"id": int(lanes.lane_id[i]), "center": pts(lanes.x, lanes.y),
                    "left": pts(lanes.left_x, lanes.left_y), "right": pts(lanes.right_x, lanes.right_y),
                    "route": int(lanes.lane_id[i]) in route})
    return out


def object_boxes(objects: PerceivedObjects) -> List[Dict[str, float]]:
    """Perceived objects (map) -> Godot boxes ``{x, z, rot_y, y, length, width, height, cls, id}``."""
    out = []
    for i in range(len(objects)):
        p = map_to_godot_pose(objects.x[i], objects.y[i], objects.yaw[i])
        out.append({"x": p["x"], "z": p["z"], "rot_y": p["rot_y"], "y": float(objects.z[i]),
                    "length": float(objects.length[i]), "width": float(objects.width[i]),
                    "height": float(objects.height[i]), "cls": int(objects.classification[i]),
                    "id": int(objects.object_id[i])})
    return out


def state_to_signal_status(state: Dict, header: Optional[Header] = None) -> VehicleSignalStatus:
    """Godot ``state`` reply -> :class:`VehicleSignalStatus` (no frame conversion needed)."""
    if header is None:
        header = Header(stamp=to_ns(float(state["time"])), frame_id="base_link")
    return VehicleSignalStatus(header=header, turn_indicator=TurnIndicator(int(state["turn_indicator"])),
                               hazard_lights=bool(state["hazard_lights"]),
                               left_lamp_on=bool(state["left_lamp_on"]), right_lamp_on=bool(state["right_lamp_on"]))


def step_request(n: int, accel: float, steer: float, gear: int, emergency: bool = False,
                 signals: Optional[VehicleSignalCommand] = None, traffic: Optional[Dict] = None,
                 sense: bool = False) -> Dict:
    """``step`` request. accel: signed along base_link x; steer: bicycle angle, +left
    (same sign in Godot); gear: :class:`Gear` integer (0 = keep). ``signals``:
    the signal command to latch before these steps (None = keep the latched one).
    ``traffic``: :func:`traffic_poses` at the end of these steps."""
    command = {"accel": float(accel), "steer": float(steer), "gear": int(gear), "emergency": bool(emergency)}
    if signals is not None:
        command["signals"] = {"turn_indicator": int(signals.turn_indicator),
                              "hazard_lights": bool(signals.hazard_lights)}
    msg = {"type": "step", "n": int(n), "command": command}
    if traffic is not None:
        msg["traffic"] = traffic
    if sense:
        msg["sense"] = True
    return msg


def viz_request(planned=(), predicted=(), path=None, info: Optional[Dict] = None, path_gear=(),
                objects: Optional[PerceivedObjects] = None, lanes: Optional[LaneMap] = None,
                route_lane_ids=()) -> Dict:
    """``viz`` request from map-frame (x, y) polylines and HUD values (``info``:
    label -> number / string / bool). ``path_gear``: Gear per path point.
    ``objects``: perceived objects to draw (boxes in the Godot frame)."""
    msg = {"type": "viz",
           "planned": map_to_godot_polyline(_as_points(planned)),
           "predicted": map_to_godot_polyline(_as_points(predicted)),
           "info": dict(info or {})}
    if path is not None:
        msg["path"] = map_to_godot_polyline(_as_points(path))
        msg["path_gear"] = [int(g) for g in path_gear]
    if objects is not None:
        msg["objects"] = object_boxes(objects)
    if lanes is not None:
        msg["lanes"] = lane_polylines(lanes, route_lane_ids)
    return msg


def _as_points(pts) -> List[Sequence[float]]:
    if isinstance(pts, np.ndarray):
        return pts.reshape(-1, 2).tolist()
    return list(pts)
