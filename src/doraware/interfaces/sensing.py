"""Sensor messages: what simulated (and later real) sensors measure."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from doraware.interfaces.common import F32Array, Header, Pose, U8Array


class PointLabel(IntEnum):
    """Semantic label of a simulated LiDAR point (what the ray hit)."""
    UNKNOWN = 0
    GROUND = 1           # road, sidewalk level ground, terrain, deck tops
    STATIC = 2           # buildings, tree trunks, poles, deck barriers
    VEHICLE = 3
    PEDESTRIAN = 4
    OBSTACLE = 5         # a scenario's static obstacles and other actors


@dataclass
class CameraImage:
    """A camera frame at ``header.stamp`` (``header.frame_id`` "camera": x forward, y left,
    z up at the optical centre; the image's up is z): ``encoding`` "jpeg" bytes in ``data``,
    ``width`` x ``height`` pixels, horizontal field of view ``fov`` [rad]; ``sensor_pose``:
    the camera in the map frame at the stamp. A simulated frame is rendered at that instant
    (the GUI's renderer: no lens distortion, no noise, no motion blur)."""
    header: Header = field(default_factory=Header)
    sensor_pose: Pose = field(default_factory=Pose)
    width: int = 0
    height: int = 0
    fov: float = 0.0
    encoding: str = "jpeg"
    data: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))


@dataclass
class PointCloud:
    """A LiDAR scan at ``header.stamp``: points in the sensor frame (``header.frame_id``
    "lidar": x forward, y left, z up, origin at the sensor), one per return, with the
    channel (``ring``, 0 = lowest beam) and, from the simulator, a semantic ``label``
    (:class:`PointLabel`; a real sensor would leave it UNKNOWN). ``sensor_pose``: the
    sensor in the map frame at the stamp (its height above the map's z = 0 included).
    A simulated scan is taken at an instant (no motion distortion) and has no noise."""
    header: Header = field(default_factory=Header)
    sensor_pose: Pose = field(default_factory=Pose)
    x: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    y: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    z: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    ring: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    label: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
