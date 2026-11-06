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
