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
    (the GUI's renderer: no lens distortion, no motion blur), with Gaussian pixel noise when
    configured (``simulation.sensors.camera.noise_std``). The lens: focal length
    ``width / 2 / tan(fov / 2)`` in both axes, the principal point at the image centre and the
    Brown-Conrady (OpenCV) ``distortion`` [k1, k2, p1, p2, k3] (zero: a pinhole;
    ``simulation.sensors.camera.distortion``, ``simulation/sensor_lens.py``).

    A depth image (``encoding`` ``DEPTH_ENCODING``, the simulator's ``depth_image``, from the
    camera's pose with its lens) holds per pixel the distance along the optical axis (x) in
    centimetres as little-endian uint16, row-major from the image's top row, zlib-compressed
    in ``data``; 0 means nothing within 655.35 m (the sky). :func:`depth_m` decodes it."""
    header: Header = field(default_factory=Header)
    sensor_pose: Pose = field(default_factory=Pose)
    width: int = 0
    height: int = 0
    fov: float = 0.0
    encoding: str = "jpeg"
    data: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    distortion: F32Array = field(default_factory=lambda: np.zeros(5, dtype=np.float32))   # k1, k2, p1, p2, k3


DEPTH_ENCODING = "depth16_cm_zlib"


def depth_m(image: CameraImage) -> np.ndarray:
    """A depth image's distances along the optical axis [m] (height x width, float32; NaN:
    nothing within range)."""
    import zlib
    if image.encoding != DEPTH_ENCODING:
        raise ValueError(f"not a depth image: encoding {image.encoding!r}")
    cm = np.frombuffer(zlib.decompress(image.data.tobytes()), dtype="<u2").reshape(image.height, image.width)
    out = cm.astype(np.float32) / 100.0
    out[cm == 0] = np.nan
    return out


@dataclass
class PointCloud:
    """A LiDAR scan at ``header.stamp``: points in the sensor frame (``header.frame_id``
    "lidar": x forward, y left, z up, origin at the sensor), one per return, with the
    channel (``ring``, 0 = lowest beam) and, from the simulator, a semantic ``label``
    (:class:`PointLabel`; a real sensor would leave it UNKNOWN). ``sensor_pose``: the
    sensor in the map frame at the stamp (its height above the map's z = 0 included).
    A simulated scan is taken at an instant (no motion distortion); its noise is
    configured (``simulation.sensors.lidar``: range noise, dropout)."""
    header: Header = field(default_factory=Header)
    sensor_pose: Pose = field(default_factory=Pose)
    x: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    y: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    z: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    ring: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    label: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))


@dataclass
class RadarScan:
    """A radar scan at ``header.stamp``: detections in the sensor frame (``header.frame_id``
    "radar": x forward, y left, z up, origin at the sensor) in polar form, one entry per
    detection in parallel arrays: ``range`` [m], ``azimuth`` [rad] (+ left of x),
    ``elevation`` [rad] (+ up), ``range_rate`` [m/s] (the radial speed relative to the
    sensor; negative = closing) and, from the simulator, a semantic ``label``
    (:class:`PointLabel`; a real sensor would leave it UNKNOWN). ``sensor_pose``: the
    sensor in the map frame at the stamp. A simulated scan is taken at an instant; the
    ground is not reported; noise and dropout are configured (``simulation.sensors.radar``).
    No radar cross section, no multipath or ghost targets."""
    header: Header = field(default_factory=Header)
    sensor_pose: Pose = field(default_factory=Pose)
    range: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    azimuth: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    elevation: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    range_rate: F32Array = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    label: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
