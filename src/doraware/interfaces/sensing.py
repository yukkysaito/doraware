"""Sensor messages: what simulated (and later real) sensors measure."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from doraware.interfaces.common import F32Array, Header, I8Array, Pose, U16Array, U8Array, Vector3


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
    configured (``simulation.sensors.camera.noise_std``, ``shot_noise``, ``low_light_gain``) and
    what is on the glass (``dirt``, ``rain_drops``, ``flare``: ``simulation/sensor_optics.py``). The lens: focal length
    ``width / 2 / tan(fov / 2)`` in both axes, the principal point at the image centre and the
    Brown-Conrady (OpenCV) ``distortion`` [k1, k2, p1, p2, k3] (zero: a pinhole;
    ``simulation.sensors.camera.distortion``, ``simulation/sensor_lens.py``).

    A depth image (``encoding`` ``DEPTH_ENCODING``, the simulator's ``depth_image``, from the
    camera's pose with its lens) holds per pixel the distance along the optical axis (x) in
    centimetres as little-endian uint16, row-major from the image's top row, zlib-compressed
    in ``data``; 0 means nothing within 655.35 m (the sky). :func:`depth_m` decodes it.
    A segmentation image (``encoding`` ``LABEL_ENCODING``, the simulator's ``segmentation_image``)
    holds per pixel its :class:`SemanticClass` as uint8, likewise; :func:`labels` decodes it. An
    instance image (``INSTANCE_ENCODING``, ``instance_image``, with it) holds per pixel the object's
    instance number as little-endian uint16 (``INSTANCE_*``: a traffic object, an actor, the ego;
    0 for everything else), likewise; :func:`instances` decodes it. A flow image (``FLOW_ENCODING``,
    ``flow_image``) holds per pixel its backward optical flow [px] as two little-endian float16
    (x right, y down), likewise; :func:`flow_px` decodes it."""
    header: Header = field(default_factory=Header)
    sensor_pose: Pose = field(default_factory=Pose)
    width: int = 0
    height: int = 0
    fov: float = 0.0
    encoding: str = "jpeg"
    data: U8Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    distortion: F32Array = field(default_factory=lambda: np.zeros(5, dtype=np.float32))   # k1, k2, p1, p2, k3


DEPTH_ENCODING = "depth16_cm_zlib"
LABEL_ENCODING = "label8_zlib"
INSTANCE_ENCODING = "instance16_zlib"
INSTANCE_ACTOR = 50000       # instance numbers: traffic object k -> k + 1 (ground truth TRAFFIC_ID_OFFSET + k),
INSTANCE_EGO = 65535         # actor a -> INSTANCE_ACTOR + a (ACTOR_ID_OFFSET + a), the ego; 0: no object


class SemanticClass(IntEnum):
    """Semantic class of a pixel of a segmentation image (``LABEL_ENCODING``; Cityscapes-like
    names; the simulator's gui/seg_view.gd CLASSES)."""
    NONE = 0
    ROAD = 1
    SIDEWALK = 2           # sidewalks, kerbs, paved plazas
    BUILDING = 3           # walls, roofs, doors, awnings, shop signs
    WALL = 4               # fences, block walls, guard fences
    POLE = 5               # street lights, utility poles, bollards
    TRAFFIC_LIGHT = 6      # signal heads with their poles
    TRAFFIC_SIGN = 7
    VEGETATION = 8         # trees (their crowns' dense core), hedges
    TERRAIN = 9            # grass, gardens, bare ground
    SKY = 10
    PEDESTRIAN = 11
    RIDER = 12             # a cyclist with the bicycle
    CAR = 13
    TRUCK = 14
    BUS = 15
    TWO_WHEELER = 16       # motorcycles, scooters, road cyclists
    ROAD_LINE = 17         # road markings
    EGO = 18               # the vehicle carrying the camera
    STATIC = 19            # other street furniture and props, a scenario's static obstacles
    OBSTACLE = 20          # a scenario's other actors


FLOW_ENCODING = "flow2_f16_zlib"


def flow_px(image: "CameraImage") -> np.ndarray:
    """A flow image's backward displacements (height x width x 2, float32 [px], x right, y down:
    where the pixel's point was in the previous frame minus where it is; NaN: not seen before)."""
    import zlib
    if image.encoding != FLOW_ENCODING:
        raise ValueError(f"not a flow image: encoding {image.encoding!r}")
    return np.frombuffer(zlib.decompress(image.data.tobytes()), dtype="<f2").reshape(image.height, image.width, 2) \
        .astype(np.float32)


def instances(image: "CameraImage") -> np.ndarray:
    """An instance image's numbers (height x width, uint16; ``INSTANCE_*``)."""
    import zlib
    if image.encoding != INSTANCE_ENCODING:
        raise ValueError(f"not an instance image: encoding {image.encoding!r}")
    return np.frombuffer(zlib.decompress(image.data.tobytes()), dtype="<u2").reshape(image.height, image.width)


def labels(image: "CameraImage") -> np.ndarray:
    """A segmentation image's classes (height x width, uint8, :class:`SemanticClass`)."""
    import zlib
    if image.encoding != LABEL_ENCODING:
        raise ValueError(f"not a segmentation image: encoding {image.encoding!r}")
    return np.frombuffer(zlib.decompress(image.data.tobytes()), dtype=np.uint8).reshape(image.height, image.width)


@dataclass
class DvsEvents:
    """The events of a dynamic vision sensor (an event camera) since its previous frame, at
    ``header.stamp`` (``header.frame_id`` "camera": the front camera's pixels and lens): each a
    pixel (``x`` right, ``y`` down) whose log brightness changed by the contrast threshold, with
    its ``polarity`` (+1 brighter, -1 darker); a change of n thresholds gives n events. A simulated
    one compares the camera's frames (``simulation.sensors.dvs``, simulation/sensor_dvs.py): all
    events carry the frame's stamp (no timing within the interval), no noise events."""
    header: Header = field(default_factory=Header)
    width: int = 0
    height: int = 0
    x: U16Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint16))
    y: U16Array = field(default_factory=lambda: np.zeros(0, dtype=np.uint16))
    polarity: I8Array = field(default_factory=lambda: np.zeros(0, dtype=np.int8))


@dataclass
class ImuData:
    """An inertial measurement at ``header.stamp`` (``header.frame_id`` "imu": the axes of
    base_link, x forward, y left, z up): ``linear_acceleration`` the specific force [m/s^2]
    (what an accelerometer measures: the acceleration minus gravity, so +9.81 up at rest on
    level ground) and ``angular_velocity`` [rad/s]. A simulated one is the vehicle's state
    with a constant bias per run and white noise (``simulation.sensors.imu``)."""
    header: Header = field(default_factory=Header)
    linear_acceleration: Vector3 = field(default_factory=Vector3)
    angular_velocity: Vector3 = field(default_factory=Vector3)


@dataclass
class GnssFix:
    """A satellite position fix at ``header.stamp`` (``header.frame_id`` "gnss": the antenna):
    ``latitude`` / ``longitude`` [deg] (GRS80 / JGD2011, the world's geodetic frame) and
    ``altitude`` [m] (the world's height datum: its origin height plus map z), with the
    1-sigma ``horizontal_std`` / ``vertical_std`` [m] of the fix. A simulated one is the
    antenna's true position with white noise (``simulation.sensors.gnss``), through the
    world's projection (``worlds/geo.py``; a world without a geodetic origin: lat/lon 0)."""
    header: Header = field(default_factory=Header)
    latitude: float = 0.0
    longitude: float = 0.0
    altitude: float = 0.0
    horizontal_std: float = 0.0
    vertical_std: float = 0.0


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
