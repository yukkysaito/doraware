"""The inertial and satellite sensors (backend independent): measured by the sim bridge from
the simulated vehicle state, seeded by the run's seed (the same seed gives the same noise).

* IMU (``simulation.sensors.imu``), at the base_link origin with its axes, every published
  vehicle state: the specific force (the base_link acceleration minus gravity, gravity taken
  through the body's pitch and roll) and the angular velocity, each with a constant bias drawn
  once per run (``accel_bias_std``, ``gyro_bias_std``) and white noise (``accel_noise_std``,
  ``gyro_noise_std``).
* GNSS (``simulation.sensors.gnss``), an antenna at ``mount`` (base_link x, y, z), at the
  planner rate: its true map position plus white noise (``horizontal_std``, ``vertical_std``),
  converted to latitude / longitude through the world's projection (``worlds/geo.py``) and to
  altitude on the world's height datum (its origin height plus map z).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from doraware.interfaces import Header, Vector3, VehicleState
from doraware.interfaces.sensing import GnssFix, ImuData
from doraware.worlds.geo import LocalProjection

GRAVITY = 9.80665     # [m/s^2] standard gravity


def _rotation(state: VehicleState) -> np.ndarray:
    """The body's rotation (base_link -> map) from the state's orientation quaternion."""
    q = state.pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Imu:
    """An IMU: its bias is drawn once (from ``rng``), its noise at every measurement."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.rng = rng
        self.accel_std = float(cfg.get("accel_noise_std", 0.0))
        self.gyro_std = float(cfg.get("gyro_noise_std", 0.0))
        self.accel_bias = rng.normal(0.0, float(cfg.get("accel_bias_std", 0.0)), 3)
        self.gyro_bias = rng.normal(0.0, float(cfg.get("gyro_bias_std", 0.0)), 3)

    def measure(self, state: VehicleState, header: Header) -> ImuData:
        a = state.acceleration
        g_body = _rotation(state).T @ np.array([0.0, 0.0, -GRAVITY])    # gravity in base_link
        f = np.array([a.x, a.y, a.z]) - g_body + self.accel_bias + self.rng.normal(0.0, self.accel_std, 3)
        w = state.twist.angular
        g = np.array([w.x, w.y, w.z]) + self.gyro_bias + self.rng.normal(0.0, self.gyro_std, 3)
        return ImuData(header=header, linear_acceleration=Vector3(*(float(v) for v in f)),
                       angular_velocity=Vector3(*(float(v) for v in g)))


class Gnss:
    """A GNSS receiver in a world with geodetic origin ``origin`` (lat, lon [deg], height [m])."""

    def __init__(self, cfg: dict, origin: Sequence[float], rng: np.random.Generator):
        self.rng = rng
        self.h_std = float(cfg.get("horizontal_std", 0.0))
        self.v_std = float(cfg.get("vertical_std", 0.0))
        self.mount = np.array([float(v) for v in (list(cfg.get("mount", [0.0, 0.0, 1.5])) + [0.0] * 3)[:3]])
        self.projection = LocalProjection(float(origin[0]), float(origin[1]))
        self.origin_height = float(origin[2]) if len(origin) > 2 else 0.0

    def measure(self, state: VehicleState, header: Header) -> GnssFix:
        p = state.pose.position
        x, y, z = np.array([p.x, p.y, p.z]) + _rotation(state) @ self.mount
        x, y = x + self.rng.normal(0.0, self.h_std), y + self.rng.normal(0.0, self.h_std)
        z = z + self.rng.normal(0.0, self.v_std)
        lat, lon = self.projection.to_geo(x, y)
        return GnssFix(header=header, latitude=float(lat), longitude=float(lon),
                       altitude=float(self.origin_height + z), horizontal_std=self.h_std, vertical_std=self.v_std)
