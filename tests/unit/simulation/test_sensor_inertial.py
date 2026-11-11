"""The IMU and GNSS (simulation/sensor_inertial.py) and the projection's inverse they use."""
import math

import numpy as np
import pytest

from doraware.interfaces import Header, Pose, Quaternion, Twist, Vector3, VehicleState
from doraware.simulation.sensor_inertial import GRAVITY, Gnss, Imu
from doraware.worlds.geo import LocalProjection


def test_to_geo_inverts_to_map():
    p = LocalProjection(35.5623, 139.7161)                      # Kamata
    lat, lon = np.array([35.55, 35.5623, 35.57]), np.array([139.70, 139.7161, 139.73])
    x, y = p.to_map(lat, lon)
    back_lat, back_lon = p.to_geo(x, y)
    assert np.abs(back_lat - lat).max() < 1e-9 and np.abs(back_lon - lon).max() < 1e-9


def _state(pitch=0.0, yaw=0.0, ax=0.0, yaw_rate=0.0, x=0.0, y=0.0, z=0.0):
    return VehicleState(pose=Pose(Vector3(x, y, z), Quaternion.from_yaw_pitch(yaw, pitch)),
                        twist=Twist(angular=Vector3(0.0, 0.0, yaw_rate)), acceleration=Vector3(ax, 0.0, 0.0))


def test_the_imu_measures_the_specific_force_and_the_turn_rate():
    imu = Imu({}, np.random.default_rng(0))                      # no noise, no bias
    m = imu.measure(_state(), Header())
    assert (m.linear_acceleration.x, m.linear_acceleration.y) == (0.0, 0.0)
    assert m.linear_acceleration.z == pytest.approx(GRAVITY)     # at rest on level ground: +g up
    m = imu.measure(_state(ax=1.5, yaw_rate=0.2), Header())
    assert m.linear_acceleration.x == pytest.approx(1.5) and m.angular_velocity.z == pytest.approx(0.2)
    m = imu.measure(_state(pitch=0.1), Header())                 # nose down (REP 103): gravity pulls it forward
    assert m.linear_acceleration.x == pytest.approx(-GRAVITY * math.sin(0.1))
    assert m.linear_acceleration.z == pytest.approx(GRAVITY * math.cos(0.1))


def test_the_imu_bias_is_drawn_once_and_the_noise_is_seeded():
    cfg = {"accel_noise_std": 0.05, "gyro_noise_std": 0.002, "accel_bias_std": 0.02, "gyro_bias_std": 0.0005}
    a, b = Imu(cfg, np.random.default_rng(7)), Imu(cfg, np.random.default_rng(7))
    xs = [a.measure(_state(), Header()).linear_acceleration.x for _ in range(4000)]
    assert xs[:5] == [b.measure(_state(), Header()).linear_acceleration.x for _ in range(5)]   # seeded
    assert np.mean(xs) == pytest.approx(a.accel_bias[0], abs=0.004)                          # a constant bias
    assert np.std(xs) == pytest.approx(0.05, rel=0.05)                                         # white noise


def test_a_gnss_fix_is_the_antenna_position_in_the_worlds_geodetic_frame():
    origin = (35.5623, 139.7161, 3.77)
    g = Gnss({"mount": [1.0, 0.0, 1.5]}, origin, np.random.default_rng(0))     # no noise
    fix = g.measure(_state(yaw=math.pi / 2, x=100.0, y=-50.0, z=2.0), Header())
    x, y = LocalProjection(*origin[:2]).to_map(fix.latitude, fix.longitude)
    assert float(x) == pytest.approx(100.0, abs=1e-6) and float(y) == pytest.approx(-49.0, abs=1e-6)   # 1 m ahead (north)
    assert fix.altitude == pytest.approx(3.77 + 2.0 + 1.5)
    noisy = Gnss({"horizontal_std": 0.5, "vertical_std": 1.0}, origin, np.random.default_rng(1))
    xy = np.array([LocalProjection(*origin[:2]).to_map(f.latitude, f.longitude)
                   for f in (noisy.measure(_state(), Header()) for _ in range(2000))]).reshape(-1, 2)
    assert np.std(xy[:, 0]) == pytest.approx(0.5, rel=0.08) and np.std(xy[:, 1]) == pytest.approx(0.5, rel=0.08)
