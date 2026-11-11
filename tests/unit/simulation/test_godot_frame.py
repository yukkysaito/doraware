"""Pure map <-> Godot frame conversions (docs/architecture.md §5)."""
import math

import numpy as np
import pytest

from doraware.interfaces import (Gear, Pose2D, SimulationScene, TurnIndicator, VehicleParameters,
                                 VehicleSignalCommand)
import doraware.simulation.plugins.godot.frame as gf


def _godot_forward(rot_y):
    """Godot vehicle +X axis in world after rotation rot_y about +Y."""
    return gf.godot_vehicle_to_world(0.0, 0.0, rot_y, 1.0, 0.0)


def _godot_left(rot_y):
    """Godot vehicle left = local -Z."""
    return gf.godot_vehicle_to_world(0.0, 0.0, rot_y, 0.0, -1.0)


def test_point_roundtrip_and_axes():
    assert gf.map_to_godot_point(1.0, 2.0) == (1.0, -2.0)
    assert gf.godot_to_map_point(*gf.map_to_godot_point(3.5, -7.25)) == (3.5, -7.25)
    # map +y (north) is Godot -Z
    assert gf.map_to_godot_vector((0.0, 1.0, 0.0)) == (0.0, 0.0, -1.0)
    # map +z (up) is Godot +Y
    assert gf.map_to_godot_vector((0.0, 0.0, 1.0)) == (0.0, 1.0, 0.0)
    assert gf.godot_to_map_vector(gf.map_to_godot_vector((1.0, 2.0, 3.0))) == (1.0, 2.0, 3.0)


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, -math.pi / 2, 2.5, -3.0])
def test_forward_direction_matches_map_yaw(yaw):
    pose = gf.map_to_godot_pose(0.0, 0.0, yaw)
    fx, fz = _godot_forward(pose["rot_y"])
    mx, my = gf.godot_to_map_point(fx, fz)
    assert mx == pytest.approx(math.cos(yaw), abs=1e-12)
    assert my == pytest.approx(math.sin(yaw), abs=1e-12)


def test_yaw_zero_forward_is_plus_x_and_yaw_90_is_plus_y():
    assert gf.godot_to_map_point(*_godot_forward(0.0)) == pytest.approx((1.0, 0.0))
    rot = gf.map_to_godot_pose(0, 0, math.pi / 2)["rot_y"]
    assert gf.godot_to_map_point(*_godot_forward(rot)) == pytest.approx((0.0, 1.0), abs=1e-12)


@pytest.mark.parametrize("yaw", [0.0, 1.0, -2.0])
def test_left_is_ccw_of_forward(yaw):
    rot = gf.map_to_godot_pose(0, 0, yaw)["rot_y"]
    lx, ly = gf.godot_to_map_point(*_godot_left(rot))
    assert (lx, ly) == pytest.approx((-math.sin(yaw), math.cos(yaw)), abs=1e-12)


def test_yaw_direction_positive_rot_y_is_ccw():
    # a small positive rotation about +Y_g turns map +x towards map +y (CCW, left)
    fx, fz = _godot_forward(0.1)
    mx, my = gf.godot_to_map_point(fx, fz)
    assert my > 0 and math.atan2(my, mx) == pytest.approx(0.1)


def test_pose_roundtrip_wraps_yaw():
    p = gf.map_to_godot_pose(1.0, -2.0, 3.0 * math.pi)
    x, y, yaw = gf.godot_to_map_pose(p["x"], p["z"], p["rot_y"])
    assert (x, y) == (1.0, -2.0)
    assert -math.pi <= yaw < math.pi and abs(abs(yaw) - math.pi) < 1e-12


def test_local_vectors_and_reverse():
    # base_link (x fwd, y left, z up) <-> Godot local (X fwd, Y up, -Z left)
    assert gf.base_link_to_godot_local((1.0, 2.0, 3.0)) == (1.0, 3.0, -2.0)
    assert gf.godot_local_to_base_link((1.0, 3.0, -2.0)) == (1.0, 2.0, 3.0)
    # reversing: negative local X velocity is negative base_link x
    assert gf.godot_local_to_base_link((-0.5, 0.0, 0.0))[0] == -0.5


def test_vehicle_to_map_and_godot_world_agree():
    x, y, yaw = 3.0, -1.0, 0.7
    for px, py in [(1.0, 0.0), (0.0, 1.0), (2.79, -0.8), (-1.0, 0.8)]:
        mx, my = gf.vehicle_to_map(x, y, yaw, px, py)
        pose = gf.map_to_godot_pose(x, y, yaw)
        lx, _, lz = gf.base_link_to_godot_local((px, py, 0.0))
        gx, gz = gf.godot_vehicle_to_world(pose["x"], pose["z"], pose["rot_y"], lx, lz)
        assert gf.godot_to_map_point(gx, gz) == pytest.approx((mx, my), abs=1e-12)


def test_rear_axle_footprint_center():
    vp = VehicleParameters()
    cx, cy = vp.footprint_center
    # the front axle (wheel_base ahead of base_link) lies inside the footprint, ahead of its center
    assert 0.0 < cx < vp.wheel_base
    assert cy == pytest.approx(0.0)
    mx, my = gf.vehicle_to_map(0.0, 0.0, math.pi / 2, vp.wheel_base, 0.0)
    assert (mx, my) == pytest.approx((0.0, vp.wheel_base), abs=1e-12)


def test_state_to_vehicle_state():
    state = {"type": "state", "step": 3, "time": 0.03, "x": 1.0, "z": -2.0, "rot_y": 0.5,
             "v_local": [1.5, 0.0, -0.1], "ang_vel_y": 0.2, "accel_local": [0.3, 0.0, 0.4],
             "steer": -0.1, "accel_actual": 0.3, "gear": 2, "contacts": 0, "contact_names": []}
    vs = gf.state_to_vehicle_state(state)
    assert vs.header.stamp == 30_000_000
    assert vs.pose.xyyaw() == pytest.approx((1.0, 2.0, 0.5))
    assert vs.twist.linear.x == 1.5 and vs.twist.linear.y == pytest.approx(0.1)  # -v_local.z
    assert vs.twist.angular.z == 0.2
    assert vs.acceleration.y == pytest.approx(-0.4)
    assert vs.steering_angle == -0.1  # steering sign unchanged (+left in both frames)
    assert vs.gear == Gear.REVERSE
    assert vs.pose.position.z == 0.0 and vs.pose.orientation.x == vs.pose.orientation.y == 0.0   # planar


def test_state_on_a_world_ground_has_height_and_grade():
    state = {"time": 0.5, "x": 1.0, "z": -2.0, "rot_y": 0.5, "y": 3.25, "pitch": 0.06,     # 6 % up, nose up
             "v_local": [1.0, 0.0, 0.0], "ang_vel_y": 0.0, "accel_local": [0.0, 0.0, 0.0], "steer": 0.0,
             "gear": 4}
    vs = gf.state_to_vehicle_state(state)
    assert vs.pose.position.z == 3.25 and vs.pose.xyyaw() == pytest.approx((1.0, 2.0, 0.5))
    q = vs.pose.orientation
    nose_z = 2.0 * (q.x * q.z - q.w * q.y)              # z of the rotated base_link x axis
    assert nose_z == pytest.approx(math.sin(0.06))      # REP 103 pitch -0.06: nose up


def test_reset_request_scene_conversion():
    vp = VehicleParameters()
    scene = SimulationScene(
        map_xmin=-1.0, map_xmax=10.0, map_ymin=-3.0, map_ymax=5.0,
        obstacles_cx=np.array([4.0]), obstacles_cy=np.array([2.0]), obstacles_yaw=np.array([0.3]),
        obstacles_length=np.array([2.0]), obstacles_width=np.array([1.0]), obstacle_height=1.2,
        initial_pose=Pose2D(1.0, 1.0, math.pi / 2), goal_pose=Pose2D(8.0, -2.0, -1.0), vehicle=vp)
    act = {"steering_angle_limit": None, "steering_time_constant": 0.1}
    req = gf.reset_request(scene, act, 100.0, 7)
    assert req["scene"]["bounds"] == [-1.0, 10.0, -5.0, 3.0]
    ob = req["scene"]["obstacles"][0]
    assert (ob["x"], ob["z"], ob["rot_y"]) == (4.0, -2.0, 0.3)
    assert (ob["length"], ob["width"], ob["height"]) == (2.0, 1.0, 1.2)
    assert req["initial"] == {"x": 1.0, "z": -1.0, "rot_y": pytest.approx(math.pi / 2)}
    assert req["scene"]["goal"]["z"] == 2.0
    assert req["actuator"]["steering_angle_limit"] == vp.max_steer_angle
    assert req["vehicle"]["wheel_base"] == vp.wheel_base


def test_viz_and_step_requests():
    v = gf.viz_request(planned=[(1.0, 2.0)], predicted=np.array([[0.0, -1.0], [1.0, 1.0]]),
                       path=[(3.0, 4.0)], info={"mode": "track", "solve_ms": 0.4})
    assert v["planned"] == [[1.0, -2.0]] and v["info"] == {"mode": "track", "solve_ms": 0.4}
    assert v["predicted"] == [[0.0, 1.0], [1.0, -1.0]]
    assert v["path"] == [[3.0, -4.0]]
    s = gf.step_request(2, -0.5, 0.1, int(Gear.REVERSE), True)
    assert s == {"type": "step", "n": 2, "command": {"accel": -0.5, "steer": 0.1, "gear": 2,
                                                       "emergency": True}}


def test_step_request_signals_and_signal_status():
    cmd = VehicleSignalCommand(turn_indicator=TurnIndicator.RIGHT, hazard_lights=True)
    s = gf.step_request(1, 0.0, 0.0, 0, False, cmd)
    assert s["command"]["signals"] == {"turn_indicator": 2, "hazard_lights": True}
    assert "signals" not in gf.step_request(1, 0.0, 0.0, 0)["command"]   # None = keep the latched state
    st = gf.state_to_signal_status({"time": 0.5, "turn_indicator": 1, "hazard_lights": False,
                                    "left_lamp_on": True, "right_lamp_on": False})
    assert st.header.stamp == 500_000_000 and st.turn_indicator == TurnIndicator.LEFT
    assert (st.hazard_lights, st.left_lamp_on, st.right_lamp_on) == (False, True, False)


def test_a_lidar_scan_is_decoded_into_a_point_cloud():
    import base64
    import math
    import numpy as np
    from doraware.interfaces import PointCloud, decode, encode
    xyz = np.array([[10.0, 0.5, -1.9], [3.0, -2.0, 0.1]], dtype="<f4")
    state = {"time": 1.5, "lidar": {"n": 2, "xyz": base64.b64encode(xyz.tobytes()).decode(),
                                    "label": base64.b64encode(bytes([1, 3])).decode(),
                                    "ring": base64.b64encode(bytes([0, 7])).decode(),
                                    "pose": [2.0, 1.9, -5.0, 0.5]}}
    pc = gf.state_to_point_cloud(state)
    assert pc.header.stamp == 1_500_000_000 and pc.header.frame_id == "lidar"
    assert (pc.sensor_pose.position.x, pc.sensor_pose.position.y, pc.sensor_pose.position.z) == (2.0, 5.0, 1.9)
    assert math.isclose(pc.sensor_pose.yaw, 0.5, abs_tol=1e-9)
    assert pc.x.dtype == np.float32 and list(pc.x) == [10.0, 3.0] and list(pc.ring) == [0, 7]
    assert list(pc.label) == [1, 3]
    back = decode(encode(pc), PointCloud)
    assert np.array_equal(back.z, pc.z) and back.z.dtype == np.float32
    assert gf.state_to_point_cloud({"time": 0.0}) is None


def test_a_camera_frame_is_decoded():
    import base64
    import numpy as np
    jpeg = bytes([0xFF, 0xD8, 0xFF, 0xD9])
    state = {"time": 2.0, "camera": {"jpeg": base64.b64encode(jpeg).decode(), "width": 4, "height": 2,
                                     "fov": 1.3, "pose": [1.0, 1.45, -2.0, 0.0]}}
    im = gf.state_to_camera_image(state)
    assert im.header.frame_id == "camera" and im.header.stamp == 2_000_000_000
    assert bytes(im.data.astype(np.uint8)) == jpeg and (im.width, im.height, im.fov) == (4, 2, 1.3)
    assert (im.sensor_pose.position.x, im.sensor_pose.position.y, im.sensor_pose.position.z) == (1.0, 2.0, 1.45)
    assert gf.state_to_camera_image({"time": 0.0}) is None


def test_a_depth_frame_is_decoded_to_metres_along_the_optical_axis():
    """The GUI's gzipped big-endian centimetre codes -> a depth CameraImage (little-endian,
    zlib) at the camera's pose; depth_m gives metres, NaN where nothing is in range."""
    import base64
    import gzip
    import numpy as np
    import pytest
    from doraware.interfaces.sensing import DEPTH_ENCODING, depth_m
    cm = np.array([[0, 1, 570, 65535], [256, 1000, 0, 2]], dtype=">u2")
    state = {"time": 2.0, "camera": {"jpeg": "", "width": 4, "height": 2, "fov": 1.3, "pose": [1.0, 1.45, -2.0, 0.0],
                                     "depth": base64.b64encode(gzip.compress(cm.tobytes())).decode()}}
    im = gf.state_to_depth_image(state)
    assert im.encoding == DEPTH_ENCODING and (im.width, im.height) == (4, 2) and im.header.stamp == 2_000_000_000
    assert im.sensor_pose.position.y == 2.0
    d = depth_m(im)
    assert d.shape == (2, 4) and np.isnan(d[0, 0]) and np.isnan(d[1, 2])
    assert d[0, 2] == pytest.approx(5.70) and d[0, 3] == pytest.approx(655.35) and d[1, 0] == pytest.approx(2.56)
    no_depth = {"time": 2.0, "camera": {k: v for k, v in state["camera"].items() if k != "depth"}}
    assert gf.state_to_depth_image(no_depth) is None and gf.state_to_depth_image({"time": 0.0}) is None
    with pytest.raises(ValueError):
        depth_m(gf.state_to_camera_image(state))


def test_a_segmentation_frame_is_decoded_to_classes():
    import base64
    import gzip
    import numpy as np
    import pytest
    from doraware.interfaces.sensing import INSTANCE_EGO, INSTANCE_ENCODING, LABEL_ENCODING, SemanticClass, instances, labels
    ids = np.array([[10, 10, 1], [13, 17, 18]], dtype=np.uint8)
    inst = np.array([[0, 0, 0], [301, 0, INSTANCE_EGO]], dtype=np.uint16)       # traffic object 300, the ego
    rgb = np.stack([ids, (inst >> 8).astype(np.uint8), (inst & 255).astype(np.uint8)], axis=-1)
    state = {"time": 1.0, "camera": {"jpeg": "", "width": 3, "height": 2, "fov": 1.3, "pose": [0.0, 1.45, 0.0, 0.0],
                                     "segmentation": base64.b64encode(gzip.compress(rgb.tobytes())).decode()}}
    im = gf.state_to_segmentation_image(state)
    assert im.encoding == LABEL_ENCODING and labels(im).tolist() == ids.tolist()
    ins = gf.state_to_instance_image(state)
    assert ins.encoding == INSTANCE_ENCODING and instances(ins).tolist() == inst.tolist()
    assert SemanticClass(int(labels(im)[1, 0])) == SemanticClass.CAR
    assert gf.state_to_segmentation_image({"time": 0.0}) is None
    with pytest.raises(ValueError):
        labels(gf.state_to_camera_image(state))


def test_environment_and_camera_settings_are_checked_before_the_simulator_starts():
    import copy
    import pytest
    from doraware.core.config import load_config
    from doraware.simulation.plugins.godot.backend import GodotBackend
    cfg = load_config()
    bad = copy.deepcopy(cfg)
    bad["simulation"]["environment"]["weather"] = "snow"
    with pytest.raises(ValueError, match="simulation.environment"):
        GodotBackend(bad["simulation"]["godot"], bad, physics_hz=100.0)
    cam = copy.deepcopy(cfg)
    cam["simulation"]["sensors"]["camera"]["enabled"] = True
    with pytest.raises(ValueError, match="needs the GUI"):
        GodotBackend(cam["simulation"]["godot"], cam, physics_hz=100.0)


def test_camera_pose_to_godot():
    # map (x, y, z, yaw, pitch) -> Godot (X, Y, Z, rot_y, rot_x): a Godot camera looks along its -Z
    from doraware.simulation.plugins.godot.frame import camera_pose
    X, Y, Z, ry, rx = camera_pose([10.0, 20.0, 3.0, 90.0, 15.0])
    assert (X, Y, Z) == (10.0, 3.0, -20.0) and rx == pytest.approx(math.radians(15.0))
    look = (-math.sin(ry), -math.cos(ry))                 # the camera's -Z in the Godot (X, Z) plane
    assert look == pytest.approx((0.0, -1.0), abs=1e-9)   # map +y (north) is Godot -Z
