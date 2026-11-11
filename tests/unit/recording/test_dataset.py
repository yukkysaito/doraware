"""``doraware dataset export``: samples from a (small, written here) recording."""
import json
import math
import zlib

import numpy as np

from doraware.interfaces import (CameraImage, ControlCommand, Header, PerceivedObjects, PlanningRequest, PointCloud,
                                 RadarScan,
                                 Pose, Route, TrafficLights, Twist, Vector3, VehicleState, to_ns)
from doraware.interfaces.sensing import DEPTH_ENCODING, LABEL_ENCODING
from doraware.recording.dataset import export_run
from helpers.recording import town_request, write_mcap


_write = write_mcap


def test_export_writes_samples_with_ego_frame_labels_and_the_future(tmp_path):
    msgs = [("planning_request", PlanningRequest(route=Route(lane_ids=np.array([7, 9]))))]
    for k in range(60):                                   # the ego drives north at 2 m/s, 10 Hz states
        t = k * 0.1
        msgs.append(("vehicle_state", VehicleState(header=Header(stamp=to_ns(t)),
                                                   pose=Pose.from_xyyaw(10.0, 2.0 * t, math.pi / 2),
                                                   twist=Twist(linear=Vector3(2.0, 0, 0)))))
        msgs.append(("control_command", ControlCommand(header=Header(stamp=to_ns(t)), target_acceleration=0.1)))
    t = 1.0
    msgs.append(("camera_image", CameraImage(header=Header(stamp=to_ns(t)), width=2, height=1,
                                             data=np.array([0xFF, 0xD8, 0xFF, 0xD9], np.uint8))))
    depth = np.array([[0, 570]], dtype="<u2")
    msgs.append(("depth_image", CameraImage(header=Header(stamp=to_ns(t)), width=2, height=1,
                                            encoding=DEPTH_ENCODING,
                                            data=np.frombuffer(zlib.compress(depth.tobytes()), np.uint8).copy())))
    msgs.append(("segmentation_image", CameraImage(header=Header(stamp=to_ns(t)), width=2, height=1,
                                                   encoding=LABEL_ENCODING,
                                                   data=np.frombuffer(zlib.compress(bytes([10, 13])), np.uint8).copy())))
    msgs.append(("instance_image", CameraImage(header=Header(stamp=to_ns(t)), width=2, height=1,
                                               encoding="instance16_zlib",
                                               data=np.frombuffer(zlib.compress(np.array([0, 7], "<u2").tobytes()),
                                                                  np.uint8).copy())))
    msgs.append(("lidar_points", PointCloud(header=Header(stamp=to_ns(t)), x=np.ones(3, np.float32),
                                            y=np.zeros(3, np.float32), z=np.zeros(3, np.float32),
                                            ring=np.zeros(3, np.uint8), label=np.ones(3, np.uint8))))
    msgs.append(("radar_scan", RadarScan(header=Header(stamp=to_ns(t)), range=np.array([20.0], np.float32),
                                         azimuth=np.array([0.1], np.float32), elevation=np.zeros(1, np.float32),
                                         range_rate=np.array([-2.0], np.float32), label=np.array([3], np.uint8))))
    msgs.append(("ground_truth_objects", PerceivedObjects(
        header=Header(stamp=to_ns(t)), object_id=np.array([5]), classification=np.array([1], np.int8),
        class_probability=np.ones(1), existence_probability=np.ones(1), x=np.array([10.0]), y=np.array([12.0]),
        z=np.array([0.75]), yaw=np.array([math.pi / 2]), length=np.array([4.5]), width=np.array([1.8]),
        height=np.array([1.5]), velocity_x=np.zeros(1), velocity_y=np.array([3.0]), yaw_rate=np.zeros(1))))
    msgs.append(("traffic_lights", TrafficLights(header=Header(stamp=to_ns(t)), lane_id=np.array([7, 8]),
                                                 state=np.array([3, 1], np.int8))))
    run = tmp_path / "run"
    run.mkdir()
    _write(run / "recording.mcap", sorted(msgs, key=lambda m: m[1].header.stamp))
    meta = export_run(run, tmp_path / "ds")
    assert meta["samples"] == 1 and meta["cameras"] == 1 and meta["scans"] == 1 and meta["radar_scans"] == 1
    assert meta["depth_images"] == 1 and meta["segmentation_images"] == 1
    assert set(meta["vehicle"]) == {"front", "rear", "width", "wheel_base"}     # for the e2e observation
    s = json.loads((tmp_path / "ds" / "samples.jsonl").read_text().splitlines()[0])
    assert s["ego"]["y"] == 2.0 and s["command"]["acceleration"] == 0.1
    o = s["objects"][0]                                    # 10 m ahead of the ego (at y = 2), same heading
    assert abs(o["x"] - 10.0) < 1e-9 and abs(o["y"]) < 1e-9 and abs(o["yaw"]) < 1e-9 and abs(o["vx"] - 3.0) < 1e-9
    assert s["lights"] == {"7": 3}                         # only the route's stop lines
    # 5 s horizon, shorter near the end of the recording (states until 5.9 s)
    assert [f[0] for f in s["future"]] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
    assert abs(s["future"][-1][1] - 9.0) < 1e-9 and abs(s["future"][-1][2]) < 1e-9   # 4.5 s at 2 m/s straight ahead
    assert s["route_lanes"] == [7, 9] and "route" not in s   # no lane map: no route observation
    assert (tmp_path / "ds" / s["camera"]).read_bytes() == bytes([0xFF, 0xD8, 0xFF, 0xD9])
    assert np.load(tmp_path / "ds" / s["depth"])["depth_cm"].tolist() == [[0, 570]]
    seg = np.load(tmp_path / "ds" / s["segmentation"])
    assert seg["labels"].tolist() == [[10, 13]] and seg["instances"].tolist() == [[0, 7]]
    z = np.load(tmp_path / "ds" / s["lidar"])
    assert z["xyz"].shape == (3, 3) and z["label"].tolist() == [1, 1, 1]
    r = np.load(tmp_path / "ds" / s["radar"])
    assert r["range"].tolist() == [20.0] and r["range_rate"].tolist() == [-2.0] and r["label"].tolist() == [3]


def test_relabel_lets_the_expert_label_the_recorded_states(tmp_path):
    """DAgger: an ego standing at the start of a town route; lane_follow, replaying the
    recording, would drive off: its plan is the label, the driven (standing) future kept."""
    req = town_request()
    msgs = [("planning_request", req)]
    for k in range(40):
        t = k * 0.1
        msgs.append(("vehicle_state", VehicleState(header=Header(stamp=to_ns(t)),
                                                   pose=Pose.from_xyyaw(req.start.x, req.start.y, req.start.yaw))))
    for t in (1.0, 1.1):
        msgs.append(("lidar_points", PointCloud(header=Header(stamp=to_ns(t)))))
    run = tmp_path / "run"
    run.mkdir()
    write_mcap(run / "recording.mcap", sorted(msgs, key=lambda m: m[1].header.stamp))
    meta = export_run(run, tmp_path / "ds", relabel="lane_follow")
    assert meta["labels"] == "expert:lane_follow" and meta["samples"] == 2
    s = json.loads((tmp_path / "ds" / "samples.jsonl").read_text().splitlines()[1])
    assert all(abs(f[1]) < 1e-9 for f in s["future_driven"])            # it stood
    assert [f[0] for f in s["future"]] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    assert s["future"][-1][1] > 2.0 and abs(s["future"][-1][2]) < 0.5   # the expert drives off along the lane
    assert np.all(np.diff([f[1] for f in s["future"]]) >= -1e-9)
    plain = export_run(run, tmp_path / "plain")
    assert plain["labels"] == "driven"
