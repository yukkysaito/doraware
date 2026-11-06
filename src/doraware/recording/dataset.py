"""``doraware dataset``: turn recorded runs into a dataset for learning (E2E driving,
perception, prediction), one sample per sensor tick.

    doraware dataset export results/runs/<run>/<scenario> [more run dirs] --out data/ds

Each run becomes ``<out>/<run name>/`` with

* ``samples.jsonl``: one JSON line per tick with a camera frame or a LiDAR scan:
  ``t`` [s, sim]; ``camera`` / ``lidar``: file names (or null); ``ego``: map pose
  (x, y, yaw of base_link), speed, steering angle, acceleration; ``command``: the
  control command in force; ``objects``: ground truth in the **ego frame** (base_link:
  x forward, y left) with class, box, yaw and velocity; ``lights``: the light of every
  stop line on the route (lane id -> state, ``TrafficLightState``); ``future``: the
  ego's actual future poses in the ego frame at ``FUTURE_STEP`` for ``FUTURE_HORIZON``
  (the usual planning label; shorter near the end of the run); ``route``: lane ids;
* ``camera/<t>.jpg`` (as recorded), ``lidar/<t>.npz`` (``xyz`` float32 in the sensor
  frame, ``label``, ``ring`` uint8, ``sensor_pose``);
* ``meta.json``: the scenario, world, sensor configuration and counts.

Runs record sensors when they are enabled (``simulation.sensors``), e.g.
``doraware run --config configs/town.yaml --suite random --random 50 --gui
--set simulation.sensors.camera.enabled=true simulation.sensors.lidar.enabled=true``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from doraware.interfaces import (CameraImage, ControlCommand, PerceivedObjects, PlanningRequest, PointCloud,
                                 TrafficLights, VehicleState, to_sec)
from doraware.recording.replay import read_topics

FUTURE_STEP = 0.5         # [s]
FUTURE_HORIZON = 3.0      # [s]


def _ego_frame(x: float, y: float, yaw: float, px, py):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = np.asarray(px) - x, np.asarray(py) - y
    return c * dx + s * dy, -s * dx + c * dy


def export_run(run_dir: Path, out: Path) -> Dict:
    run_dir, out = Path(run_dir), Path(out)
    d = read_topics(run_dir, {"camera_image": CameraImage, "lidar_points": PointCloud,
                              "vehicle_state": VehicleState, "ground_truth_objects": PerceivedObjects,
                              "traffic_lights": TrafficLights, "control_command": ControlCommand,
                              "planning_request": PlanningRequest})
    states = d["vehicle_state"]
    if not states:
        raise ValueError(f"{run_dir}: no vehicle states recorded")
    st_t = np.array([to_sec(s.header.stamp) for s in states])
    st_xy = np.array([s.pose.xyyaw() for s in states])
    by_t = lambda msgs: {round(to_sec(m.header.stamp), 3): m for m in msgs}   # noqa: E731
    cams, scans = by_t(d["camera_image"]), by_t(d["lidar_points"])
    objs, lights = by_t(d["ground_truth_objects"]), by_t(d["traffic_lights"])
    cmds = d["control_command"]
    cmd_t = np.array([to_sec(c.header.stamp) for c in cmds]) if cmds else np.zeros(0)
    route = [int(i) for i in d["planning_request"][0].route.lane_ids] if d["planning_request"] else []
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera").mkdir(exist_ok=True)
    (out / "lidar").mkdir(exist_ok=True)
    n = 0
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        for t in sorted(set(cams) | set(scans)):
            k = int(np.argmin(np.abs(st_t - t)))
            s = states[k]
            x, y, yaw = st_xy[k]
            name = f"{t:010.3f}"
            sample = {"t": t, "camera": None, "lidar": None}
            if t in cams:
                (out / "camera" / f"{name}.jpg").write_bytes(cams[t].data.astype(np.uint8).tobytes())
                sample["camera"] = f"camera/{name}.jpg"
            if t in scans:
                pc = scans[t]
                p = pc.sensor_pose
                np.savez_compressed(out / "lidar" / f"{name}.npz", xyz=np.stack([pc.x, pc.y, pc.z], 1),
                                    label=pc.label, ring=pc.ring,
                                    sensor_pose=np.array([p.position.x, p.position.y, p.position.z, p.yaw]))
                sample["lidar"] = f"lidar/{name}.npz"
            sample["ego"] = {"x": x, "y": y, "yaw": yaw, "speed": s.speed, "steering": s.steering_angle,
                             "acceleration": s.acceleration.x}
            if len(cmd_t):
                j = int(np.searchsorted(cmd_t, t + 1e-9)) - 1
                if j >= 0:
                    c = cmds[j]
                    sample["command"] = {"acceleration": c.target_acceleration, "steering": c.target_steering_angle,
                                         "gear": int(c.gear_request)}
            o = objs.get(t)
            if o is not None and len(o.object_id):
                ex, ey = _ego_frame(x, y, yaw, o.x, o.y)
                vx, vy = _ego_frame(0.0, 0.0, yaw, o.velocity_x, o.velocity_y)
                sample["objects"] = [{"id": int(o.object_id[i]), "class": int(o.classification[i]),
                                      "x": float(ex[i]), "y": float(ey[i]), "z": float(o.z[i]),
                                      "yaw": float((o.yaw[i] - yaw + math.pi) % (2 * math.pi) - math.pi),
                                      "length": float(o.length[i]), "width": float(o.width[i]),
                                      "height": float(o.height[i]), "vx": float(vx[i]), "vy": float(vy[i])}
                                     for i in range(len(o.object_id))]
            else:
                sample["objects"] = []
            li = lights.get(t)
            sample["lights"] = ({str(int(a)): int(b) for a, b in zip(li.lane_id, li.state) if int(a) in route}
                                if li is not None else {})
            fut = []
            for h in np.arange(FUTURE_STEP, FUTURE_HORIZON + 1e-9, FUTURE_STEP):
                if t + h > st_t[-1] + 1e-9:
                    break
                m = int(np.argmin(np.abs(st_t - (t + h))))
                fx, fy = _ego_frame(x, y, yaw, st_xy[m, 0], st_xy[m, 1])
                fut.append([round(float(h), 3), float(fx), float(fy),
                            float((st_xy[m, 2] - yaw + math.pi) % (2 * math.pi) - math.pi)])
            sample["future"] = fut
            sample["route"] = route
            f.write(json.dumps(sample) + "\n")
            n += 1
    cfg = {}
    if (run_dir / "config.yaml").is_file():
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    scen = json.loads((run_dir / "scenario.json").read_text()) if (run_dir / "scenario.json").is_file() else {}
    meta = {"run": str(run_dir), "scenario": scen.get("scenario_id", run_dir.name),
            "world": scen.get("world", ""), "attribution": scen.get("attribution", []), "samples": n,
            "cameras": len(cams), "scans": len(scans),
            "sensors": (cfg.get("simulation") or {}).get("sensors", {}),
            "future": {"step": FUTURE_STEP, "horizon": FUTURE_HORIZON},
            "frames": {"objects": "ego (base_link: x forward, y left)", "lidar": "sensor (x forward, y left, z up)"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="doraware dataset", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="export recorded runs as dataset samples")
    ex.add_argument("runs", nargs="+", help="run directories (with recording.mcap)")
    ex.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    total = 0
    for r in a.runs:
        meta = export_run(Path(r), Path(a.out) / Path(r).name)
        print(f"{r}: {meta['samples']} samples ({meta['cameras']} camera frames, {meta['scans']} LiDAR scans)")
        total += meta["samples"]
        if meta["samples"] == 0:
            print(f"{r}: no sensor data recorded (enable simulation.sensors)", file=sys.stderr)
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
