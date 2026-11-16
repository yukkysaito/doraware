"""``doraware dataset``: turn recorded runs into a dataset for learning (E2E driving,
perception, prediction), one sample per sensor tick.

    doraware dataset export results/runs/<run>/<scenario> [more run dirs] --out data/ds

Each run becomes ``<out>/<run name>/`` with

* ``samples.jsonl``: one JSON line per tick with a camera frame, a LiDAR or a radar scan:
  ``t`` [s, sim]; ``camera`` / ``depth`` / ``segmentation`` / ``dvs`` / ``lidar`` / ``radar``: file names (or null);
  ``ego``: map pose
  (x, y, yaw of base_link), speed, steering angle, acceleration; ``command``: the
  control command in force; ``objects``: ground truth in the **ego frame** (base_link:
  x forward, y left) with class, box, yaw and velocity; ``lights``: the light of every
  stop line on the route (lane id -> state, ``TrafficLightState``); ``future``: the
  ego's actual future poses in the ego frame at ``FUTURE_STEP`` for ``FUTURE_HORIZON``
  (the usual planning label; shorter near the end of the run); ``route_lanes``: lane ids;
  and what the e2e planner's policies observe (``planning/trajectory_planning/plugins/
  e2e/observation.py``, built by the same functions as online): ``route`` (the route
  centreline ahead in the ego frame), ``goal`` (distance along it), ``lights_ahead``;
* ``camera/<t>.jpg`` (as recorded), ``depth/<t>.npz`` (the camera's depth image: ``depth_cm``
  uint16 height x width, the distance along the optical axis in cm, 0 = out of range;
  ``sensor_pose``), ``segmentation/<t>.npz`` (``labels`` uint8 height x width, ``SemanticClass``;
  ``instances`` uint16, the objects' instance numbers; ``flow`` float16 height x width x 2, the backward
  optical flow [px]; ``sensor_pose``), ``dvs/<t>.npz`` (the event camera's events since the previous
  frame: ``x``, ``y`` uint16, ``polarity`` int8, ``size`` [width, height]), ``lidar/<t>.npz`` (``xyz`` float32 in the sensor
  frame, ``label``, ``ring`` uint8, ``sensor_pose``), ``radar/<t>.npz`` (``range``,
  ``azimuth``, ``elevation``, ``range_rate`` float32 in the sensor frame, ``label``,
  ``sensor_pose``);
* ``meta.json``: the scenario, world, sensor configuration and counts.

Runs record sensors when they are enabled (``simulation.sensors``), e.g.
``doraware run --config configs/town.yaml --suite random --random 50 --gui
--set simulation.sensors.camera.enabled=true simulation.sensors.lidar.enabled=true``.

    doraware dataset train --policy knn data/ds/* --out models/knn.npz

trains a built-in e2e policy (``planning.trajectory_planner.e2e``) on exported runs:
each sample with its ``future`` positions as the label.

    doraware dataset export results/runs/<policy runs>/* --relabel lane_follow --out data/dagger

relabels the runs of a policy for DAgger: an expert trajectory planner (a registered
one, with the run's configuration) replays the recorded vehicle states, ground truth
objects and light states tick by tick and plans from each state; its plan over the
future horizon replaces the driven ``future`` (kept as ``future_driven``). Such
samples teach what to do in the states the policy itself got into, also in runs that
failed (``meta.json`` ``labels``: ``expert:<name>``, so ``train`` uses them whatever the
outcome).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from doraware.interfaces.sensing import DvsEvents, flow_px, instances, labels
from doraware.interfaces import (CameraImage, ControlCommand, PerceivedObjects, PlanningRequest, PointCloud, to_ns,
                                 RadarScan, TrafficLights, VehicleState, to_sec)
from doraware.planning.trajectory_planning.plugins.e2e.observation import (Observation, lights_ahead, objects_in_ego,
                                                                           route_ahead, stop_lines_of, to_ego,
                                                                           vehicle_size)
from doraware.planning.trajectory_planning.plugins.lane_follow.route import RouteError, route_centerline
from doraware.recording.replay import read_topics

FUTURE_STEP = 0.5         # [s]
FUTURE_HORIZON = 5.0      # [s] (timing.trajectory_horizon)


def _expert(name: str, run_dir: Path):
    """The trajectory planner ``name`` with the run's configuration (its ``config.yaml``,
    else the defaults)."""
    from doraware.core.config import load_config
    from doraware.planning.trajectory_planning.registry import TRAJECTORY_PLANNERS
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) if (run_dir / "config.yaml").is_file() \
        else load_config()
    section = cfg["planning"]["trajectory_planner"]
    return TRAJECTORY_PLANNERS.create_from_section({"type": name, name: section[name]}, cfg)


def _future_of(traj, x: float, y: float, yaw: float) -> List[list]:
    """A Trajectory's positions every FUTURE_STEP for FUTURE_HORIZON in the ego frame of
    (x, y, yaw): [[t, x, y, yaw], ...] like the driven future."""
    out = []
    for h in np.arange(FUTURE_STEP, FUTURE_HORIZON + 1e-9, FUTURE_STEP):
        k = int(round(h / traj.time_step))
        if k >= len(traj.x):
            break
        fx, fy = to_ego(x, y, yaw, traj.x[k], traj.y[k])
        out.append([round(float(h), 3), float(fx), float(fy),
                    float((traj.yaw[k] - yaw + math.pi) % (2 * math.pi) - math.pi)])
    return out


def export_run(run_dir: Path, out: Path, relabel: Optional[str] = None) -> Dict:
    """Export one run (see the module doc); ``relabel``: the name of an expert trajectory
    planner whose plans become the samples' ``future`` (DAgger)."""
    run_dir, out = Path(run_dir), Path(out)
    d = read_topics(run_dir, {"camera_image": CameraImage, "depth_image": CameraImage,
                              "segmentation_image": CameraImage, "instance_image": CameraImage,
                              "flow_image": CameraImage, "dvs_events": DvsEvents, "lidar_points": PointCloud, "radar_scan": RadarScan,
                              "vehicle_state": VehicleState, "ground_truth_objects": PerceivedObjects,
                              "traffic_lights": TrafficLights, "control_command": ControlCommand,
                              "planning_request": PlanningRequest})
    states = d["vehicle_state"]
    if not states:
        raise ValueError(f"{run_dir}: no vehicle states recorded")
    st_t = np.array([to_sec(s.header.stamp) for s in states])
    st_xy = np.array([s.pose.xyyaw() for s in states])
    by_t = lambda msgs: {round(to_sec(m.header.stamp), 3): m for m in msgs}   # noqa: E731
    cams, scans, radars = by_t(d["camera_image"]), by_t(d["lidar_points"]), by_t(d["radar_scan"])
    objs, lights = by_t(d["ground_truth_objects"]), by_t(d["traffic_lights"])
    depths, segs, insts = by_t(d["depth_image"]), by_t(d["segmentation_image"]), by_t(d["instance_image"])
    flows, dvss = by_t(d["flow_image"]), by_t(d["dvs_events"])
    cmds = d["control_command"]
    cmd_t = np.array([to_sec(c.header.stamp) for c in cmds]) if cmds else np.zeros(0)
    route = [int(i) for i in d["planning_request"][0].route.lane_ids] if d["planning_request"] else []
    path, stop_lines = None, []
    if d["planning_request"]:
        req = d["planning_request"][0]
        try:
            path = route_centerline(req.lanes, req.route, req.start, req.goal)
            stop_lines = stop_lines_of(req.lanes, req.route)
        except (RouteError, KeyError, ValueError, IndexError):
            path = None                       # no lane map (e.g. a parking run): no route observation
    expert = None
    if relabel:
        if path is None:
            raise ValueError(f"{run_dir}: no lane map and route: nothing for the expert {relabel!r} to plan on")
        expert = _expert(relabel, run_dir)
        expert.plan(d["planning_request"][0], states[0], states[0].header.stamp)
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera").mkdir(exist_ok=True)
    (out / "lidar").mkdir(exist_ok=True)
    if radars:
        (out / "radar").mkdir(exist_ok=True)
    if depths:
        (out / "depth").mkdir(exist_ok=True)
    if segs:
        (out / "segmentation").mkdir(exist_ok=True)
    if dvss:
        (out / "dvs").mkdir(exist_ok=True)
    n = 0
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        for t in sorted(set(cams) | set(scans) | set(radars)):
            k = int(np.argmin(np.abs(st_t - t)))
            s = states[k]
            x, y, yaw = st_xy[k]
            name = f"{t:010.3f}"
            sample = {"t": t, "camera": None, "depth": None, "segmentation": None, "dvs": None, "lidar": None,
                      "radar": None}
            if t in cams:
                (out / "camera" / f"{name}.jpg").write_bytes(cams[t].data.astype(np.uint8).tobytes())
                sample["camera"] = f"camera/{name}.jpg"
            if t in depths:
                dm = depths[t]
                p = dm.sensor_pose
                cm = np.frombuffer(zlib.decompress(dm.data.tobytes()), dtype="<u2").reshape(dm.height, dm.width)
                np.savez_compressed(out / "depth" / f"{name}.npz", depth_cm=cm,
                                    sensor_pose=np.array([p.position.x, p.position.y, p.position.z, p.yaw]))
                sample["depth"] = f"depth/{name}.npz"
            if t in segs:
                sg = segs[t]
                p = sg.sensor_pose
                extra = {"instances": instances(insts[t])} if t in insts else {}
                if t in flows:
                    extra["flow"] = flow_px(flows[t]).astype(np.float16)
                np.savez_compressed(out / "segmentation" / f"{name}.npz", labels=labels(sg), **extra,
                                    sensor_pose=np.array([p.position.x, p.position.y, p.position.z, p.yaw]))
                sample["segmentation"] = f"segmentation/{name}.npz"
            if t in dvss:
                ev = dvss[t]
                np.savez_compressed(out / "dvs" / f"{name}.npz", x=ev.x, y=ev.y, polarity=ev.polarity,
                                    size=np.array([ev.width, ev.height]))
                sample["dvs"] = f"dvs/{name}.npz"
            if t in scans:
                pc = scans[t]
                p = pc.sensor_pose
                np.savez_compressed(out / "lidar" / f"{name}.npz", xyz=np.stack([pc.x, pc.y, pc.z], 1),
                                    label=pc.label, ring=pc.ring,
                                    sensor_pose=np.array([p.position.x, p.position.y, p.position.z, p.yaw]))
                sample["lidar"] = f"lidar/{name}.npz"
            if t in radars:
                rs = radars[t]
                p = rs.sensor_pose
                np.savez_compressed(out / "radar" / f"{name}.npz", range=rs.range, azimuth=rs.azimuth,
                                    elevation=rs.elevation, range_rate=rs.range_rate, label=rs.label,
                                    sensor_pose=np.array([p.position.x, p.position.y, p.position.z, p.yaw]))
                sample["radar"] = f"radar/{name}.npz"
            sample["ego"] = {"x": x, "y": y, "yaw": yaw, "speed": s.speed, "steering": s.steering_angle,
                             "acceleration": s.acceleration.x}
            if len(cmd_t):
                j = int(np.searchsorted(cmd_t, t + 1e-9)) - 1
                if j >= 0:
                    c = cmds[j]
                    sample["command"] = {"acceleration": c.target_acceleration, "steering": c.target_steering_angle,
                                         "gear": int(c.gear_request)}
            sample["objects"] = objects_in_ego(objs.get(t), x, y, yaw)
            li = lights.get(t)
            sample["lights"] = ({str(int(a)): int(b) for a, b in zip(li.lane_id, li.state) if int(a) in route}
                                if li is not None else {})
            if path is not None:
                pts, goal = route_ahead(path, x, y, yaw)
                light_map = {int(a): int(b) for a, b in zip(li.lane_id, li.state)} if li is not None else None
                sample.update(Observation(t=t, speed=0.0, steering=0.0, acceleration=0.0, route=pts, goal=goal,
                                          lights=lights_ahead(path, stop_lines, light_map, x, y)).to_json())
            fut = []
            for h in np.arange(FUTURE_STEP, FUTURE_HORIZON + 1e-9, FUTURE_STEP):
                if t + h > st_t[-1] + 1e-9:
                    break
                m = int(np.argmin(np.abs(st_t - (t + h))))
                fx, fy = to_ego(x, y, yaw, st_xy[m, 0], st_xy[m, 1])
                fut.append([round(float(h), 3), float(fx), float(fy),
                            float((st_xy[m, 2] - yaw + math.pi) % (2 * math.pi) - math.pi)])
            sample["future"] = fut
            if expert is not None:              # the expert's plan from this state replaces the driven future
                if t in objs:
                    expert.on_input("objects", objs[t])
                if li is not None:
                    expert.on_input("traffic_lights", li)
                sample["future_driven"] = fut
                sample["future"] = _future_of(expert.trajectory_at(s, to_ns(t)), x, y, yaw)
            sample["route_lanes"] = route
            f.write(json.dumps(sample) + "\n")
            n += 1
    cfg = {}
    if (run_dir / "config.yaml").is_file():
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    scen = json.loads((run_dir / "scenario.json").read_text()) if (run_dir / "scenario.json").is_file() else {}
    result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").is_file() else {}
    meta = {"run": str(run_dir), "scenario": scen.get("scenario_id", run_dir.name),
            "outcome": result.get("outcome"), "labels": f"expert:{relabel}" if relabel else "driven",
            "world": scen.get("world", ""), "attribution": scen.get("attribution", []), "samples": n,
            "cameras": len(cams), "depth_images": len(depths), "segmentation_images": len(segs), "scans": len(scans), "radar_scans": len(radars),
            "sensors": (cfg.get("simulation") or {}).get("sensors", {}),
            "future": {"step": FUTURE_STEP, "horizon": FUTURE_HORIZON},
            "vehicle": vehicle_size(d["planning_request"][0].vehicle) if d["planning_request"] else {},
            "frames": {"objects": "ego (base_link: x forward, y left)", "lidar": "sensor (x forward, y left, z up)",
                       "radar": "sensor (polar: azimuth + left, elevation + up)"}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def training_samples(dataset_dir: Path, step: float):
    """(Observation, future positions (n, 2)) of every sample with a sensor measurement
    of an exported run, the future at ``step`` apart (as exported: ``FUTURE_STEP``)."""
    dataset_dir = Path(dataset_dir)
    meta = json.loads((dataset_dir / "meta.json").read_text())
    if abs(float(meta["future"]["step"]) - step) > 1e-9:
        raise ValueError(f"{dataset_dir}: future step {meta['future']['step']} s, the policy needs {step} s")
    mount = ((meta.get("sensors") or {}).get("lidar") or {}).get("mount", [0.0, 0.0, 0.0])
    radar_mount = ((meta.get("sensors") or {}).get("radar") or {}).get("mount", [0.0, 0.0, 0.0])
    vehicle = meta.get("vehicle") or {}
    with open(dataset_dir / "samples.jsonl", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            if "route" not in sample:
                continue                      # no route observation (no lane map)
            future = np.array([[p[1], p[2]] for p in sample["future"]]).reshape(-1, 2)
            yield Observation.from_sample(sample, dataset_dir, mount, vehicle=vehicle, radar_mount=radar_mount), future


def train(policy: str, datasets: List[Path], out: Path, params: Optional[dict] = None,
          include_failed: bool = False) -> int:
    """Train the built-in e2e policy ``policy`` on exported runs; returns the number of runs used."""
    from doraware.planning.trajectory_planning.plugins.e2e.policy import policy_class
    cls = policy_class(policy)
    used = []
    for d in datasets:
        meta = json.loads((Path(d) / "meta.json").read_text())
        outcome = meta.get("outcome")
        expert = str(meta.get("labels", "driven")).startswith("expert:")   # relabelled: any outcome teaches
        if outcome != "goal_reached" and not include_failed and not expert:
            print(f"{d}: skipped (outcome {outcome}; an expert demonstration should reach its goal)",
                  file=sys.stderr)
            continue
        used.append(Path(d))
    if not used:
        raise ValueError("no runs to train on")

    def samples():
        for d in used:
            yield from training_samples(d, cls.step)
    model = cls.train(samples(), params or {})
    model.save(out)
    return len(used)


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["helios"]:                       # LiDAR scans by HELIOS++ (recording/helios.py)
        from doraware.recording.helios import main as helios_main
        return helios_main(argv[1:])
    ap = argparse.ArgumentParser(prog="doraware dataset", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="export recorded runs as dataset samples")
    ex.add_argument("runs", nargs="+", help="run directories (with recording.mcap)")
    ex.add_argument("--out", required=True)
    ex.add_argument("--relabel", default=None, metavar="PLANNER",
                    help="DAgger: an expert trajectory planner (e.g. lane_follow) labels the recorded states")
    sub.add_parser("helios", help="LiDAR scans of runs simulated by HELIOS++ (doraware dataset helios -h)")
    tr = sub.add_parser("train", help="train a built-in e2e policy on exported runs")
    tr.add_argument("datasets", nargs="+", help="exported run directories (with samples.jsonl)")
    tr.add_argument("--policy", default="knn")
    tr.add_argument("--out", required=True, help="model file (planning.trajectory_planner.e2e.model)")
    tr.add_argument("--include-failed", action="store_true", help="also runs that did not reach their goal")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        n = train(a.policy, [Path(d) for d in a.datasets], Path(a.out), include_failed=a.include_failed)
        print(f"{a.policy} policy trained on {n} run(s): {a.out}")
        return 0
    total = 0
    for r in a.runs:
        meta = export_run(Path(r), Path(a.out) / Path(r).name, relabel=a.relabel)
        print(f"{r}: {meta['samples']} samples ({meta['cameras']} camera frames, {meta['scans']} LiDAR scans)")
        total += meta["samples"]
        if meta["samples"] == 0:
            print(f"{r}: no sensor data recorded (enable simulation.sensors)", file=sys.stderr)
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
