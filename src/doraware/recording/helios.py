"""``doraware dataset helios``: LiDAR scans of a recorded run simulated by HELIOS++
(https://github.com/3dgeo-heidelberg/helios), a physically based laser scanning simulator
(beam divergence, multiple returns, intensity), as an optional, external alternative to the
simulator's ray-cast LiDAR:

    doraware dataset helios results/runs/<run>/<scenario> --out data/ds \\
        --helios-python ~/anaconda3/envs/helios/bin/python [--scanner vlp16|hdl64] [--start 0 --end 30]

writes ``<out>/<run name>/lidar_helios/<t>.npz`` per revolution (one per 0.1 s): ``xyz`` float32
in the sensor frame (x forward, y left, z up; each return in the sensor's pose when it was
fired: a real rotating LiDAR's motion distortion), ``ring`` uint8 (the channel, 0 = lowest),
``label`` uint8 (``PointLabel``), ``object_id`` int64 (the ground truth object hit, 0: the
world, -1: the ego's own body), ``intensity`` float32, ``return_number`` / ``returns`` uint8, ``t`` float32 (its time
from the scan's start [s]) and ``sensor_pose`` (x, y, z, yaw in the map frame at the start), and
``lidar_helios.json`` (scanner, mount, frames, the HELIOS++ version's terms).

The scene: the world's meshes (its GLB layers, converted once to OBJ in the map frame under
``$DORAWARE_CACHE_DIR/helios/<world>/``: road, ground and outskirts layers label GROUND, buildings
STATIC), its street furniture (the collision footprints as prisms: trunks, poles, fences, walls,
hedges, benches; STATIC) and its trees' crowns (leaves scattered in an ellipsoid of the GUI's
crown size, so beams pass through the gaps; STATIC) and, per revolution, the recorded ground truth objects as boxes at their poses at the
revolution's middle (each revolution is a HELIOS++ survey of its own, with the ego's recorded
trajectory: exact object poses without HELIOS++'s dynamic motions). The sensor sits at the run's
``simulation.sensors.lidar.mount``. The poles stand at their real heights with the street lights'
arms and lamps and the signal heads (boxes), and the ego's own body (a box of its size: it hides
what lies under the sensor's lower beams, as on a real car). Not in the scene: sign boards. HELIOS++ is GPL-3.0-or-later / LGPL-3.0-or-later and not part of
doraware: install it in an environment of its own (``conda create -n helios -c conda-forge
helios``) and pass its Python; it runs ``recording/helios_runner.py`` there as a separate process.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from doraware.interfaces import ObjectClass, PerceivedObjects, VehicleState
from doraware.interfaces.sensing import PointLabel
from doraware.recording.replay import read_topics

FRAME = 0.1                 # [s] one revolution (10 Hz)
EGO_PART = 999              # the ego body's part id (its returns: object id -1)
REACH = 120.0               # [m] objects further from the ego than this are left out of a revolution's scene
SCANNERS = {"vlp16": "vlp16", "hdl64": "velodyne_hdl-64e"}      # name -> pyhelios data/scanners_tls.xml id
PULSE_HZ = {"vlp16": 18750, "hdl64": 20833}                     # per channel (the sensors' firing rates)
GROUND_KINDS = ("roads", "other")                               # manifest layer kinds labelled GROUND
VEHICLES = (ObjectClass.CAR, ObjectClass.TRUCK, ObjectClass.BUS, ObjectClass.MOTORCYCLE, ObjectClass.BICYCLE)
# columns of pyhelios.outputToNumpy's measurements
X, Y, Z, OBJ, INTENSITY, RET, NRET, GPS = 0, 1, 2, 14, 9, 12, 11, 16


def world_objs(world_dir: Path, manifest, cache: Path) -> List[Tuple[Path, int]]:
    """The world's GLB layers as OBJ files in the map frame (x east, y north, z up; glTF is the
    Godot frame: map y = -z, map z = y), written once; with their ``PointLabel``."""
    from doraware.worlds.gltf import read_glb_meshes
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for layer in manifest.layers:
        name, kind = layer.name, layer.kind
        src = world_dir / layer.file
        obj = cache / f"{name}.obj"
        if not obj.exists() or obj.stat().st_mtime < src.stat().st_mtime:
            tmp = obj.with_suffix(".tmp")
            with open(tmp, "w") as f:
                off = 1
                for p, idx in read_glb_meshes(src):
                    np.savetxt(f, np.c_[p[:, 0], -p[:, 2], p[:, 1]], fmt="v %.3f %.3f %.3f")
                    np.savetxt(f, idx + off, fmt="f %d %d %d")
                    off += len(p)
            tmp.replace(obj)
        out.append((obj, int(PointLabel.GROUND if kind in GROUND_KINDS else PointLabel.STATIC)))
    for name, make, src in (("furniture", _footprint_prisms, getattr(manifest, "collision", "")),
                            ("crowns", _tree_crowns, getattr(manifest, "furniture", "")),
                            ("heads", _furniture_heads, getattr(manifest, "furniture", ""))):
        if not src or not (world_dir / src).exists():
            continue
        obj = cache / f"{name}.obj"
        if not obj.exists() or obj.stat().st_mtime < (world_dir / src).stat().st_mtime:
            tmp = obj.with_suffix(".tmp")
            p, idx = make(json.loads((world_dir / src).read_text(encoding="utf-8")))
            with open(tmp, "w") as f:
                np.savetxt(f, p, fmt="v %.3f %.3f %.3f")
                np.savetxt(f, idx + 1, fmt="f %d %d %d")
            tmp.replace(obj)
        out.append((obj, int(PointLabel.STATIC)))
    return out


def _footprint_prisms(collision: dict) -> Tuple[np.ndarray, np.ndarray]:
    """The street furniture's collision footprints (trunks, poles, fences, walls, hedges, benches
    ...; the buildings are in the meshes) as closed prisms from their base to their top."""
    pts, tris = [], []
    for poly in collision.get("polygons", []):
        if poly.get("kind") in ("building", "island"):
            continue
        ring = np.asarray(poly["points"], float)
        if len(ring) > 1 and np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        n, base = len(ring), sum(len(p) for p in pts)
        if n < 3:
            continue
        lo, hi = float(poly.get("base", 0.0)), float(poly.get("top", 3.0))
        hi = max(hi, POLE_TOPS.get(poly.get("kind"), hi))       # (the footprints stop at 3 m)
        pts.append(np.r_[np.c_[ring, np.full(n, lo)], np.c_[ring, np.full(n, hi)]])
        for i in range(n):                                    # sides
            j = (i + 1) % n
            tris += [(base + i, base + j, base + n + j), (base + i, base + n + j, base + n + i)]
        for i in range(1, n - 1):                             # caps (convex footprints: a fan)
            tris += [(base, base + i + 1, base + i), (base + n, base + n + i, base + n + i + 1)]
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.concatenate(pts), np.array(tris, dtype=np.int64)


POLE_TOPS = {"light": 8.3, "signal": 6.0, "utility_pole": 10.0}    # [m] the poles' real heights (gui/street_view.gd)


def _furniture_heads(furniture: dict) -> Tuple[np.ndarray, np.ndarray]:
    """What the poles carry, as boxes: the street lights' arms and lamp heads (along their yaw,
    gui/street_view.gd), the vehicle signal heads at their height with an arm from the pole, the
    pedestrian signal heads on theirs."""
    parts = []
    k = 0.15                                                  # the kerb (sidewalk) height
    for lt in furniture.get("lights", []):
        x, y, yaw = float(lt[0]), float(lt[1]), float(lt[2])
        c, s = math.cos(yaw), math.sin(yaw)
        parts.append(_box(x + c * 0.9, y + s * 0.9, 8.15 + k, yaw, 1.9, 0.08, 0.08))
        parts.append(_box(x + c * 1.75, y + s * 1.75, 8.1 + k, yaw, 0.75, 0.32, 0.14))
    for sg in furniture.get("signals", []):
        x, y, z, yaw = float(sg["x"]), float(sg["y"]), float(sg["z"]), float(sg["yaw"])
        if sg.get("kind") == "vehicle":
            parts.append(_box(x, y, z + 0.2, yaw + math.pi / 2, 1.25, 0.35, 0.4))   # the head across the lane
            px, py = sg.get("pole", [x, y])
            d = math.hypot(x - px, y - py)
            if d > 0.2:
                parts.append(_box((x + px) / 2, (y + py) / 2, z + 0.45, math.atan2(y - py, x - px), d, 0.1, 0.1))
        else:
            parts.append(_box(x, y, z + 0.35, yaw, 0.3, 0.35, 0.7))
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    off = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    return np.concatenate([v for v, _ in parts]), np.concatenate([f + o for (_, f), o in zip(parts, off)])


# a tree kind's crown (gui/street_view.gd _tree_spec, for a tree of scale 1): the middle's height, the
# horizontal and vertical half sizes [m]
CROWNS = {"zelkova": (6.6, 3.6, 2.3), "cherry": (4.6, 3.8, 1.6), "ginkgo": (7.0, 1.8, 3.6), "pine": (6.0, 2.2, 2.4)}
LEAF = 0.25                 # [m] the side of a leaf triangle
LEAF_DENSITY = 6.0          # leaf triangles per m^3 of crown (a LiDAR sees partly through)


def _tree_crowns(furniture: dict) -> Tuple[np.ndarray, np.ndarray]:
    """The trees' crowns as leaves: small triangles at random places and angles in an ellipsoid
    (seeded per tree), so beams pass through the gaps as through foliage (the trunks are in the
    footprints)."""
    pts = []
    for t in furniture.get("trees", []):
        x, y, kind = float(t[0]), float(t[1]), str(t[2])
        sc = float(t[3]) if len(t) > 3 else 1.0
        cz, r, h = (v * sc for v in CROWNS.get(kind, CROWNS["zelkova"]))
        rng = np.random.default_rng(abs(hash((round(x, 2), round(y, 2)))) % (1 << 32))
        n = int(LEAF_DENSITY * 4.0 / 3.0 * math.pi * r * r * h)
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        c = u * rng.random((n, 1)) ** (1 / 3) * np.array([r, r, h]) + np.array([x, y, cz])
        a, b = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(a, b)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        pts.append(np.stack([c, c + a * LEAF, c + b * LEAF], 1).reshape(-1, 3))
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    p = np.concatenate(pts)
    return p, np.arange(len(p), dtype=np.int64).reshape(-1, 3)


def _box(x: float, y: float, z: float, yaw: float, length: float, width: float, height: float):
    """A box (centre x, y, z; yaw about z): 8 corners and 12 outward triangles (0-based)."""
    c, s = math.cos(yaw), math.sin(yaw)
    v = [(x + c * a - s * b, y + s * a + c * b, z + h) for a in (-length / 2, length / 2)
         for b in (-width / 2, width / 2) for h in (-height / 2, height / 2)]
    f = []
    for q in ((1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)):
        f += [(q[0] - 1, q[1] - 1, q[2] - 1), (q[0] - 1, q[2] - 1, q[3] - 1)]
    return np.array(v), np.array(f, dtype=np.int64)


def box_obj(path: Path, x: float, y: float, z: float, yaw: float, length: float, width: float, height: float) -> None:
    """A box (centre x, y, z; yaw about z) as an OBJ of 12 outward triangles."""
    v, f = _box(x, y, z, yaw, length, width, height)
    with open(path, "w") as fh:
        np.savetxt(fh, v, fmt="v %.4f %.4f %.4f")
        np.savetxt(fh, f + 1, fmt="f %d %d %d")


def _part(pid: int, obj: Path) -> str:
    return (f'<part id="{pid}"><filter type="objloader"><param type="string" key="filepath" value="{obj}" />'
            f'<param type="string" key="up" value="z" /></filter></part>')


class Track:
    """The sensor's recorded poses: map x, y, z and yaw at any time (linear between states)."""

    def __init__(self, states: Sequence[VehicleState], mount: Sequence[float]):
        self.t = np.array([s.header.stamp / 1e9 for s in states])
        p = np.array([s.pose.xyyaw() for s in states])
        zs = np.array([s.pose.position.z for s in states])
        mx, my, mz = (float(v) for v in mount)
        yaw = np.unwrap(p[:, 2])
        self.x = p[:, 0] + mx * np.cos(yaw) - my * np.sin(yaw)
        self.y = p[:, 1] + mx * np.sin(yaw) + my * np.cos(yaw)
        self.z = zs + mz
        self.yaw = yaw
        self.mount = (mx, my, mz)

    def base_at(self, t):
        """base_link (map x, y, ground z, yaw) at ``t``."""
        x, y, z, yaw = self.at(t)
        mx, my, mz = self.mount
        return x - mx * math.cos(yaw) + my * math.sin(yaw), y - mx * math.sin(yaw) - my * math.cos(yaw), z - mz, yaw

    def at(self, t):
        return tuple(np.interp(t, self.t, a) for a in (self.x, self.y, self.z, self.yaw))


def write_inputs(work: Path, track: Track, objects: Sequence[PerceivedObjects], statics: List[Tuple[Path, int]],
                 scanner: str, t0: float, t1: float, data: str = "data", ego: Optional[Dict] = None) -> List[Dict]:
    """Per revolution from t0: a scene (the world and the objects' boxes at its middle), a survey
    (the scanner along the ego's trajectory for FRAME, its head going on from the last one) and
    what each part id is. Returns the frames: start time, part id -> (label, object id)."""
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "trajectory.csv", "w") as f:              # time from t0, roll, pitch, yaw [deg], x, y, z
        for t in np.arange(max(t0 - 0.2, track.t[0]), min(t1 + 0.2, track.t[-1]), 0.01):
            x, y, z, yaw = track.at(t)
            f.write(f"{t - t0:.3f},0,0,{math.degrees(yaw):.5f},{x:.4f},{y:.4f},{z:.4f}\n")
    (work / "platform.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<document><platform id="ego" name="ego" type="linearpath">'
        '<scannerMount x="0" y="0" z="0" rotations="local"><rot axis="z" angle_deg="0" /></scannerMount>'
        '</platform></document>\n')
    stamps = np.array([o.header.stamp / 1e9 for o in objects]) if objects else np.zeros(0)
    static_parts = "\n".join(_part(k + 1, obj) for k, (obj, _) in enumerate(statics))
    frames = []
    n = int(math.floor((t1 - t0) / FRAME + 1e-9))
    for f in range(n):
        a = t0 + f * FRAME
        parts, ids = [], {k + 1: (lab, 0) for k, (_, lab) in enumerate(statics)}
        if len(stamps):
            o = objects[int(np.argmin(np.abs(stamps - (a + FRAME / 2))))]
            ex, ey, _, _ = track.at(a + FRAME / 2)
            for k in range(len(o)):
                if math.hypot(float(o.x[k]) - ex, float(o.y[k]) - ey) > REACH:
                    continue
                pid = 1000 + k
                obj = work / f"f{f:05d}_{pid}.obj"
                box_obj(obj, float(o.x[k]), float(o.y[k]), float(o.z[k]), float(o.yaw[k]), float(o.length[k]),
                        float(o.width[k]), float(o.height[k]))
                parts.append(_part(pid, obj))
                cls = ObjectClass(int(o.classification[k]))
                lab = PointLabel.PEDESTRIAN if cls == ObjectClass.PEDESTRIAN else \
                    PointLabel.VEHICLE if cls in VEHICLES else PointLabel.OBSTACLE
                ids[pid] = (int(lab), int(o.object_id[k]))
        if ego is not None:                                # the ego's own body (it hides what is under
            bx, by, bz, byaw = track.base_at(a + FRAME / 2)   # the sensor's lower beams: object id -1)
            cx, cy = ego["centre"]
            obj = work / f"f{f:05d}_ego.obj"
            box_obj(obj, bx + cx * math.cos(byaw) - cy * math.sin(byaw), by + cx * math.sin(byaw) + cy * math.cos(byaw),
                    bz + ego["height"] / 2.0, byaw, ego["length"], ego["width"], ego["height"])
            parts.append(_part(EGO_PART, obj))
            ids[EGO_PART] = (int(PointLabel.VEHICLE), -1)
        (work / f"scene_{f:05d}.xml").write_text(
            f'<?xml version="1.0" encoding="UTF-8"?>\n<document><scene id="s" name="s">\n{static_parts}\n'
            + "\n".join(parts) + "\n</scene></document>\n")
        head = 0.0                                                       # (each revolution from the same angle)
        (work / f"survey_{f:05d}.xml").write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<document><survey name="f{f}" scene="{work}/scene_{f:05d}.xml#s" platform="interpolated" basePlatform="{work}/platform.xml#ego" scanner="{data}/scanners_tls.xml#{SCANNERS[scanner]}">
<leg><platformSettings trajectory="{work}/trajectory.csv" tIndex="0" xIndex="4" yIndex="5" zIndex="6" rollIndex="1" pitchIndex="2" yawIndex="3"
 slopeFilterThreshold="0.0" toRadians="true" syncGPSTime="false" tStart="{f * FRAME:.4f}" tEnd="{(f + 1) * FRAME:.4f}" teleportToStart="true"/>
<scannerSettings active="true" pulseFreq_hz="{PULSE_HZ[scanner]}" scanFreq_hz="0" headRotatePerSec_deg="{360.0 / FRAME:.1f}" headRotateStart_deg="{head:.3f}" headRotateStop_deg="{head + 360.0:.3f}" trajectoryTimeInterval_s="0.01"/>
</leg></survey></document>
''')
        frames.append({"t": a, "ids": ids})
    return frames


def channel_elevations(scanner_xml: str, scanner_id: str) -> np.ndarray:
    """The channels' elevation angles [rad] of a pyhelios scanner (its <channel> beam origins'
    rotations about x), sorted: index = ring."""
    m = re.search(rf'<scanner\s+id\s*=\s*"{re.escape(scanner_id)}".*?</scanner>', scanner_xml, re.S)
    if m is None:
        raise ValueError(f"scanner {scanner_id!r} not in pyhelios' scanners_tls.xml")
    angles = [float(a) for a in re.findall(r'<rot\s+axis="x"\s+angle_deg="([-0-9.]+)"', m.group(0))]
    return np.radians(np.sort(np.array(angles)))


def to_scan(meas: np.ndarray, traj: np.ndarray, frame: Dict, track: Track, elevations: np.ndarray) -> Dict:
    """One revolution's returns (map frame) into the sensor frame of the moment each was fired."""
    t_start = frame["t"]
    # the scan starts at the trajectory's first GPS time (pyhelios gives it in ns, the returns' in s)
    gps0 = float(traj[:, 3].min()) * 1e-9 if len(traj) else float(meas[:, GPS].min()) if len(meas) else 0.0
    tt = t_start + (meas[:, GPS] - gps0)
    sx, sy, sz, syaw = track.at(tt)
    dx, dy, dz = meas[:, X] - sx, meas[:, Y] - sy, meas[:, Z] - sz
    c, s = np.cos(syaw), np.sin(syaw)
    x, y = c * dx + s * dy, -s * dx + c * dy
    elev = np.arctan2(dz, np.hypot(x, y))
    ring = np.abs(elev[:, None] - elevations[None, :]).argmin(axis=1) if len(elevations) else np.zeros(len(meas))
    ids = frame["ids"]
    pid = meas[:, OBJ].astype(np.int64)
    lab = np.array([ids.get(int(p), (int(PointLabel.UNKNOWN), 0))[0] for p in pid], dtype=np.uint8)
    oid = np.array([ids.get(int(p), (0, 0))[1] for p in pid], dtype=np.int64)
    p0 = track.at(t_start)
    return {"xyz": np.stack([x, y, dz], 1).astype(np.float32), "ring": ring.astype(np.uint8), "label": lab,
            "object_id": oid, "intensity": meas[:, INTENSITY].astype(np.float32),
            "return_number": meas[:, RET].astype(np.uint8), "returns": meas[:, NRET].astype(np.uint8),
            "t": (tt - t_start).astype(np.float32), "sensor_pose": np.array(p0, dtype=float)}


def export_helios(run_dir: Path, out: Path, python: str, scanner: str = "vlp16", start: Optional[float] = None,
                  end: Optional[float] = None, workers: int = 4) -> Dict:
    """Simulate the run's LiDAR revolutions with HELIOS++ (see the module doc)."""
    from doraware.worlds.registry import cache_dir, require_world
    if scanner not in SCANNERS:
        raise ValueError(f"unknown scanner {scanner!r}; available: {sorted(SCANNERS)}")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    scene = json.loads((run_dir / "scenario.json").read_text(encoding="utf-8"))
    world = (scene.get("scene") or scene).get("world") or ""
    if not world:
        raise ValueError(f"{run_dir}: not a run in a world (no world geometry to scan)")
    world_dir, manifest = require_world(world)
    d = read_topics(run_dir, {"vehicle_state": VehicleState, "ground_truth_objects": PerceivedObjects})
    states, objects = d["vehicle_state"], d["ground_truth_objects"]
    if len(states) < 2:
        raise ValueError(f"{run_dir}: no vehicle states recorded")
    mount = ((cfg.get("simulation") or {}).get("sensors") or {}).get("lidar", {}).get("mount", [1.4, 0.0, 1.9])
    track = Track(states, mount)
    t0 = track.t[0] if start is None else float(start)
    t1 = track.t[-1] if end is None else min(float(end), track.t[-1])
    statics = world_objs(world_dir, manifest, cache_dir() / "helios" / world)
    import dataclasses
    from doraware.interfaces import VehicleParameters
    names = {f.name for f in dataclasses.fields(VehicleParameters)}
    vp = dataclasses.replace(VehicleParameters(), **{k: v for k, v in (cfg.get("vehicle") or {}).items() if k in names})
    ego = {"centre": vp.footprint_center, "length": vp.vehicle_length, "width": vp.vehicle_width,
           "height": vp.vehicle_height}
    dest = (out / run_dir.name).resolve()
    work = dest / "helios_work"
    runner = Path(__file__).with_name("helios_runner.py")
    data = subprocess.run([python, str(runner), "--data-dir"], check=True, capture_output=True,
                          text=True).stdout.strip()
    frames = write_inputs(work, track, objects, statics, scanner, t0, t1, data, ego)
    elevations = channel_elevations(Path(data, "scanners_tls.xml").read_text(encoding="utf-8"), SCANNERS[scanner])
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run([python, str(runner), str(work), str(workers)], check=True, env=env, cwd=str(work))
    (dest / "lidar_helios").mkdir(parents=True, exist_ok=True)
    counts = []
    for f, fr in enumerate(frames):
        z = np.load(work / f"frame_{f:05d}.npz")
        scan = to_scan(z["meas"], z["traj"], fr, track, elevations)
        np.savez_compressed(dest / "lidar_helios" / f"{fr['t']:010.3f}.npz", **scan)
        counts.append(len(scan["xyz"]))
    meta = {"scanner": scanner, "helios_scanner": SCANNERS[scanner], "mount": list(mount), "frames": len(frames),
            "frame_period": FRAME, "start": t0, "end": t1, "returns_mean": float(np.mean(counts)) if counts else 0.0,
            "simulator": "HELIOS++ (https://github.com/3dgeo-heidelberg/helios; GPL-3.0-or-later / "
                         "LGPL-3.0-or-later; run as an external process)"}
    (dest / "lidar_helios.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="doraware dataset helios", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (with recording.mcap) in a world")
    ap.add_argument("--out", required=True)
    ap.add_argument("--helios-python", default=os.environ.get("DORAWARE_HELIOS_PYTHON"),
                    help="the Python of the environment HELIOS++ (pyhelios) is installed in "
                         "(default: $DORAWARE_HELIOS_PYTHON)")
    ap.add_argument("--scanner", default="vlp16", choices=sorted(SCANNERS))
    ap.add_argument("--start", type=float, default=None, help="[s, sim] from (default: the run's start)")
    ap.add_argument("--end", type=float, default=None, help="[s, sim] to (default: the run's end)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if not a.helios_python:
        print("doraware dataset helios: pass --helios-python (or set DORAWARE_HELIOS_PYTHON)", file=sys.stderr)
        return 2
    for r in a.runs:
        meta = export_helios(Path(r), Path(a.out), a.helios_python, a.scanner, a.start, a.end, a.workers)
        print(f"{r}: {meta['frames']} HELIOS++ revolutions ({meta['returns_mean']:.0f} returns each)")
    return 0
