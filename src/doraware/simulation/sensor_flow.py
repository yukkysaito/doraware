"""Optical flow of the camera (backend independent), computed by the sim bridge from the
frame's depth and instance images, the ground truth objects' motion and the camera's pose
at the previous frame: per pixel, where the point it sees was in the previous frame, minus
where it is now [px] (backward flow, x right, y down).

Each pixel is back-projected through the lens (``sensor_lens``) at its depth; a point of the
scene stays where it is, a point of an object (its instance, ``interfaces.sensing``) moves back
with the object's velocity and yaw rate about its centre over the frame interval, a point of
the ego vehicle moves with the camera (no flow), the sky is at infinity (it moves with the
camera's turn only). That point is projected into the previous frame's camera. Simplifications:
a level camera (the sensor pose's yaw and height), rigid objects (a pedestrian's limbs move
with its body).
"""
from __future__ import annotations

import dataclasses
import math
import zlib
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from doraware.interfaces import CameraImage, PerceivedObjects
from doraware.interfaces.sensing import FLOW_ENCODING, INSTANCE_ACTOR, INSTANCE_EGO, depth_m, instances
from doraware.simulation.sensor_lens import distort, undistort

SKY = 1.0e4                         # [m] the depth the sky is taken at
TRAFFIC_ID_OFFSET = 2_000_000       # simulation/ground_truth.py
ACTOR_ID_OFFSET = 1_000_000


def _pose(image: CameraImage) -> Tuple[float, float, float, float]:
    p = image.sensor_pose
    return p.position.x, p.position.y, p.position.z, p.yaw


def backward_flow(depth: np.ndarray, inst: np.ndarray, pose: Sequence[float], prev_pose: Sequence[float],
                  fov: float, dist: Sequence[float], motion: Dict[int, Tuple[float, ...]], dt: float) -> np.ndarray:
    """Flow (height x width x 2, float32 [px]) of a frame with ``depth`` [m] (NaN: the sky) and
    ``inst`` (instance numbers) seen from ``pose`` (x, y, z, yaw) whose previous frame, ``dt``
    earlier, was from ``prev_pose``; ``motion``: instance -> (x, y, vx, vy, yaw_rate) of its object."""
    h, w = depth.shape
    f = w / 2.0 / math.tan(fov / 2.0)
    u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2.0, np.arange(h) + 0.5 - h / 2.0)
    xu, yu = undistort(u / f, v / f, dist)
    d = np.where(np.isfinite(depth), depth, SKY)
    cx, cy, cz, cyaw = pose
    c, s = math.cos(cyaw), math.sin(cyaw)
    fwd, left, up = d, -xu * d, -yu * d                    # camera frame: x forward, y left, z up
    px, py, pz = cx + c * fwd - s * left, cy + s * fwd + c * left, cz + up
    for k, (ox, oy, vx, vy, wz) in motion.items():         # the objects' points, back over the interval
        m = inst == k
        if not m.any():
            continue
        a = -wz * dt
        ca, sa = math.cos(a), math.sin(a)
        rx, ry = px[m] - ox, py[m] - oy
        px[m] = ox - vx * dt + ca * rx - sa * ry
        py[m] = oy - vy * dt + sa * rx + ca * ry
    sky = ~np.isfinite(depth)
    qx, qy, qz, qyaw = prev_pose
    if sky.any():                                          # at infinity: the camera's translation does not count
        px[sky] += qx - cx
        py[sky] += qy - cy
        pz[sky] += qz - cz
    c2, s2 = math.cos(qyaw), math.sin(qyaw)
    dx, dy, dz = px - qx, py - qy, pz - qz
    f2 = c2 * dx + s2 * dy
    l2 = -s2 * dx + c2 * dy
    ok = f2 > 1e-3
    xd, yd = distort(np.where(ok, -l2 / np.maximum(f2, 1e-3), 0.0), np.where(ok, -dz / np.maximum(f2, 1e-3), 0.0), dist)
    flow = np.stack([xd * f - u, yd * f - v], axis=-1).astype(np.float32)
    flow[~ok] = np.nan                                     # behind the previous camera
    flow[inst == INSTANCE_EGO] = 0.0                       # the vehicle carrying the camera
    return flow


def motion_blurred(image: CameraImage, flow: np.ndarray, shutter: float, quality: float, taps: int = 8) -> CameraImage:
    """``image`` (JPEG) exposed over ``shutter`` (a fraction of the frame interval, before the
    frame's instant): each pixel the mean of ``taps`` samples along its backward ``flow`` scaled by
    the shutter (where its point was during the exposure; sampled from this frame, bilinear).
    The image itself if the shutter is 0."""
    import io
    from PIL import Image
    if shutter <= 0.0 or image.encoding != "jpeg" or not len(image.data):
        return image
    px = np.asarray(Image.open(io.BytesIO(image.data.astype(np.uint8).tobytes())).convert("RGB"), np.float32)
    h, w = px.shape[:2]
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    fx = np.nan_to_num(flow[..., 0]) * shutter
    fy = np.nan_to_num(flow[..., 1]) * shutter
    acc = np.zeros_like(px)
    for k in range(taps):
        a = k / max(taps - 1, 1)
        su = np.clip(u + fx * a, 0.0, w - 1.001)
        sv = np.clip(v + fy * a, 0.0, h - 1.001)
        u0, v0 = su.astype(np.int64), sv.astype(np.int64)
        du, dv = (su - u0)[..., None], (sv - v0)[..., None]
        acc += (px[v0, u0] * (1 - du) + px[v0, u0 + 1] * du) * (1 - dv) + \
               (px[v0 + 1, u0] * (1 - du) + px[v0 + 1, u0 + 1] * du) * dv
    out = io.BytesIO()
    Image.fromarray(np.clip(acc / taps + 0.5, 0, 255).astype(np.uint8)).save(
        out, format="JPEG", quality=int(round(100 * min(max(quality, 0.01), 1.0))))
    return dataclasses.replace(image, data=np.frombuffer(out.getvalue(), np.uint8).copy())


def object_motion(objects: Optional[PerceivedObjects]) -> Dict[int, Tuple[float, ...]]:
    """Instance number -> (x, y, vx, vy, yaw_rate) of the ground truth objects (traffic, actors)."""
    out: Dict[int, Tuple[float, ...]] = {}
    if objects is None:
        return out
    for i, oid in enumerate(np.asarray(objects.object_id, dtype=np.int64)):
        if oid >= TRAFFIC_ID_OFFSET:
            k = int(oid - TRAFFIC_ID_OFFSET) + 1
        elif oid >= ACTOR_ID_OFFSET:
            k = INSTANCE_ACTOR + int(oid - ACTOR_ID_OFFSET)
        else:
            continue
        out[k] = (float(objects.x[i]), float(objects.y[i]), float(objects.velocity_x[i]), float(objects.velocity_y[i]),
                  float(objects.yaw_rate[i]))
    return out


class FlowCamera:
    """Remembers the previous frame's camera pose and stamp; :meth:`flow` makes the flow image."""

    def __init__(self) -> None:
        self.prev: Optional[Tuple[Tuple[float, float, float, float], float]] = None
        self.last_dt = 0.0                                  # [s] the interval of the last flow

    def flow(self, depth_image: CameraImage, instance_image: CameraImage, objects: Optional[PerceivedObjects],
             stamp: float) -> Optional[CameraImage]:
        pose = _pose(depth_image)
        prev, self.prev = self.prev, (pose, stamp)
        if prev is None or stamp <= prev[1]:
            return None                                     # the first frame has no previous one
        self.last_dt = stamp - prev[1]
        fl = backward_flow(depth_m(depth_image), instances(instance_image).astype(np.int64), pose, prev[0],
                           depth_image.fov, list(depth_image.distortion), object_motion(objects), stamp - prev[1])
        data = np.frombuffer(zlib.compress(fl.astype("<f2").tobytes(), 1), np.uint8).copy()
        return dataclasses.replace(depth_image, encoding=FLOW_ENCODING, data=data)

