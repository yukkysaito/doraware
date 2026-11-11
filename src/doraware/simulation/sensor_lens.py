"""The camera's lens (backend independent): radial and tangential distortion (the
Brown-Conrady model of OpenCV, ``simulation.sensors.camera.distortion`` [k1, k2, p1, p2, k3])
applied by the sim bridge to the pinhole frames the renderer draws.

The camera model: ``width`` x ``height`` pixels, focal length ``f = width / 2 / tan(fov / 2)``
in both axes, the principal point at the image centre; a pixel's centre (u + 0.5, v + 0.5)
has the distorted normalised coordinates ``((u + 0.5 - width / 2) / f, (v + 0.5 - height / 2) / f)``.
Each output pixel is undistorted (fixed-point iteration) to the ray it sees and sampled from
a pinhole render with the same focal length, made just large enough (:func:`render_size`) to
hold every such ray: barrel distortion shows more than the pinhole frame, so no edge is
black. The colour frame is sampled bilinearly, the depth image at the nearest pixel (a
depth is not blended across an edge); the distance along the optical axis of a ray does not
depend on the distortion.
"""
from __future__ import annotations

import dataclasses
import functools
import io
import math
import zlib
from typing import Sequence, Tuple

import numpy as np

from doraware.interfaces import CameraImage
from doraware.interfaces.sensing import DEPTH_ENCODING, INSTANCE_ENCODING

ITERATIONS = 20


def has_distortion(dist: Sequence[float]) -> bool:
    return any(abs(float(c)) > 0.0 for c in (list(dist) + [0.0] * 5)[:5])


def _coefficients(dist: Sequence[float]) -> Tuple[float, float, float, float, float]:
    k1, k2, p1, p2, k3 = (float(c) for c in (list(dist) + [0.0] * 5)[:5])
    return k1, k2, p1, p2, k3


def undistort(xd: np.ndarray, yd: np.ndarray, dist: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Distorted normalised coordinates -> the undistorted ones (the ray's direction)."""
    k1, k2, p1, p2, k3 = _coefficients(dist)
    x, y = xd.copy(), yd.copy()
    for _ in range(ITERATIONS):
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x, y = (xd - dx) / radial, (yd - dy) / radial
    return x, y


def distort(x: np.ndarray, y: np.ndarray, dist: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Undistorted normalised coordinates -> the distorted ones (the model itself)."""
    k1, k2, p1, p2, k3 = _coefficients(dist)
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y)


def _grid(width: int, height: int, fov: float, dist: Tuple[float, ...]):
    f = width / 2.0 / math.tan(fov / 2.0)
    u, v = np.meshgrid(np.arange(width) + 0.5 - width / 2.0, np.arange(height) + 0.5 - height / 2.0)
    return f, undistort(u / f, v / f, dist)


def render_size(width: int, height: int, fov: float, dist: Sequence[float]) -> Tuple[int, int, float]:
    """The pinhole render (width, height, horizontal fov [rad]) with the camera's focal length
    that holds every ray of the distorted image (the camera itself without distortion)."""
    dist = tuple(float(c) for c in dist)
    if not has_distortion(dist):
        return width, height, fov
    f, (x, y) = _grid(width, height, fov, dist)
    w = max(width, 2 * int(math.ceil(float(np.abs(x).max()) * f + 1.0)))
    h = max(height, 2 * int(math.ceil(float(np.abs(y).max()) * f + 1.0)))
    return w, h, 2.0 * math.atan(w / 2.0 / f)


@functools.lru_cache(maxsize=8)
def _maps(width: int, height: int, fov: float, dist: Tuple[float, ...], rw: int, rh: int):
    """Where each output pixel's ray falls in the render (continuous pixel coordinates)."""
    f, (x, y) = _grid(width, height, fov, dist)
    return x * f + rw / 2.0 - 0.5, y * f + rh / 2.0 - 0.5


def _bilinear(px: np.ndarray, mu: np.ndarray, mv: np.ndarray) -> np.ndarray:
    h, w = px.shape[:2]
    u0 = np.clip(np.floor(mu).astype(np.int64), 0, w - 2)
    v0 = np.clip(np.floor(mv).astype(np.int64), 0, h - 2)
    fu = np.clip(mu - u0, 0.0, 1.0)[..., None]
    fv = np.clip(mv - v0, 0.0, 1.0)[..., None]
    a, b = px[v0, u0], px[v0, u0 + 1]
    c, d = px[v0 + 1, u0], px[v0 + 1, u0 + 1]
    return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv


def lens_camera_image(image: CameraImage, width: int, height: int, fov: float, dist: Sequence[float],
                      quality: float) -> CameraImage:
    """A pinhole frame (rendered at :func:`render_size`) through the lens: ``width`` x ``height``
    with the camera's ``fov`` and ``dist`` (in the message's ``distortion``)."""
    dist = tuple(float(c) for c in (list(dist) + [0.0] * 5)[:5])
    if not has_distortion(dist) or image.encoding != "jpeg" or not len(image.data):
        return image
    from PIL import Image
    px = np.asarray(Image.open(io.BytesIO(image.data.astype(np.uint8).tobytes())).convert("RGB"), np.float32)
    mu, mv = _maps(width, height, float(fov), dist, px.shape[1], px.shape[0])
    out_px = np.clip(_bilinear(px, mu, mv) + 0.5, 0.0, 255.0).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(out_px).save(out, format="JPEG", quality=int(round(100 * min(max(quality, 0.01), 1.0))))
    return dataclasses.replace(image, width=width, height=height, fov=float(fov),
                               distortion=np.array(dist, np.float32),
                               data=np.frombuffer(out.getvalue(), np.uint8).copy())


def lens_depth_image(image: CameraImage, width: int, height: int, fov: float, dist: Sequence[float]) -> CameraImage:
    """The depth (``DEPTH_ENCODING``, uint16) or segmentation (``LABEL_ENCODING``, uint8) image of a
    pinhole render through the same lens (nearest pixel: no depths or classes blended)."""
    dist = tuple(float(c) for c in (list(dist) + [0.0] * 5)[:5])
    if not has_distortion(dist):
        return image
    dtype = "<u2" if image.encoding in (DEPTH_ENCODING, INSTANCE_ENCODING) else np.uint8
    cm = np.frombuffer(zlib.decompress(image.data.tobytes()), dtype=dtype).reshape(image.height, image.width)
    mu, mv = _maps(width, height, float(fov), dist, image.width, image.height)
    iu = np.clip(np.rint(mu).astype(np.int64), 0, image.width - 1)
    iv = np.clip(np.rint(mv).astype(np.int64), 0, image.height - 1)
    data = np.frombuffer(zlib.compress(cm[iv, iu].astype(dtype).tobytes(), 1), np.uint8).copy()
    return dataclasses.replace(image, width=width, height=height, fov=float(fov),
                               distortion=np.array(dist, np.float32), data=data)
