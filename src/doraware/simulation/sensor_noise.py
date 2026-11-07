"""Sensor noise applied by the sim bridge to what the backend measured (backend
independent, seeded by the run's seed: the same seed gives the same noise).

* Camera: Gaussian pixel noise (read and shot noise lumped together) on every
  channel, ``simulation.sensors.camera.noise_std`` [8-bit levels, 1 sigma]; the frame
  is decoded, noised and encoded again at the camera's JPEG quality.

(LiDAR and radar noise are applied by the simulator's ray casts: ``range_noise``,
``dropout`` and the radar's angle and range rate noise.)
"""
from __future__ import annotations

import dataclasses
import io

import numpy as np

from doraware.interfaces import CameraImage


def noisy_camera_image(image: CameraImage, std: float, rng: np.random.Generator, quality: float) -> CameraImage:
    """``image`` with Gaussian pixel noise of ``std`` levels (the same message if ``std`` <= 0)."""
    if std <= 0.0 or image.encoding != "jpeg" or not len(image.data):
        return image
    from PIL import Image
    px = np.asarray(Image.open(io.BytesIO(image.data.astype(np.uint8).tobytes())).convert("RGB"), np.float32)
    px = np.clip(px + rng.normal(0.0, std, px.shape).astype(np.float32), 0.0, 255.0).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(px).save(out, format="JPEG", quality=int(round(100 * min(max(quality, 0.01), 1.0))))
    return dataclasses.replace(image, data=np.frombuffer(out.getvalue(), np.uint8).copy())
