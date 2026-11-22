"""Sensor noise applied by the sim bridge to what the backend measured (backend
independent, seeded by the run's seed: the same seed gives the same noise).

* Camera: Gaussian pixel noise on every channel: the read noise
  ``simulation.sensors.camera.noise_std`` [8-bit levels, 1 sigma] and the shot noise, whose
  variance grows with the signal (``shot_noise`` [levels] per level: 1 sigma
  ``sqrt(noise_std**2 + shot_noise * level)``), both amplified by the sensor's gain in low light
  (``low_light_gain`` at night, ``sensor_optics.low_light_gain``). The frame is decoded, noised
  and encoded again at the camera's JPEG quality.

(LiDAR and radar noise are applied by the simulator's ray casts: ``range_noise``,
``dropout`` and the radar's angle and range rate noise.)
"""
from __future__ import annotations

import dataclasses
import io

import numpy as np

from doraware.interfaces import CameraImage


def noisy_camera_image(image: CameraImage, std: float, rng: np.random.Generator, quality: float,
                       shot: float = 0.0, gain: float = 1.0) -> CameraImage:
    """``image`` with Gaussian pixel noise: read noise ``std`` [levels] and shot noise ``shot``
    [levels per level], times the sensor's ``gain`` (the same message if there is none)."""
    if (std <= 0.0 and shot <= 0.0) or image.encoding != "jpeg" or not len(image.data):
        return image
    from PIL import Image
    px = np.asarray(Image.open(io.BytesIO(image.data.astype(np.uint8).tobytes())).convert("RGB"), np.float32)
    if shot <= 0.0 and gain == 1.0:
        noise = rng.normal(0.0, std, px.shape).astype(np.float32)
    else:
        sigma = gain * np.sqrt(std * std + max(shot, 0.0) * px)
        noise = (rng.standard_normal(px.shape) * sigma).astype(np.float32)
    px = np.clip(px + noise, 0.0, 255.0).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(px).save(out, format="JPEG", quality=int(round(100 * min(max(quality, 0.01), 1.0))))
    return dataclasses.replace(image, data=np.frombuffer(out.getvalue(), np.uint8).copy())
