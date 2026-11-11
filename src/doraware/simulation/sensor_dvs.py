"""A dynamic vision sensor (event camera) on the front camera's frames (backend independent):
per pixel a reference log brightness; when a frame's log brightness differs from it by n
contrast thresholds (``simulation.sensors.dvs.threshold``), the pixel fires n events of that
polarity and its reference moves n thresholds towards the new value (the usual frame-based
event simulation, as CARLA's). The frames are the camera's through its lens, before the pixel
noise; brightness is the 8-bit luma with an offset (``LOG_EPS``) so black does not explode.
"""
from __future__ import annotations

import io
from typing import Optional

import numpy as np

from doraware.interfaces import CameraImage, Header
from doraware.interfaces.sensing import DvsEvents

LOG_EPS = 1.0 / 255.0


class Dvs:
    def __init__(self, threshold: float = 0.3):
        if threshold <= 0.0:
            raise ValueError("simulation.sensors.dvs.threshold must be > 0")
        self.c = float(threshold)
        self.ref: Optional[np.ndarray] = None

    def events(self, image: CameraImage, header: Header) -> Optional[DvsEvents]:
        """The events of ``image`` (a JPEG frame) against the references; None for the first frame."""
        from PIL import Image
        luma = np.asarray(Image.open(io.BytesIO(image.data.astype(np.uint8).tobytes())).convert("L"), np.float32)
        log = np.log(luma / 255.0 + LOG_EPS)
        if self.ref is None or self.ref.shape != log.shape:
            self.ref = log
            return None
        return self.update(log, header)

    def update(self, log: np.ndarray, header: Header) -> DvsEvents:
        n = np.trunc((log - self.ref) / self.c).astype(np.int64)        # whole thresholds crossed, signed
        self.ref = self.ref + n * self.c
        k = np.abs(n)
        ys, xs = np.nonzero(k)
        reps = k[ys, xs]
        h, w = log.shape
        return DvsEvents(header=header, width=w, height=h, x=np.repeat(xs, reps).astype(np.uint16),
                         y=np.repeat(ys, reps).astype(np.uint16),
                         polarity=np.repeat(np.sign(n[ys, xs]), reps).astype(np.int8))
