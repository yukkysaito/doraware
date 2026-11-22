"""What the camera's front glass and the sensor do to a frame (backend independent, seeded by
the run's seed), applied by the sim bridge after the lens remap and the shutter's motion blur:

* **Lens dirt** (``simulation.sensors.camera.dirt``, 0..1): seeded smudges, fixed on the glass for
  the run. Under a smudge the frame is defocused and veiled (light scattered by the dirt, as bright
  as the frame's mean); 1 is a heavily soiled lens.
* **Rain drops** (``rain_drops``: how many at a time, only in ``simulation.environment.weather``
  rain): drops on the glass, out of focus, each showing the scene inverted and blurred (a drop is
  a small lens) inside a darker rim. Drops arrive at random places, run down slowly and dry or run
  off after a few seconds; the set at a time is a pure function of the seed and the time.
* **Flare** (``flare``: its strength): light from compact saturated sources (the sun, lamps,
  headlights; not a large clipped patch such as a wet road's reflection) scattered in the lens: a
  horizontal streak and ghosts mirrored through the
  image centre.
* **Low light noise**: with ``noise_std`` / ``shot_noise`` (``sensor_noise.py``) the sensor's
  gain amplifies the noise by ``low_light_gain`` at night (half that in the evening).

Everything is off by default; a frame no effect changed is passed through unchanged (not re-encoded).
"""
from __future__ import annotations

import dataclasses
import io
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from doraware.interfaces import CameraImage

DROP_LIFE = (3.0, 8.0)        # [s] how long a drop stays on the glass
DROP_RADIUS = (0.015, 0.045)  # as a fraction of the image width
DROP_SLIDE = (0.0, 0.03)      # [image heights / s] how fast it runs down
DROP_MAGNIFY = 2.5            # a drop shows a region this many times its size, inverted
SATURATED = 245.0             # [8-bit] a pixel this bright on every channel is a light source
FLARE_SOURCE_SIZE = 0.02      # a source's saturated blob is at most this square (as a fraction of the width)
FLARE_MAX = 160.0             # [8-bit levels] the most the flare adds to a pixel (at strength 1)


def low_light_gain(time_of_day: str, gain: float) -> float:
    """The sensor's gain at this time of day: ``gain`` at night, half way in the evening."""
    return {"night": gain, "evening": 1.0 + 0.5 * (gain - 1.0)}.get(time_of_day, 1.0)


def _decode(image: CameraImage) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(image.data.astype(np.uint8).tobytes())).convert("RGB"), np.float32)


def _encode(image: CameraImage, px: np.ndarray, quality: float) -> CameraImage:
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(np.clip(px, 0.0, 255.0).astype(np.uint8)).save(
        out, format="JPEG", quality=int(round(100 * min(max(quality, 0.01), 1.0))))
    return dataclasses.replace(image, data=np.frombuffer(out.getvalue(), np.uint8).copy())


def _blur(px: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(px, sigma=(sigma, sigma, 0.0) if px.ndim == 3 else sigma, mode="nearest")


@dataclass
class Drop:
    born: float     # [s]
    life: float     # [s]
    u: float        # centre at birth, as fractions of the width and the height
    v: float
    radius: float   # as a fraction of the width
    slide: float    # [heights / s]


class LensSurface:
    """The glass and the sensor's gain of one run's camera (seeded)."""

    def __init__(self, cfg: dict, seed: int, weather: str = "clear", time_of_day: str = "day"):
        self.dirt = min(max(float(cfg.get("dirt", 0.0)), 0.0), 1.0)
        self.drops_at_a_time = int(cfg.get("rain_drops", 0)) if weather == "rain" else 0
        self.flare = max(float(cfg.get("flare", 0.0)), 0.0)
        self.gain = low_light_gain(time_of_day, float(cfg.get("low_light_gain", 1.0)))
        self.seed = int(seed)
        self._dirt_mask: Optional[np.ndarray] = None
        self._drops: List[Drop] = []
        self._drop_rng = np.random.default_rng([self.seed, 0xD2095])
        self._drop_clock = 0.0          # [s] drops are drawn up to this time

    @property
    def active(self) -> bool:
        return self.dirt > 0.0 or self.drops_at_a_time > 0 or self.flare > 0.0

    # ------------------------------------------------------------------ dirt
    def dirt_mask(self, h: int, w: int) -> np.ndarray:
        """Per pixel how much dirt covers it (0..1), the same for the whole run."""
        if self._dirt_mask is None or self._dirt_mask.shape != (h, w):
            rng = np.random.default_rng([self.seed, 0xD1127])
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            mask = np.zeros((h, w), np.float32)
            for _ in range(int(6 + 18 * self.dirt)):        # smudges: soft, elongated blobs
                cx, cy = rng.uniform(0, w), rng.uniform(0, h)
                sx, sy = rng.uniform(0.03, 0.12) * w, rng.uniform(0.02, 0.08) * w
                a = rng.uniform(0, math.pi)
                dx, dy = xx - cx, yy - cy
                p, q = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
                mask += rng.uniform(0.3, 1.0) * np.exp(-0.5 * ((p / sx) ** 2 + (q / sy) ** 2))
            grain = _blur(rng.random((h, w)).astype(np.float32), 0.004 * w)   # specks and streaks inside
            grain = (grain - grain.min()) / max(float(np.ptp(grain)), 1e-6)
            mask = np.clip(mask, 0.0, 1.0) * (0.5 + grain)
            self._dirt_mask = np.clip(self.dirt * mask, 0.0, 0.95)
        return self._dirt_mask

    def _apply_dirt(self, px: np.ndarray) -> np.ndarray:
        h, w, _ = px.shape
        m = self.dirt_mask(h, w)[..., None]
        veil = 0.6 * _blur(px, 0.02 * w) + 0.4 * float(px.mean()) * np.array([1.0, 0.96, 0.88], np.float32)
        return (1.0 - m) * px + m * veil

    # ------------------------------------------------------------------ rain drops
    def drops(self, t: float) -> List[Drop]:
        """The drops on the glass at ``t`` [s]: drawn in time order (deterministic for a run)."""
        if self.drops_at_a_time <= 0:
            return []
        rng = self._drop_rng
        rate = self.drops_at_a_time / (0.5 * sum(DROP_LIFE))  # arrivals per second for that many at a time
        if not self._drops and self._drop_clock == 0.0:        # already wet when the run starts
            for _ in range(self.drops_at_a_time):
                life = rng.uniform(*DROP_LIFE)
                self._drops.append(Drop(-rng.uniform(0.0, life), life, rng.uniform(), rng.uniform(),
                                        rng.uniform(*DROP_RADIUS), rng.uniform(*DROP_SLIDE)))
        while self._drop_clock < t:
            self._drop_clock += rng.exponential(1.0 / rate)
            self._drops.append(Drop(self._drop_clock, rng.uniform(*DROP_LIFE), rng.uniform(), rng.uniform(),
                                    rng.uniform(*DROP_RADIUS), rng.uniform(*DROP_SLIDE)))
        self._drops = [d for d in self._drops if d.born + d.life > t - 1.0]
        return [d for d in self._drops if d.born <= t < d.born + d.life]

    def _apply_drops(self, px: np.ndarray, t: float) -> np.ndarray:
        h, w, _ = px.shape
        live = self.drops(t)
        if not live:
            return px
        soft = _blur(px, 0.02 * w)                              # out of focus on the glass
        out = px.copy()
        for d in live:
            age = (t - d.born) / d.life
            r = d.radius * w * (1.0 - 0.3 * age)                 # shrinking as it dries
            cx, cy = d.u * w, (d.v + d.slide * (t - d.born)) * h
            x0, x1 = int(max(cx - r - 2, 0)), int(min(cx + r + 3, w))
            y0, y1 = int(max(cy - r - 2, 0)), int(min(cy + r + 3, h))
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx, dy = (xx + 0.5 - cx) / r, (yy + 0.5 - cy) / r
            rho = np.sqrt(dx * dx + dy * dy)
            e = np.clip((1.0 - rho) / 0.35, 0.0, 1.0)            # out of focus: a soft edge over 35 % of r
            inside = e * e * (3.0 - 2.0 * e)
            if not inside.any():
                continue
            # the drop is a small lens: inverted, magnified, with the barrel of a sphere's cap
            k = DROP_MAGNIFY * (1.0 + 0.6 * rho * rho)
            sx = np.clip(cx - dx * r * k, 0, w - 1).astype(np.int32)
            sy = np.clip(cy - dy * r * k * 0.8 - 0.5 * r, 0, h - 1).astype(np.int32)   # it sees more sky
            seen = soft[sy, sx]
            rim = 1.0 - 0.2 * np.clip((rho - 0.5) / 0.5, 0.0, 1.0)   # a darker rim (total reflection)
            spec = 18.0 * np.exp(-((dx + 0.3) ** 2 + (dy + 0.35) ** 2) / 0.08)   # a faint highlight
            drop = np.clip(seen * rim[..., None] + spec[..., None], 0.0, 255.0)
            a = (0.85 * inside * (1.0 - 0.3 * age))[..., None]
            out[y0:y1, x0:x1] = (1.0 - a) * out[y0:y1, x0:x1] + a * drop
        return out

    # ------------------------------------------------------------------ flare
    def _apply_flare(self, px: np.ndarray) -> np.ndarray:
        h, w, _ = px.shape
        sat = px.min(axis=2) >= SATURATED
        if not sat.any():
            return px
        from scipy.ndimage import label, uniform_filter1d, zoom
        # sources: compact saturated blobs (lamps, headlights, the sun). A large saturated patch
        # (a wet road's reflection, a white wall) is clipped, not intense: it lights no flare.
        blobs, n = label(sat)
        area = np.bincount(blobs.ravel(), minlength=n + 1)
        keep = area <= (FLARE_SOURCE_SIZE * w) ** 2
        keep[0] = False
        src = keep[blobs].astype(np.float32)
        if not src.any():
            return px
        s = 4                                                     # work at a quarter of the size
        small = src[: h // s * s, : w // s * s].reshape(h // s, s, w // s, s).mean(axis=(1, 3))
        # (no glow: the renderer's own glow already blooms bright pixels)
        streak = uniform_filter1d(uniform_filter1d(small, int(0.25 * w / s) | 1, axis=1, mode="constant"),
                                  3, axis=0, mode="constant") * 800.0
        ghosts = np.zeros(small.shape + (3,), np.float32)
        hs, ws = small.shape
        ys, xs = np.nonzero(small)
        cyc, cxc = 0.5 * hs, 0.5 * ws
        for scale, radius, tint in ((-0.45, 0.012, (0.4, 0.8, 1.0)), (-1.1, 0.03, (0.9, 0.6, 1.0)),
                                    (0.35, 0.008, (1.0, 0.8, 0.4))):
            # a ghost: the source's light mirrored through the centre (scaled), a defocused disc
            gx = np.round(cxc + (xs + 0.5 - cxc) * scale - 0.5).astype(np.int64)
            gy = np.round(cyc + (ys + 0.5 - cyc) * scale - 0.5).astype(np.int64)
            ok = (gx >= 0) & (gx < ws) & (gy >= 0) & (gy < hs)
            g = np.zeros_like(small)
            np.add.at(g, (gy[ok], gx[ok]), small[ys[ok], xs[ok]])
            sigma = radius * w / s
            g = _blur(g, sigma) * 150.0 / sigma ** 2              # [levels] dimmer the larger it is
            ghosts += g[..., None] * np.array(tint, np.float32)
        add = streak[..., None] * np.array([1.0, 0.95, 0.85], np.float32) + ghosts
        full = zoom(add, (h / hs, w / ws, 1), order=1)[:h, :w]
        pad = np.zeros_like(px)
        pad[: full.shape[0], : full.shape[1]] = full
        return px + self.flare * FLARE_MAX * np.tanh(pad / FLARE_MAX)   # saturating, not clipped hard

    # ------------------------------------------------------------------ all
    def apply(self, image: CameraImage, t: float, quality: float) -> CameraImage:
        """``image`` (JPEG) through the glass at ``t`` [s] (the same message when nothing is configured)."""
        if not self.active or image.encoding != "jpeg" or not len(image.data):
            if self.drops_at_a_time > 0:
                self.drops(t)                                     # the drops go on (deterministic)
            return image
        px = before = _decode(image)
        if self.flare > 0.0:
            px = self._apply_flare(px)
        if self.dirt > 0.0:
            px = self._apply_dirt(px)
        if self.drops_at_a_time > 0:
            px = self._apply_drops(px, t)
        return image if px is before else _encode(image, px, quality)   # (no source, no drop: no re-encoding)


def drop_centres(surface: LensSurface, t: float, size: Tuple[int, int]) -> np.ndarray:
    """The drops' centres [px] at ``t`` (for tests and views): rows (x, y, radius)."""
    w, h = size
    return np.array([[d.u * w, (d.v + d.slide * (t - d.born)) * h, d.radius * w * (1.0 - 0.3 * (t - d.born) / d.life)]
                     for d in surface.drops(t)], np.float64).reshape(-1, 3)
