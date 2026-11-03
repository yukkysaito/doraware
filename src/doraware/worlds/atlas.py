"""Pack many small textures into a few atlas images (fewer materials and draw calls).

Shelf packing, largest first, with ``padding`` pixels of replicated edge
around each image so mipmaps do not bleed between neighbours. Texture
coordinates are remapped with :meth:`Atlas.remap` (CityGML convention, v up,
in; glTF convention, v down, out). Coordinates outside [0, 1] (repeating
textures) cannot be represented in an atlas and are clamped; the caller can
count them with :attr:`Atlas.clamped`.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


@dataclass
class _Slot:
    page: int
    x: int
    y: int
    w: int
    h: int


class Atlas:
    def __init__(self, images: Dict[str, Path], size: int = 4096, padding: int = 4, scale: float = 1.0,
                 quality: int = 88):
        self.size = int(size)
        self.padding = int(padding)
        self.quality = int(quality)
        self.clamped = 0
        loaded = {}
        for key, path in images.items():
            im = Image.open(path).convert("RGB")
            if scale != 1.0:
                im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
            max_side = self.size - 2 * self.padding
            if im.width > max_side or im.height > max_side:
                f = max_side / max(im.width, im.height)
                im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.LANCZOS)
            loaded[key] = im
        self.slots: Dict[str, _Slot] = {}
        self.pages: List[Image.Image] = []
        self._pack(loaded)

    def _pack(self, images: Dict[str, Image.Image]) -> None:
        order = sorted(images, key=lambda k: (-images[k].height, -images[k].width, k))
        page, x, y, shelf = -1, 0, 0, 0
        p = self.padding
        for key in order:
            im = images[key]
            w, h = im.width + 2 * p, im.height + 2 * p
            if page < 0 or x + w > self.size:
                x, y, shelf = 0, y + shelf, 0
            if page < 0 or y + h > self.size:
                self.pages.append(Image.new("RGB", (self.size, self.size), (128, 128, 128)))
                page, x, y, shelf = page + 1, 0, 0, 0
            padded = Image.fromarray(np.pad(np.asarray(im), ((p, p), (p, p), (0, 0)), mode="edge"))
            self.pages[page].paste(padded, (x, y))
            self.slots[key] = _Slot(page, x + p, y + p, im.width, im.height)
            x += w
            shelf = max(shelf, h)
        # trim the last page to the used height (power of two, for mipmaps)
        if self.pages:
            used = y + shelf
            h = 1 << max(int(np.ceil(np.log2(max(used, 1)))), 6)
            if h < self.size:
                self.pages[-1] = self.pages[-1].crop((0, 0, self.size, h))

    def remap(self, key: str, uv: np.ndarray) -> Tuple[int, np.ndarray]:
        """(page, glTF texture coordinates) of ``uv`` (CityGML, v up) in image ``key``."""
        s = self.slots[key]
        outside = (uv < -1e-3) | (uv > 1.0 + 1e-3)
        if outside.any():
            self.clamped += 1
        u = np.clip(uv[:, 0], 0.0, 1.0)
        v = np.clip(uv[:, 1], 0.0, 1.0)
        page = self.pages[s.page]
        return s.page, np.stack([(s.x + u * s.w) / page.width, (s.y + (1.0 - v) * s.h) / page.height], axis=1)

    def encode(self, page: int) -> bytes:
        buf = io.BytesIO()
        self.pages[page].save(buf, format="JPEG", quality=self.quality, optimize=True)
        return buf.getvalue()
