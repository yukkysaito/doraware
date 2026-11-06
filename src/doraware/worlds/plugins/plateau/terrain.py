"""PLATEAU terrain (``dem:TINRelief``) -> a height field in the map frame.

PLATEAU ships the terrain of a city as TIN reliefs, one per 3rd-order mesh
code, in files per 2nd-order mesh (``udx/dem/<6 digits>_dem_6697_op.gml``).
:func:`read_tin` streams a file (or the archive member itself: the files are
0.1-0.7 GB of XML, of which a world needs a few MB) and keeps the triangles of
the requested mesh codes; :class:`HeightField` resamples them onto a regular grid (linear
interpolation on the TIN's vertices) for fast, smooth height queries.
Heights are T.P. [m]; the caller subtracts the world's datum.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Dict, Iterable, List, Tuple, Union

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from doraware.worlds.plugins.plateau.citygml import CRS_EPSG, _q


def dem_file(mesh_code: str) -> str:
    """Archive member of the DEM covering a 3rd-order mesh code (2nd-order mesh file)."""
    return f"udx/dem/{mesh_code[:6]}_dem_6697_op.gml"


def read_tin(source: Union[Path, BinaryIO], mesh_codes: Iterable[str]) -> Dict[str, np.ndarray]:
    """Vertices (n, 3: lat, lon, h; three per triangle) of the TIN reliefs named by
    ``mesh_codes``, per code (empty for a code without a relief), from a DEM file
    or a binary stream of it (read once, to the end)."""
    wanted = {str(c) for c in mesh_codes}
    out: Dict[str, List[np.ndarray]] = {c: [] for c in wanted}
    relief, name, crs_ok = _q("dem", "TINRelief"), _q("gml", "name"), False
    src = str(source) if isinstance(source, (str, Path)) else source
    for event, el in ET.iterparse(src, events=("start", "end")):
        if event == "start":
            if not crs_ok and el.tag == _q("gml", "Envelope"):
                srs = el.get("srsName", "")
                if not (srs.endswith("/" + CRS_EPSG) or srs.endswith(":" + CRS_EPSG)):
                    raise ValueError(f"{source}: CRS {srs!r} is not EPSG:{CRS_EPSG}")
                crs_ok = True
            continue
        if el.tag == relief:
            label = el.find(name)
            code = (label.text or "").strip() if label is not None else ""
            if code in wanted:
                for pos in el.iter(_q("gml", "posList")):
                    out[code].append(np.array(pos.text.split(), dtype=float).reshape(-1, 3)[:3])
            el.clear()
    if not crs_ok:
        raise ValueError(f"{source}: no gml:Envelope with a CRS")
    return {c: np.concatenate(v) if v else np.zeros((0, 3)) for c, v in out.items()}


@dataclass
class HeightField:
    """Heights [m] on a regular grid in the map frame: ``z[iy, ix]`` at
    ``(x0 + ix * res, y0 + iy * res)``.

    The surface between the grid points is the triangle mesh of :meth:`mesh`
    (each cell split along its (ix+1, iy)-(ix, iy+1) diagonal), and
    :meth:`sample` interpolates on exactly these triangles, so anything placed
    with it (raised sidewalks, kerbs, the vehicle's ground) lies on the
    displayed terrain."""
    x0: float
    y0: float
    res: float
    z: np.ndarray
    filled: float = 0.0          # share of the grid outside the data, set to the nearest valid height

    @staticmethod
    def from_points(xy: np.ndarray, h: np.ndarray, bounds: Tuple[float, float, float, float],
                    res: float) -> "HeightField":
        """Linear interpolation of scattered (TIN vertex) heights onto the grid
        covering ``bounds``, aligned to multiples of ``res``."""
        xmin, xmax, ymin, ymax = bounds
        xmin, ymin = np.floor(xmin / res) * res, np.floor(ymin / res) * res
        nx = int(np.ceil((xmax - xmin) / res)) + 1
        ny = int(np.ceil((ymax - ymin) / res)) + 1
        gx, gy = np.meshgrid(xmin + np.arange(nx) * res, ymin + np.arange(ny) * res)
        # duplicates (shared triangle vertices) do not change a linear interpolant
        key = np.round(xy, 3)
        _, first = np.unique(key, axis=0, return_index=True)
        z = LinearNDInterpolator(xy[first], h[first])(gx, gy)
        if np.isnan(z).all():
            raise ValueError("terrain: no TIN vertices inside the grid")
        filled = float(np.isnan(z).mean())
        if filled:                                 # outside the TIN's hull: nearest valid value (reported)
            from scipy.ndimage import distance_transform_edt
            idx = distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
            z = z[tuple(idx)]
        return HeightField(float(xmin), float(ymin), float(res), z, filled)

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        ny, nx = self.z.shape
        return self.x0, self.x0 + (nx - 1) * self.res, self.y0, self.y0 + (ny - 1) * self.res

    def sample(self, x, y) -> np.ndarray:
        """Height at map (x, y) on the terrain triangles (clamped to the grid)."""
        fx = np.clip((np.asarray(x, float) - self.x0) / self.res, 0.0, self.z.shape[1] - 1.000001)
        fy = np.clip((np.asarray(y, float) - self.y0) / self.res, 0.0, self.z.shape[0] - 1.000001)
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx - ix, fy - iy
        z = self.z
        z00, z10, z01, z11 = z[iy, ix], z[iy, ix + 1], z[iy + 1, ix], z[iy + 1, ix + 1]
        lower = z00 + tx * (z10 - z00) + ty * (z01 - z00)
        upper = z11 + (1.0 - tx) * (z01 - z11) + (1.0 - ty) * (z10 - z11)
        return np.where(tx + ty <= 1.0, lower, upper)

    def smooth_within(self, inside: np.ndarray, sigma: float, passes: int = 3,
                      source: np.ndarray = None) -> float:
        """Smooth the heights at the grid points where ``inside`` (bool, the grid's shape),
        by a normalised Gaussian of ``sigma`` [m] (the heights outside are not changed).
        The average takes only the points of ``source`` (default: ``inside``). Returns the
        largest change [m]."""
        from scipy.ndimage import gaussian_filter
        before = self.z.copy()
        w = (inside if source is None else source).astype(float)
        for _ in range(passes):
            num = gaussian_filter(self.z * w, sigma / self.res, mode="nearest")
            den = gaussian_filter(w, sigma / self.res, mode="nearest")
            self.z = np.where(inside & (den > 1e-6), num / np.maximum(den, 1e-6), self.z)
        return float(np.max(np.abs(self.z - before))) if inside.any() else 0.0

    def points(self) -> Tuple[np.ndarray, np.ndarray]:
        """Map x, y of every grid point (arrays of the grid's shape)."""
        ny, nx = self.z.shape
        return np.meshgrid(self.x0 + np.arange(nx) * self.res, self.y0 + np.arange(ny) * self.res)

    def cells(self, xmin: float, xmax: float, ymin: float, ymax: float) -> Tuple[slice, slice]:
        """Grid index ranges (iy, ix) of the cells overlapping a map rectangle."""
        ny, nx = self.z.shape
        ix0 = int(np.clip(np.floor((xmin - self.x0) / self.res), 0, nx - 2))
        ix1 = int(np.clip(np.ceil((xmax - self.x0) / self.res), ix0 + 1, nx - 1))
        iy0 = int(np.clip(np.floor((ymin - self.y0) / self.res), 0, ny - 2))
        iy1 = int(np.clip(np.ceil((ymax - self.y0) / self.res), iy0 + 1, ny - 1))
        return slice(iy0, iy1), slice(ix0, ix1)

    def mesh(self, iy: slice, ix: slice) -> Tuple[np.ndarray, np.ndarray]:
        """Map-frame vertices (shared) and counter-clockwise (upward) triangles of
        the cells ``iy`` x ``ix`` (cell index ranges, see :meth:`cells`)."""
        ys = self.y0 + np.arange(iy.start, iy.stop + 1) * self.res
        xs = self.x0 + np.arange(ix.start, ix.stop + 1) * self.res
        gx, gy = np.meshgrid(xs, ys)
        gz = self.z[iy.start:iy.stop + 1, ix.start:ix.stop + 1]
        verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        w = len(xs)
        j, i = np.meshgrid(np.arange(len(ys) - 1), np.arange(w - 1), indexing="ij")
        a = (j * w + i).ravel()                       # (ix, iy)
        b, c, d = a + 1, a + w, a + w + 1             # (ix+1, iy), (ix, iy+1), (ix+1, iy+1)
        tris = np.concatenate([np.stack([a, b, c], 1), np.stack([d, c, b], 1)])
        return verts, tris

    def triangles_2d(self, iy: slice, ix: slice) -> np.ndarray:
        """(m, 3, 2) map-frame corners of the terrain triangles of the cells (as :meth:`mesh`)."""
        verts, tris = self.mesh(iy, ix)
        return verts[tris][:, :, :2]

    def normals(self, iy: slice, ix: slice) -> np.ndarray:
        """Smooth vertex normals (map frame) of :meth:`mesh` (central differences)."""
        gz = self.z
        dzdx = np.gradient(gz, self.res, axis=1)[iy.start:iy.stop + 1, ix.start:ix.stop + 1]
        dzdy = np.gradient(gz, self.res, axis=0)[iy.start:iy.stop + 1, ix.start:ix.stop + 1]
        n = np.stack([-dzdx.ravel(), -dzdy.ravel(), np.ones(dzdx.size)], axis=1)
        return n / np.linalg.norm(n, axis=1, keepdims=True)


    def normal_at(self, x, y) -> np.ndarray:
        """Normals (n, 3) at map (x, y), bilinear between the grid's vertex normals."""
        ny, nx = self.z.shape
        n = self.normals(slice(0, ny - 1), slice(0, nx - 1)).reshape(ny, nx, 3)
        fx = np.clip((np.asarray(x, float) - self.x0) / self.res, 0.0, nx - 1.000001)
        fy = np.clip((np.asarray(y, float) - self.y0) / self.res, 0.0, ny - 1.000001)
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = (fx - ix)[:, None], (fy - iy)[:, None]
        m = (n[iy, ix] * (1 - tx) * (1 - ty) + n[iy, ix + 1] * tx * (1 - ty)
             + n[iy + 1, ix] * (1 - tx) * ty + n[iy + 1, ix + 1] * tx * ty)
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def terrain_field(tin_latlonh: np.ndarray, to_map: Callable, bounds, res: float, margin: float = 20.0) -> HeightField:
    """Height field over ``bounds`` (map frame) + ``margin`` from TIN vertices."""
    if len(tin_latlonh) == 0:
        raise ValueError("terrain: no TIN vertices for the world's mesh codes")
    x, y = to_map(tin_latlonh[:, 0], tin_latlonh[:, 1])
    xmin, xmax, ymin, ymax = bounds
    m = margin + 3 * res                       # TIN vertices a little beyond the grid: no hull gaps at the edge
    keep = (x > xmin - m) & (x < xmax + m) & (y > ymin - m) & (y < ymax + m)
    if keep.sum() < 3:
        raise ValueError("terrain: the TIN does not cover the world's extent")
    return HeightField.from_points(np.stack([x[keep], y[keep]], 1), tin_latlonh[keep, 2],
                                   (xmin - margin, xmax + margin, ymin - margin, ymax + margin), res)


def flat_field(bounds, res: float, margin: float = 20.0) -> HeightField:
    """A level height field (z = 0): worlds without terrain data."""
    xmin, xmax, ymin, ymax = bounds
    x0, y0 = np.floor((xmin - margin) / res) * res, np.floor((ymin - margin) / res) * res
    nx = int(np.ceil((xmax + margin - x0) / res)) + 1
    ny = int(np.ceil((ymax + margin - y0) / res)) + 1
    return HeightField(float(x0), float(y0), float(res), np.zeros((ny, nx)))
