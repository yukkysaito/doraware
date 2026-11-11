"""Geodetic latitude / longitude -> the local map frame (metres).

The map frame of a geo-referenced world is a Transverse Mercator projection
of the GRS80 ellipsoid (the ellipsoid of JGD2011, which PLATEAU uses) with its
central meridian and origin at the world's origin and scale 1 on the central
meridian: x east, y north, in metres. It is the projection of the Japanese
plane rectangular coordinate systems (EPSG:6669-6687) with the zone origin
moved to the world origin, so distances are true to better than 1e-4 within
the few kilometres of a world (scale grows with ``1 + x^2 / (2 R^2)``).

The series are Krueger's to fifth order in the third flattening (Kawase 2011,
the formulas of the Geospatial Information Authority of Japan), accurate to
well below a millimetre at these distances. Heights are not projected: a
world's height datum is its own (``WorldManifest.origin_height``).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

GRS80_A = 6378137.0
GRS80_F = 1.0 / 298.257222101

_n = GRS80_F / (2.0 - GRS80_F)
_A = GRS80_A / (1.0 + _n) * (1.0 + _n ** 2 / 4.0 + _n ** 4 / 64.0)
_ALPHA = (
    _n / 2.0 - 2.0 * _n ** 2 / 3.0 + 5.0 * _n ** 3 / 16.0 + 41.0 * _n ** 4 / 180.0 - 127.0 * _n ** 5 / 288.0,
    13.0 * _n ** 2 / 48.0 - 3.0 * _n ** 3 / 5.0 + 557.0 * _n ** 4 / 1440.0 + 281.0 * _n ** 5 / 630.0,
    61.0 * _n ** 3 / 240.0 - 103.0 * _n ** 4 / 140.0 + 15061.0 * _n ** 5 / 26880.0,
    49561.0 * _n ** 4 / 161280.0 - 179.0 * _n ** 5 / 168.0,
    34729.0 * _n ** 5 / 80640.0,
)
_K = 2.0 * math.sqrt(_n) / (1.0 + _n)


def _tm(lat: np.ndarray, dlon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Easting, northing (from the equator) on the meridian ``dlon = 0`` [m]."""
    s = np.sin(lat)
    t = np.sinh(np.arctanh(s) - _K * np.arctanh(_K * s))
    xi = np.arctan2(t, np.cos(dlon))
    eta = np.arctanh(np.sin(dlon) / np.sqrt(1.0 + t * t))
    north, east = xi.copy(), eta.copy()
    for j, a in enumerate(_ALPHA, start=1):
        north += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        east += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    return _A * east, _A * north


class LocalProjection:
    """Projection of geodetic coordinates (degrees, GRS80 / JGD2011) onto the
    map frame of a world with origin ``(origin_lat, origin_lon)``."""

    def __init__(self, origin_lat: float, origin_lon: float):
        if not (-80.0 <= origin_lat <= 84.0 and -180.0 <= origin_lon <= 180.0):
            raise ValueError(f"origin {origin_lat}, {origin_lon} is not a valid latitude / longitude")
        self.origin_lat = float(origin_lat)
        self.origin_lon = float(origin_lon)
        _, self._north0 = _tm(np.radians([self.origin_lat]), np.zeros(1))

    def to_map(self, lat, lon) -> Tuple[np.ndarray, np.ndarray]:
        """Latitude, longitude [deg] (scalars or arrays) -> map x (east), y (north) [m]."""
        lat = np.radians(np.asarray(lat, dtype=float))
        dlon = np.radians(np.asarray(lon, dtype=float) - self.origin_lon)
        east, north = _tm(lat, dlon)
        return east, north - self._north0[0]

    def to_geo(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        """Map x (east), y (north) [m] (scalars or arrays) -> latitude, longitude [deg]: the
        inverse of :meth:`to_map` (Newton's method on it, to well below a millimetre)."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        lat = self.origin_lat + np.degrees(y / GRS80_A)
        lon = self.origin_lon + np.degrees(x / (GRS80_A * math.cos(math.radians(self.origin_lat))))
        h = 1e-6                                          # [deg] finite difference step
        for _ in range(4):
            mx, my = self.to_map(lat, lon)
            ex, ey = x - mx, y - my
            ax, ay = self.to_map(lat + h, lon)
            bx, by = self.to_map(lat, lon + h)
            j11, j21 = (ax - mx) / h, (ay - my) / h       # d(x, y) / d lat
            j12, j22 = (bx - mx) / h, (by - my) / h       # d(x, y) / d lon
            det = j11 * j22 - j12 * j21
            lat = lat + (j22 * ex - j12 * ey) / det
            lon = lon + (-j21 * ex + j11 * ey) / det
        return lat, lon
