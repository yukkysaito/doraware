"""Polygon -> triangle mesh helpers shared by world sources (no I/O).

* :func:`triangulate` triangulates one planar 3D polygon with holes: fast
  paths for triangles and convex rings, otherwise a constrained Delaunay
  triangulation (shapely / GEOS) in the polygon's plane, which never adds
  vertices, so per-vertex attributes (texture coordinates) carry over.
  Triangles wind counter-clockwise about the polygon's Newell normal (the
  orientation of its exterior ring), i.e. they face the way the polygon does.
* :func:`map_to_godot` converts map-frame vertices to the Godot / glTF frame.
* :func:`footprint` gives a counter-clockwise 2D outline.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import shapely

Triangles = Tuple[np.ndarray, np.ndarray]     # vertices (n, 3), triangle indices (m, 3)


def newell_normal(ring: np.ndarray) -> np.ndarray:
    nxt = np.roll(ring, -1, axis=0)
    n = np.array([np.sum((ring[:, 1] - nxt[:, 1]) * (ring[:, 2] + nxt[:, 2])),
                  np.sum((ring[:, 2] - nxt[:, 2]) * (ring[:, 0] + nxt[:, 0])),
                  np.sum((ring[:, 0] - nxt[:, 0]) * (ring[:, 1] + nxt[:, 1]))])
    return n


def _plane_basis(normal: np.ndarray) -> np.ndarray:
    n = normal / np.linalg.norm(normal)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, n)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(n, u)])        # rows u, v with u x v = n


def _convex_ccw(p2: np.ndarray) -> bool:
    d = np.roll(p2, -1, axis=0) - p2
    cross = d[:, 0] * np.roll(d, -1, axis=0)[:, 1] - d[:, 1] * np.roll(d, -1, axis=0)[:, 0]
    return bool(np.all(cross > -1e-12))


def triangulate(rings: List[np.ndarray], min_area: float = 1e-6) -> Optional[Triangles]:
    """Triangles of the polygon ``rings`` (exterior first, then holes; (n, 3) each,
    not closed). None if the polygon is degenerate (area below ``min_area``)."""
    ext = rings[0]
    normal = newell_normal(ext)
    area = 0.5 * float(np.linalg.norm(normal))
    if area < min_area or len(ext) < 3:
        return None
    verts = np.concatenate(rings) if len(rings) > 1 else ext
    if len(rings) == 1 and len(ext) == 3:
        return ext, np.array([[0, 1, 2]])
    basis = _plane_basis(normal)
    p2 = verts @ basis.T
    if len(rings) == 1 and _convex_ccw(p2):
        k = np.arange(1, len(ext) - 1)
        return ext, np.stack([np.zeros_like(k), k, k + 1], axis=1)
    offsets = np.cumsum([0] + [len(r) for r in rings])
    try:
        poly = shapely.Polygon(p2[:offsets[1]], [p2[offsets[i]:offsets[i + 1]] for i in range(1, len(rings))])
        tris = shapely.constrained_delaunay_triangles(shapely.make_valid(poly) if not poly.is_valid else poly)
    except (shapely.errors.GEOSException, ValueError):
        return None
    lookup = {tuple(np.round(p, 9)): i for i, p in enumerate(p2)}
    out = []
    for t in getattr(tris, "geoms", []):
        c = np.asarray(t.exterior.coords)[:3]
        try:
            idx = [lookup[tuple(np.round(q, 9))] for q in c]
        except KeyError:
            continue                    # a vertex created by make_valid (self-intersecting input): skip
        a, b, cc = p2[idx[0]], p2[idx[1]], p2[idx[2]]
        if (b[0] - a[0]) * (cc[1] - a[1]) - (b[1] - a[1]) * (cc[0] - a[0]) < 0:
            idx = [idx[0], idx[2], idx[1]]
        out.append(idx)
    if not out:
        return None
    return verts, np.array(out)


def map_to_godot(v: np.ndarray) -> np.ndarray:
    """Map frame (x east, y north, z up) -> Godot / glTF (X = x, Y = z, Z = -y);
    a proper rotation, so triangle winding is preserved."""
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


def footprint(points_xy: np.ndarray) -> Optional[np.ndarray]:
    """Counter-clockwise outline of a 2D ring (None if degenerate)."""
    p = np.asarray(points_xy, dtype=float)[:, :2]
    if len(p) < 3:
        return None
    a = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    if abs(a) < 1e-6:
        return None
    return p if a > 0 else p[::-1]
