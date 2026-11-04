"""Surfaces on the terrain: draped polygons, side faces and the painted ground texture.

* :func:`drape` cuts a map-frame polygon by the terrain triangles
  (:class:`~doraware.worlds.plugins.plateau.terrain.HeightField`) and gives each
  piece its height: on the terrain (plus an offset, raised sidewalks) or from
  any height function (bridge and elevated decks). Each piece is planar on one
  terrain triangle, so a draped surface follows the displayed terrain exactly.
* :func:`side_faces` builds vertical faces along a polyline between two height
  profiles (kerbs, deck edges, parapets).
* :func:`paint` rasterises at-grade surfaces by class into an RGB image: the
  terrain mesh is textured with it, so roads at grade *are* the terrain (no
  z-fighting, no gaps on slopes).

Pure geometry, no I/O; deterministic.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
import shapely.geometry
from PIL import Image, ImageDraw

from doraware.worlds.mesh import triangulate
from doraware.worlds.plugins.plateau.terrain import HeightField

Triangles = Tuple[np.ndarray, np.ndarray]
HeightFn = Callable[[np.ndarray], np.ndarray]       # (n, 2) map xy -> (n,) z


def _polygons(g) -> List[shapely.Polygon]:
    if isinstance(g, shapely.Polygon):
        return [g] if not g.is_empty else []
    return [p for part in getattr(g, "geoms", []) for p in _polygons(part)]


def drape(poly: shapely.Polygon, field: HeightField, z: Optional[HeightFn] = None,
          offset: float = 0.0, min_area: float = 1e-4) -> Optional[Triangles]:
    """Upward (counter-clockwise) triangles of ``poly`` cut by the terrain
    triangles; vertex heights ``z(xy)`` or, without ``z``, the terrain + ``offset``."""
    poly = poly if poly.is_valid else shapely.make_valid(poly)
    if poly.is_empty or poly.area < min_area:
        return None
    xmin, ymin, xmax, ymax = poly.bounds
    tri2d = field.triangles_2d(*field.cells(xmin, xmax, ymin, ymax))
    cells = shapely.polygons(tri2d)
    hit = shapely.intersects(cells, poly)
    pieces = shapely.intersection(cells[hit], poly)
    verts, idx, n = [], [], 0
    for piece in pieces:
        for p in _polygons(piece):
            if p.area < min_area:
                continue
            p = shapely.geometry.polygon.orient(p, 1.0)
            rings = [np.asarray(p.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in p.interiors]
            rings = [np.hstack([r, np.zeros((len(r), 1))]) for r in rings]
            tri = triangulate(rings)
            if tri is None:
                continue
            v, t = tri
            verts.append(v)
            idx.append(t + n)
            n += len(v)
    if not verts:
        return None
    v = np.concatenate(verts)
    t = np.concatenate(idx)
    e1, e2 = v[t[:, 1], :2] - v[t[:, 0], :2], v[t[:, 2], :2] - v[t[:, 0], :2]
    t = t[e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > 1e-9]          # no slivers (collinear cut points)
    if not len(t):
        return None
    v[:, 2] = z(v[:, :2]) if z is not None else field.sample(v[:, 0], v[:, 1]) + offset
    return v, t


def densify(pts: np.ndarray, step: float, closed: bool) -> np.ndarray:
    """Points of a polyline with extra points so no segment is longer than ``step``."""
    pts = np.asarray(pts, float)
    nxt = np.roll(pts, -1, axis=0) if closed else pts[1:]
    cur = pts if closed else pts[:-1]
    out = []
    for a, b in zip(cur, nxt):
        k = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        t = np.arange(k)[:, None] / k
        out.append(a + t * (b - a))
    if not closed:
        out.append(pts[-1:])
    return np.concatenate(out) if out else pts


def side_faces(pts: np.ndarray, bottom: np.ndarray, top: np.ndarray, closed: bool, facing_right: bool) -> Triangles:
    """Vertical faces along the polyline ``pts`` (n, 2) from ``bottom`` to ``top``
    (per point); they face to the right of the direction of travel if
    ``facing_right``, else to the left."""
    a = np.asarray(pts, float)
    ia = np.arange(len(a))
    ib = np.roll(ia, -1) if closed else ia[1:]
    ia = ia if closed else ia[:-1]
    n = len(a)
    verts = np.concatenate([np.column_stack([a, bottom]), np.column_stack([a, top])])
    q = np.stack([ia, ib, ib + n, ia, ib + n, ia + n], axis=1).reshape(-1, 3)
    # (a0, b0, b1): normal (b0 - a0) x (b1 - a0) = d x up points to the right of d
    if not facing_right:
        q = q[:, ::-1]
    return verts, q


def rings_out(poly: shapely.Polygon) -> List[np.ndarray]:
    """Rings (n, 2), not closed, of a polygon oriented so that the outside of the
    polygon is on the right of the direction of travel (outer ring
    counter-clockwise, holes clockwise): side faces with ``facing_right`` face away."""
    p = shapely.geometry.polygon.orient(poly, 1.0)
    return [np.asarray(p.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in p.interiors]


def paint(layers: Sequence[Tuple[Tuple[float, float, float], List[shapely.Polygon]]],
          base: Tuple[float, float, float], bounds: Tuple[float, float, float, float], px: float,
          seed: int = 0, grain: float = 0.035, supersample: int = 2) -> Image.Image:
    """RGB image of ``bounds`` (map xmin, xmax, ymin, ymax; row 0 = north) at
    ``px`` metres per pixel: the ``base`` colour with the polygons of each layer
    painted over it in order (anti-aliased), plus a fixed fine grain."""
    xmin, xmax, ymin, ymax = bounds
    w, h = int(round((xmax - xmin) / px)), int(round((ymax - ymin) / px))
    s = supersample
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    box = shapely.box(xmin, ymin, xmax, ymax)

    def to_px(c: np.ndarray) -> List[Tuple[float, float]]:
        return [((x - xmin) / px * s, (ymax - y) / px * s) for x, y in c]

    for color, polys in layers:
        mask = Image.new("L", (w * s, h * s), 0)
        d = ImageDraw.Draw(mask)
        drawn = False
        for poly in polys:
            if not poly.intersects(box):
                continue
            for p in _polygons(poly.intersection(box)):
                d.polygon(to_px(np.asarray(p.exterior.coords)), fill=255)
                for r in p.interiors:
                    d.polygon(to_px(np.asarray(r.coords)), fill=0)
                drawn = True
        if not drawn:
            continue
        a = np.asarray(mask.resize((w, h), Image.BOX), np.float32)[:, :, None] / 255.0
        img = img * (1.0 - a) + np.asarray(color, np.float32) * a
    rng = np.random.default_rng(seed)
    img *= 1.0 + grain * rng.standard_normal((h, w, 1)).astype(np.float32)
    return Image.fromarray(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")


def plane_grade(ring: np.ndarray) -> float:
    """Grade of the plane through a 3D ring (Newell normal)."""
    nxt = np.roll(ring, -1, axis=0)
    n = np.array([np.sum((ring[:, 1] - nxt[:, 1]) * (ring[:, 2] + nxt[:, 2])),
                  np.sum((ring[:, 2] - nxt[:, 2]) * (ring[:, 0] + nxt[:, 0])),
                  np.sum((ring[:, 0] - nxt[:, 0]) * (ring[:, 1] + nxt[:, 1]))])
    return float(np.hypot(n[0], n[1]) / max(abs(n[2]), 1e-12))


def merge(parts: Sequence[Triangles]) -> Optional[Triangles]:
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    off = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.concatenate([v for v, _ in parts]), np.concatenate([t + o for (_, t), o in zip(parts, off)])


def color_layers(classes: Dict[str, Tuple[float, float, float]], order: Sequence[str],
                 polys: Dict[str, List[shapely.Polygon]]):
    """``paint`` layers in ``order`` from per-class polygons."""
    return [(classes[c], polys.get(c, [])) for c in order]
