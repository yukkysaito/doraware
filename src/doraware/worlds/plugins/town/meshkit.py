"""Mesh building blocks of a ``town`` world (map frame in, glTF layers out).

:class:`Builder` collects triangles per material: flat polygons (with holes) at a
height, vertical walls along rings, prisms, and arbitrary triangles. UVs are
planar in metres (``uv_scale``) so the GUI's materials tile in world units.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import shapely

from doraware.worlds.gltf import GlbWriter, Material, Mesh, Primitive
from doraware.worlds.manifest import WorldLayer
from doraware.worlds.mesh import map_to_godot


def polygons(geom) -> List[shapely.Polygon]:
    """The polygons of a (multi)polygon or collection (empty parts dropped)."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for part in getattr(geom, "geoms", []) for g in polygons(part)]


def triangles_2d(poly: shapely.Polygon) -> Tuple[np.ndarray, np.ndarray]:
    """Counter-clockwise triangles of a polygon with holes: vertices (n, 2), indices (m, 3)."""
    tris = shapely.constrained_delaunay_triangles(poly)
    pts, idx = [], []
    for t in getattr(tris, "geoms", []):
        c = np.asarray(t.exterior.coords)[:3]
        if (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0]) < 0:
            c = c[[0, 2, 1]]
        idx.append(np.arange(3) + len(pts) * 3)
        pts.append(c)
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(pts), np.array(idx)


FACADE_ROW = 1000.0    # [m] a facade's u: FACADE_ROW * (its number of whole bays) + its position (facade_u)


def facade_u(length: float, bay: float) -> Tuple[float, int, float]:
    """A wall's row of window bays: as many whole bays as fit, centred on it (a margin at
    each end). Returns the u of its start, the number of bays n and the margin. Along the
    wall u runs from there by the distance; the bays are the u - FACADE_ROW * n - bay in
    [0, n * bay] (the GUI's facade.gdshader decodes it so; a wall shorter than a bay has none)."""
    n = int(length // bay)
    margin = (length - n * bay) / 2.0
    return FACADE_ROW * n + bay - margin, n, margin


class Builder:
    def __init__(self) -> None:
        self.parts: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    def add(self, material: str, pos: np.ndarray, tris: np.ndarray, normals: np.ndarray, uvs: np.ndarray) -> None:
        if len(tris):
            self.parts.setdefault(material, []).append((np.asarray(pos, float), np.asarray(tris, np.int64),
                                                        np.asarray(normals, float), np.asarray(uvs, float)))

    def flat(self, material: str, geom, z: float, uv_scale: float = 1.0, down: bool = False) -> None:
        """Horizontal polygon(s) at height ``z`` facing up (or down)."""
        for poly in polygons(geom):
            v2, t = triangles_2d(poly)
            if not len(t):
                continue
            if down:
                t = t[:, [0, 2, 1]]
            pos = np.column_stack([v2, np.full(len(v2), z)])
            nrm = np.tile([0.0, 0.0, -1.0 if down else 1.0], (len(v2), 1))
            self.add(material, pos, t, nrm, v2 / uv_scale)

    def wall(self, material: str, ring: np.ndarray, z0: float, z1: float, outward: bool = True,
             closed: bool = True, uv_scale: float = 1.0, grid: Optional[float] = None) -> None:
        """Vertical quads along a ring (counter-clockwise ring: ``outward`` faces away from its inside).
        With ``grid`` (a window bay [m]) each wall's u is that of its own row of bays, centred on
        it (see ``facade_u``), for the GUI's facades."""
        r = np.asarray(ring, float)[:, :2]
        if closed and np.allclose(r[0], r[-1]):
            r = r[:-1]
        a, b = (r, np.roll(r, -1, axis=0)) if closed else (r[:-1], r[1:])
        d = b - a
        ln = np.linalg.norm(d, axis=1)
        keep = ln > 1e-6
        a, b, d, ln = a[keep], b[keep], d[keep], ln[keep]
        if not len(a):
            return
        n = np.column_stack([d[:, 1], -d[:, 0], np.zeros(len(d))]) / ln[:, None]   # right of travel: outward of a CCW ring
        if not outward:
            n = -n
        k = len(a)
        if grid:
            u0 = np.array([facade_u(float(x), grid)[0] for x in ln])
            u1 = u0 + ln
            uv_scale = 1.0
        else:
            u0 = np.concatenate([[0.0], np.cumsum(ln)[:-1]])
            u1 = u0 + ln
        pos = np.concatenate([np.column_stack([a, np.full(k, z0)]), np.column_stack([b, np.full(k, z0)]),
                              np.column_stack([b, np.full(k, z1)]), np.column_stack([a, np.full(k, z1)])])
        uv = np.concatenate([np.column_stack([u0, np.full(k, z0)]), np.column_stack([u1, np.full(k, z0)]),
                             np.column_stack([u1, np.full(k, z1)]), np.column_stack([u0, np.full(k, z1)])])
        i = np.arange(k)
        q = [i, i + k, i + 2 * k, i + 3 * k]
        tris = np.concatenate([np.stack([q[0], q[1], q[2]], 1), np.stack([q[0], q[2], q[3]], 1)])
        if not outward:
            tris = tris[:, [0, 2, 1]]
        self.add(material, pos, tris, np.tile(n, (4, 1)), uv / uv_scale)

    def prism(self, wall_mat: str, top_mat: Optional[str], poly: shapely.Polygon, z0: float, z1: float,
              uv_scale: float = 1.0, grid: Optional[float] = None) -> None:
        poly = shapely.geometry.polygon.orient(poly, 1.0)
        self.wall(wall_mat, np.asarray(poly.exterior.coords), z0, z1, True, uv_scale=uv_scale, grid=grid)
        for h in poly.interiors:                                       # CW hole: faces inward
            self.wall(wall_mat, np.asarray(h.coords), z0, z1, True, uv_scale=uv_scale, grid=grid)
        if top_mat:
            self.flat(top_mat, poly, z1, uv_scale)

    def box(self, material: str, cx: float, cy: float, yaw: float, length: float, width: float, z0: float,
            z1: float) -> None:
        c, s = np.cos(yaw), np.sin(yaw)
        loc = np.array([[-length / 2, -width / 2], [length / 2, -width / 2], [length / 2, width / 2],
                        [-length / 2, width / 2]])
        pts = np.column_stack([cx + c * loc[:, 0] - s * loc[:, 1], cy + s * loc[:, 0] + c * loc[:, 1]])
        self.prism(material, material, shapely.Polygon(pts), z0, z1)

    def triangles(self) -> int:
        return sum(len(p[1]) for parts in self.parts.values() for p in parts)

    def write(self, path: Path, name: str, kind: str, materials: Dict[str, Material]) -> WorldLayer:
        """One glTF mesh with a primitive per material (map frame -> Godot frame)."""
        w = GlbWriter()
        mesh = Mesh(name)
        for mat_name in sorted(self.parts):
            parts = self.parts[mat_name]
            pos, idx, nrm, uv, off = [], [], [], [], 0
            for p, t, n, u in parts:
                pos.append(p)
                idx.append(t + off)
                nrm.append(n)
                uv.append(u)
                off += len(p)
            m = w.add_material(materials[mat_name])
            mesh.primitives.append(Primitive(map_to_godot(np.concatenate(pos)), np.concatenate(idx).reshape(-1),
                                             m, map_to_godot(np.concatenate(nrm)), np.concatenate(uv)))
        w.add_mesh(mesh)
        w.write(path)
        return WorldLayer(name, kind, path.name, self.triangles())


def ring_points(geoms: Iterable) -> List[np.ndarray]:
    """All rings (exteriors and holes) of polygons, as (n, 2) arrays."""
    out = []
    for poly in geoms:
        out.append(np.asarray(poly.exterior.coords))
        out.extend(np.asarray(h.coords) for h in poly.interiors)
    return out
