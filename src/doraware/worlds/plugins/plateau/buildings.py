"""Buildings of a ``plateau`` world: one GLB per mesh code (``chunk_size`` chunks) at their
surveyed heights, textured (``worlds/atlas.py``) or coloured by usage, and their
footprints with base and top heights (the collision walls)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import shapely
import shapely.geometry
from shapely.ops import unary_union

from doraware.worlds.atlas import Atlas
from doraware.worlds.gltf import GlbWriter, Material, Mesh, Primitive, flat_normals
from doraware.worlds.manifest import WorldLayer
from doraware.worlds.mesh import map_to_godot, triangulate
from doraware.worlds.plugins.plateau.citygml import CityObject, TextureCoords
from doraware.worlds.plugins.plateau.params import MapFrame
from doraware.worlds.plugins.plateau.style import ROOF, USAGE_GROUP, WALL
from doraware.worlds.plugins.plateau.terrain import HeightField

# 普通無壁舎 / 堅ろう無壁舎 (codelists/Building_class.xml): roofed structures without walls
# (canopies, arcades, carports). Only their roofs are shown and they are not walls: a car
# passes under them, and their solid (walls from the ground to the roof) would block the road below.
WALLLESS_CLASSES = ("3003", "3004")


def building_layer(code: str, objs: List[CityObject], tex: Dict[str, TextureCoords], gml_dir: Path,
                   out_dir: Path, stats, terrain: HeightField, base_offsets: List[float], frame: MapFrame, *,
                   lod: int, textures: bool, texture_scale: float
                   ) -> Tuple[Optional[WorldLayer], List[Dict[str, Any]], Tuple]:
    """The buildings of mesh code ``code`` inside the extent (best LOD up to ``lod``):
    ``buildings_<code>.glb`` in ``out_dir`` (None if there is nothing to draw), their
    footprints (collision.json polygons) and their map bounds (lo, hi). Appends each
    footprint's base height above the terrain to ``base_offsets`` and counts in ``stats``."""
    # parts[(chunk, material key)] -> list of (vertices, triangles, uv or None)
    parts: Dict[Tuple[Tuple[int, int], Any], List] = defaultdict(list)
    images: Dict[str, Path] = {}
    textured: List[Tuple[Tuple[int, int], str, np.ndarray, np.ndarray, np.ndarray]] = []
    fps: List[Dict[str, Any]] = []
    lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for obj in objs:
        best = obj.best_lod(lod)
        if best is None:
            continue
        polys = obj.lods[best]
        proj = [[frame.project(r) for r in p.rings] for p in polys]
        allv = np.concatenate([r for rings in proj for r in rings])
        xy = allv[:, :2]
        if not frame.inside(xy):
            continue
        base, top = float(allv[:, 2].min()), float(allv[:, 2].max())
        lo, hi = np.minimum(lo, xy.min(axis=0)), np.maximum(hi, xy.max(axis=0))
        chunk = frame.chunk(xy)
        group = USAGE_GROUP.get(obj.usage, "other")
        wallless = obj.cls in WALLLESS_CLASSES
        if wallless:
            stats["wallless"] += 1
        for p, rings in zip(polys, proj):
            if wallless and not _is_roof(p.kind, rings[0], base):
                continue
            tri = triangulate(rings)
            if tri is None:
                stats["skipped_polygons"] += 1
                continue
            verts, idx = tri
            t = tex.get(p.ring_ids[0]) if textures and len(p.rings) == 1 else None
            if t is not None and len(t.uv) == len(p.rings[0]):
                images.setdefault(t.image, gml_dir / t.image)
                textured.append((chunk, t.image, verts, idx, t.uv))
            else:
                roof = p.kind in ("roof", "ceiling") or (p.kind == "lod1" and _faces_up(verts, base))
                parts[(chunk, "roof" if roof else group)].append((verts, idx, None))
        outline = [] if wallless else building_footprints(obj, frame)
        if not wallless and not outline:
            stats["no_footprint"] += 1       # e.g. a solid whose bottom face is mis-oriented: reported
        for k, poly in enumerate(outline):
            poly = shapely.geometry.polygon.orient(poly, 1.0)            # outer ring counter-clockwise
            c = poly.representative_point()
            base_offsets.append(base - float(terrain.sample(c.x, c.y)))
            fps.append({"id": obj.gml_id if k == 0 else f"{obj.gml_id}#{k}", "kind": "building",
                        "points": np.round(np.asarray(poly.exterior.coords)[:-1], 3).tolist(),
                        "holes": [np.round(np.asarray(h.coords)[:-1], 3).tolist() for h in poly.interiors],
                        "base": round(base, 3), "top": round(top, 3)})
    atlas = None
    if textured:
        atlas = Atlas(images, scale=texture_scale)
        for chunk, image, verts, idx, uv in textured:
            page, guv = atlas.remap(image, uv)
            parts[(chunk, ("atlas", page))].append((verts, idx, guv))
        stats["uv_clamped"] += atlas.clamped
    if not parts:
        return None, fps, (lo, hi)
    w = GlbWriter()
    mats: Dict[Any, int] = {}

    def material(key) -> int:
        if key not in mats:
            if isinstance(key, tuple):
                mats[key] = w.add_material(Material(f"facade_atlas_{key[1]}", (1.0, 1.0, 1.0, 1.0), 0.85,
                                                    image=atlas.encode(key[1]), double_sided=True))
            elif key == "roof":
                mats[key] = w.add_material(Material("roof", (*ROOF, 1.0), 0.8, double_sided=True))
            else:
                mats[key] = w.add_material(Material(f"wall_{key}", (*WALL[key], 1.0), 0.9, double_sided=True))
        return mats[key]

    triangles = 0
    for chunk in sorted({c for c, _ in parts}):
        mesh = Mesh(f"buildings_{code}_{chunk[0]}_{chunk[1]}")
        for key in sorted((k for c, k in parts if c == chunk), key=str):
            pos, nrm, uvs = [], [], []
            for verts, idx, uv in parts[(chunk, key)]:
                g = map_to_godot(verts)
                p, n = flat_normals(g, idx.reshape(-1))
                pos.append(p)
                nrm.append(n)
                if uv is not None:
                    uvs.append(uv[idx.reshape(-1)])
            pos_a = np.concatenate(pos)
            triangles += len(pos_a) // 3
            mesh.primitives.append(Primitive(pos_a, np.arange(len(pos_a)), material(key), np.concatenate(nrm),
                                             np.concatenate(uvs) if uvs else None))
        w.add_mesh(mesh)
    name = f"buildings_{code}.glb"
    w.write(out_dir / name, extras={"source": "PLATEAU", "mesh_code": code})
    return WorldLayer(f"buildings_{code}", "buildings", name, triangles), fps, (lo, hi)


def building_footprints(obj: CityObject, frame: MapFrame) -> List[shapely.Polygon]:
    """Outline of the building at the ground, all parts: the union of the bottom
    faces of its LOD1 solids (horizontal, facing down: clockwise from above), or,
    without LOD1, of its LOD2 ground surfaces. A building of several parts or with
    a courtyard gives several polygons / polygons with holes."""
    def faces(lod: int, kind: str, down_only: bool) -> List[shapely.Polygon]:
        out = []
        for p in obj.lods.get(lod, []):
            r = p.rings[0]
            if p.kind != kind or float(np.ptp(r[:, 2])) >= 0.05:
                continue
            xy = [np.stack(frame.proj.to_map(ring[:, 0], ring[:, 1]), axis=1) for ring in p.rings]
            e = xy[0]
            area = 0.5 * float(np.sum(e[:, 0] * np.roll(e[:, 1], -1) - np.roll(e[:, 0], -1) * e[:, 1]))
            if abs(area) < 1e-3 or (down_only and area > 0):
                continue
            out.append(shapely.Polygon(e, xy[1:]).buffer(0))
        return out

    polys = faces(1, "lod1", True) or faces(2, "ground", False)
    if not polys:
        return []
    u = unary_union(polys)
    return [g for g in getattr(u, "geoms", [u]) if isinstance(g, shapely.Polygon) and g.area > 1e-2]


def _is_roof(kind: str, ring: np.ndarray, base: float) -> bool:
    """A roof-like polygon: an LOD2 roof / ceiling, or the top face of an LOD1 solid
    (horizontal, above the building's base)."""
    if kind in ("roof", "ceiling"):
        return True
    return kind == "lod1" and _faces_up(ring, base)


def _faces_up(verts: np.ndarray, base: float) -> bool:
    return float(np.ptp(verts[:, 2])) < 1e-3 and float(verts[:, 2].max()) - base > 0.5
