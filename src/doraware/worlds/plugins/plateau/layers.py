"""The ground layers of a ``plateau`` world as GLB files: the terrain with the at-grade road
surfaces painted on (``chunk_size`` chunks), cut away under the decks resting on it; the
raised at-grade surfaces (sidewalks, medians) with kerbs; the decks. Also the terrain part
of the simulator's ground (``ground.bin``): the displayed terrain mesh."""
from __future__ import annotations

import io
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import shapely
from shapely import STRtree

from doraware.worlds.gltf import GlbWriter, Material, Mesh, Primitive, flat_normals
from doraware.worlds.manifest import WorldLayer
from doraware.worlds.mesh import map_to_godot
from doraware.worlds.plugins.plateau.ground import cut, densify, drape, merge, paint, rings_out, side_faces, skirts
from doraware.worlds.plugins.plateau.params import MapFrame
from doraware.worlds.plugins.plateau.roads import RoadSurface
from doraware.worlds.plugins.plateau.style import DECK_CONCRETE, GROUND, KERB, PAINT, PAINT_ORDER, PARAPET, ROAD
from doraware.worlds.plugins.plateau.terrain import HeightField


def resting_area(parts) -> Tuple[Optional[shapely.Geometry], Optional[Callable[[np.ndarray], np.ndarray]]]:
    """The area of the deck parts resting on the terrain (``Decks.resting``) and the
    height of the lowest such deck at map points (NaN off them)."""
    if not parts:
        return None, None
    polys = [p for p, _ in parts]
    planes = np.array([abc for _, abc in parts])
    hole = shapely.union_all(polys)
    shapely.prepare(hole)
    tree = STRtree(polys)

    def deck_z(xy: np.ndarray) -> np.ndarray:
        z = np.full(len(xy), np.nan)
        ip, ik = tree.query_nearest(shapely.points(xy), max_distance=0.05, all_matches=True)
        if len(ip):
            zk = planes[ik, 0] * xy[ip, 0] + planes[ik, 1] * xy[ip, 1] + planes[ik, 2]
            np.fmin.at(z, ip, zk)
        return z
    return hole, deck_z


def terrain_triangles(terrain: HeightField, hole: Optional[shapely.Geometry]) -> np.ndarray:
    """The ground's terrain (Godot frame triangles): the displayed terrain mesh, cut where
    decks rest on it."""
    ny, nx = terrain.z.shape
    v, t, _ = cut(terrain, slice(0, ny - 1), slice(0, nx - 1), hole)
    return map_to_godot(v)[t]


def chunks(terrain: HeightField, chunk_size: float):
    """Cell index ranges of the terrain per chunk (``chunk_size``, aligned to the map origin)."""
    cs = chunk_size
    xmin, xmax, ymin, ymax = terrain.bounds
    for cy in range(int(np.floor(ymin / cs)), int(np.ceil(ymax / cs))):
        for cx in range(int(np.floor(xmin / cs)), int(np.ceil(xmax / cs))):
            x0, x1 = max(cx * cs, xmin), min((cx + 1) * cs, xmax)
            y0, y1 = max(cy * cs, ymin), min((cy + 1) * cs, ymax)
            if x1 - x0 < terrain.res / 2 or y1 - y0 < terrain.res / 2:
                continue
            iy, ix = terrain.cells(x0 + 1e-6, x1 - 1e-6, y0 + 1e-6, y1 - 1e-6)
            yield (cx, cy), iy, ix


def terrain_layer(terrain: HeightField, at_grade: List[RoadSurface], out_dir: Path, *, chunk_size: float,
                  paint_resolution: float, hole: Optional[shapely.Geometry] = None, deck_z=None) -> WorldLayer:
    """The terrain with the at-grade road surfaces painted on (per chunk), cut away
    under the decks resting on it (``hole``), with skirts where it stands above them."""
    by_cls: Dict[str, List[shapely.Polygon]] = defaultdict(list)
    for r in at_grade:
        by_cls[r.cls].append(r.poly)
    trees = {c: (STRtree(p), p) for c, p in by_cls.items()}
    w = GlbWriter()
    triangles = 0
    for (cx, cy), iy, ix in chunks(terrain, chunk_size):
        verts, tris, normals = cut(terrain, iy, ix, hole)
        if not len(tris):
            continue
        ys = terrain.y0 + np.array([iy.start, iy.stop]) * terrain.res
        xs = terrain.x0 + np.array([ix.start, ix.stop]) * terrain.res
        x0, x1, y0, y1 = float(xs[0]), float(xs[1]), float(ys[0]), float(ys[1])
        box = shapely.box(x0, y0, x1, y1)
        layers = []
        for c in PAINT_ORDER:
            if c in trees:
                tree, polys = trees[c]
                layers.append((PAINT[c], [polys[k] for k in tree.query(box)]))
        seed = zlib.crc32(f"{cx},{cy}".encode())
        img = paint(layers, GROUND, (x0, x1, y0, y1), paint_resolution, seed=seed)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88, optimize=True)
        mat = w.add_material(Material(f"terrain_{cx}_{cy}", (1.0, 1.0, 1.0, 1.0), 0.95, image=buf.getvalue()))
        uv = np.stack([(verts[:, 0] - x0) / (x1 - x0), (y1 - verts[:, 1]) / (y1 - y0)], axis=1)
        mesh = Mesh(f"terrain_{cx}_{cy}")
        mesh.primitives.append(Primitive(map_to_godot(verts), tris.reshape(-1), mat, map_to_godot(normals), uv))
        w.add_mesh(mesh)
        triangles += len(tris)
    sk = skirts(hole, terrain, deck_z) if hole is not None else None
    if sk is not None:
        v, t = sk
        mat = w.add_material(Material("skirts", (*GROUND, 1.0), 0.95))
        mesh = Mesh("skirts")
        pv, n = flat_normals(map_to_godot(v), t.reshape(-1))
        mesh.primitives.append(Primitive(pv, np.arange(len(pv)), mat, n))
        w.add_mesh(mesh)
        triangles += len(t)
    w.write(out_dir / "terrain.glb", extras={"source": "PLATEAU", "kind": "terrain"})
    return WorldLayer("terrain", "terrain", "terrain.glb", triangles)


def road_layer(terrain: HeightField, at_grade: List[RoadSurface], out_dir: Path,
               frame: MapFrame) -> Optional[WorldLayer]:
    """Raised at-grade surfaces (sidewalks, medians) draped onto the terrain, with kerbs."""
    parts: Dict[Tuple[Tuple[int, int], str], List] = defaultdict(list)
    step = terrain.res / 2.0
    for r in at_grade:
        if r.cls not in KERB:
            continue
        h = ROAD[r.cls][1]
        top = drape(r.poly, terrain, offset=h)
        if top is None:
            continue
        chunk = frame.chunk(np.asarray(r.poly.exterior.coords))
        parts[(chunk, r.cls)].append(top)
        for ring in rings_out(r.poly):
            pts = densify(ring, step, closed=True)
            g = terrain.sample(pts[:, 0], pts[:, 1])
            parts[(chunk, r.cls)].append(side_faces(pts, g - 0.05, g + h, closed=True, facing_right=True))
    if not parts:
        return None
    return write_parts(out_dir, "roads", "roads",
                       {k: v for k, v in parts.items()},
                       {c: Material(f"road_{c}", (*ROAD[c][0], 1.0), 0.95, double_sided=True)
                        for c in KERB})


def deck_layer(decks, out_dir: Path) -> Optional[WorldLayer]:
    """The decks (``decks.Decks``): tops by surface class, slabs and piers, parapets."""
    parts: Dict[Tuple[Tuple[int, int], str], List] = defaultdict(list)
    for cls, tops in decks.tops.items():
        parts[((0, 0), cls)] += tops
    parts[((0, 0), "concrete")] += decks.concrete
    parts[((0, 0), "parapet")] += decks.parapets
    if not decks.tops:
        return None
    mats = {c: Material(f"deck_{c}", (*ROAD[c][0], 1.0), 0.95) for c in ROAD}
    mats["concrete"] = Material("deck_concrete", (*DECK_CONCRETE, 1.0), 0.9)
    mats["parapet"] = Material("deck_parapet", (*PARAPET, 1.0), 0.85, double_sided=True)
    return write_parts(out_dir, "decks", "bridges", parts, mats)


def write_parts(out_dir: Path, name: str, kind: str, parts, materials: Dict[str, Material]) -> WorldLayer:
    """``<name>.glb``: one mesh per chunk, one primitive per material key of
    ``parts[(chunk, key)]`` (lists of map-frame triangles, flat-shaded)."""
    w = GlbWriter()
    mats = {}
    triangles = 0
    for chunk in sorted({c for c, _ in parts}):
        mesh = Mesh(f"{name}_{chunk[0]}_{chunk[1]}")
        for key in sorted(k for c, k in parts if c == chunk):
            m = merge(parts[(chunk, key)])
            if m is None:
                continue
            if key not in mats:
                mats[key] = w.add_material(materials[key])
            v, t = m
            pos, nrm = flat_normals(map_to_godot(v), t.reshape(-1))
            triangles += len(t)
            mesh.primitives.append(Primitive(pos, np.arange(len(pos)), mats[key], nrm))
        w.add_mesh(mesh)
    w.write(out_dir / f"{name}.glb", extras={"source": "PLATEAU", "kind": kind})
    return WorldLayer(name, kind, f"{name}.glb", triangles)
