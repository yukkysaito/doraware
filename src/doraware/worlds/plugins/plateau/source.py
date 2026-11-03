"""``plateau`` world source: PLATEAU 3D city models (CityGML) -> a flat, textured world.

Pipeline (``prepare``):

1. Download the needed tiles of the city's CityGML archive (``citygml_url``):
   for each 3rd-order mesh code (標準地域メッシュ 3次, ~1 km) the ``bldg``
   and ``tran`` files and the textures (``fetch.py``, HTTP range requests,
   cached).
2. Read buildings and roads (``citygml.py``), project them onto the map frame
   around ``origin`` (``worlds/geo.py``) and keep the objects whose centre is
   inside ``extent``.
3. **Flatten** (the simulator's vehicle dynamics are planar): each building is
   lowered by its own lowest point so it stands on z = 0 (its height above its
   base is kept); road surfaces are put on z = 0 (PLATEAU road surfaces are
   already 2D). Bridges and terrain are not converted: on a flat world an
   elevated deck would hang over the roads it should carry.
4. Triangulate (``worlds/mesh.py``), pack the facade / roof textures into
   atlases (``worlds/atlas.py``), and write one GLB per layer and tile in
   chunks (``chunk_size``; separate nodes for culling), plus the building
   footprints (from LOD1 solids) as collision polygons.

Parameters: see ``data/worlds/kamata.yaml``.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import shapely
import shapely.geometry
from shapely.ops import unary_union

from doraware.worlds.atlas import Atlas
from doraware.worlds.geo import LocalProjection
from doraware.worlds.gltf import GlbWriter, Material, Mesh, Primitive, flat_normals
from doraware.worlds.manifest import WorldLayer, WorldManifest
from doraware.worlds.mesh import map_to_godot, triangulate
from doraware.worlds.plugins.plateau.citygml import CityObject, TextureCoords, read_citygml
from doraware.worlds.plugins.plateau.fetch import RemoteZip
from doraware.worlds.registry import cache_dir

# --- materials -------------------------------------------------------------------------------
# Buildings without texture: by usage (codelists/Building_usage.xml), walls and roofs.
_USAGE_GROUP = {"411": "house", "412": "house", "413": "house", "414": "house", "415": "house",
                "401": "office", "402": "commerce", "403": "commerce", "404": "commerce",
                "421": "public", "422": "public", "431": "industry", "441": "industry", "452": "industry"}
_WALL = {"house": (0.86, 0.84, 0.80), "office": (0.76, 0.79, 0.83), "commerce": (0.82, 0.80, 0.78),
         "public": (0.84, 0.81, 0.74), "industry": (0.72, 0.74, 0.73), "other": (0.80, 0.80, 0.79)}
_ROOF = (0.47, 0.48, 0.50)
# 普通無壁舎 / 堅ろう無壁舎 (codelists/Building_class.xml): roofed structures without walls
# (canopies, arcades, carports). Only their roofs are shown and they are not walls: a car
# passes under them, and in the flat world their solid would block the road below.
WALLLESS_CLASSES = ("3003", "3004")
# Road surfaces by function (codelists/TrafficArea_function.xml, AuxiliaryTrafficArea_function.xml):
# (material, height above the ground [m], for draw order without z-fighting)
_ROAD = {"carriageway": ((0.15, 0.155, 0.17), 0.004), "sidewalk": ((0.42, 0.41, 0.39), 0.15),
         "median": ((0.25, 0.31, 0.21), 0.18), "parking": ((0.21, 0.215, 0.23), 0.006),
         "track": ((0.33, 0.30, 0.27), 0.008)}
# Raised surfaces get a kerb: vertical faces from the ground to their top (display only;
# the physics stays planar, so a car may still cross them).
_KERB = ("sidewalk", "median")


def road_surface(kind: str, function: str) -> str:
    """Display class of a transportation surface (``kind``: traffic / auxiliary / lod1)."""
    f = function.strip()
    if kind == "lod1":
        return "carriageway"
    if f.startswith("2"):                                    # 歩道部, 自転車歩行者道, 歩道, 自転車道
        return "sidewalk"
    if f in ("1080", "3000", "3010", "3020", "5000", "5010", "5020"):   # 中央帯, 島, 植栽
        return "median"
    if f in ("6000", "7000"):                                # 駐車場
        return "parking"
    if f == "1050" or f.startswith("8"):                     # 軌道敷, 軌道
        return "track"
    return "carriageway"


@dataclass
class _Params:
    citygml_url: str
    mesh_codes: List[str]
    origin: Tuple[float, float]
    extent: Optional[Tuple[float, float, float, float]]
    building_lod: int
    textures: bool
    texture_scale: float
    road_lod: int
    chunk_size: float
    attribution: List[str]
    dataset: Dict[str, Any]

    @staticmethod
    def parse(p: Dict[str, Any]) -> "_Params":
        known = {"citygml_url", "mesh_codes", "origin", "extent", "buildings", "roads", "chunk_size",
                 "attribution", "dataset"}
        unknown = set(p) - known
        if unknown:
            raise ValueError(f"plateau world: unknown parameters {sorted(unknown)}")
        for key in ("citygml_url", "mesh_codes", "origin", "attribution", "dataset"):
            if not p.get(key):
                raise ValueError(f"plateau world: {key!r} is required")
        codes = [str(c) for c in p["mesh_codes"]]
        bad = [c for c in codes if not (len(c) == 8 and c.isdigit())]
        if bad:
            raise ValueError(f"plateau world: mesh codes must be 8-digit 3rd-order mesh codes: {bad}")
        b, r = dict(p.get("buildings") or {}), dict(p.get("roads") or {})
        ext = p.get("extent")
        return _Params(str(p["citygml_url"]), codes, (float(p["origin"]["lat"]), float(p["origin"]["lon"])),
                       None if ext is None else (float(ext["xmin"]), float(ext["xmax"]), float(ext["ymin"]),
                                                 float(ext["ymax"])),
                       int(b.get("lod", 2)), bool(b.get("textures", True)), float(b.get("texture_scale", 1.0)),
                       int(r.get("lod", 2)), float(p.get("chunk_size", 200.0)), list(p["attribution"]),
                       dict(p["dataset"]))


class PlateauSource:
    def __init__(self, params: Dict[str, Any], definition: Dict[str, Any]):
        self.p = _Params.parse(params)
        self.definition = definition
        self.proj = LocalProjection(*self.p.origin)

    # ------------------------------------------------------------------ prepare
    def prepare(self, out_dir: Path, log: Callable[[str], None] = print) -> WorldManifest:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        archive = RemoteZip(self.p.citygml_url, cache_dir() / "downloads" / "plateau", log)
        names = set(archive.names())
        layers: List[WorldLayer] = []
        footprints: List[Dict[str, Any]] = []
        surfaces: List[Dict[str, Any]] = []
        lo = np.array([np.inf, np.inf])
        hi = -lo
        stats = defaultdict(int)
        for code in self.p.mesh_codes:
            bldg = f"udx/bldg/{code}_bldg_6697_op.gml"
            tran = f"udx/tran/{code}_tran_6697_op.gml"
            if bldg in names:
                t0 = time.monotonic()
                members = [bldg]
                app = f"udx/bldg/{code}_bldg_6697_appearance"
                if self.p.textures and any(n.startswith(app + "/") for n in names):
                    members.append(app)
                archive.fetch(members)
                objs, tex = read_citygml(archive.local(bldg))
                layer, fps, (a, b) = self._buildings(code, objs, tex, archive.local(bldg).parent, out_dir, stats)
                if layer is not None:
                    layers.append(layer)
                    footprints += fps
                    lo, hi = np.minimum(lo, a), np.maximum(hi, b)
                log(f"  {code} buildings: {len(fps)} footprints, {layer.triangles if layer else 0} triangles "
                    f"({time.monotonic() - t0:.1f} s)")
            else:
                log(f"  {code}: no buildings in the archive")
            if tran in names:
                t0 = time.monotonic()
                archive.fetch([tran])
                objs, _ = read_citygml(archive.local(tran))
                layer, (a, b) = self._roads(code, objs, out_dir, stats, surfaces)
                if layer is not None:
                    layers.append(layer)
                    lo, hi = np.minimum(lo, a), np.maximum(hi, b)
                log(f"  {code} roads: {layer.triangles if layer else 0} triangles ({time.monotonic() - t0:.1f} s)")
            else:
                log(f"  {code}: no roads in the archive")
        if not layers:
            raise RuntimeError(f"plateau world: nothing to convert for mesh codes {self.p.mesh_codes}")
        if archive.requests:
            log(f"  downloaded with {archive.requests} range requests")
        (out_dir / "collision.json").write_text(json.dumps({"frame": "map", "polygons": footprints},
                                                           separators=(",", ":")), encoding="utf-8")
        (out_dir / "surfaces.json").write_text(json.dumps({"frame": "map", "polygons": surfaces},
                                                          separators=(",", ":")), encoding="utf-8")
        notes = [
            "Flattened onto the ground plane: every building stands on z = 0 at its own height above its base; "
            "road surfaces are at z = 0. Terrain relief and bridges are not included.",
            f"Buildings LOD <= {self.p.building_lod}" + (" with textures" if self.p.textures else "")
            + f", roads LOD <= {self.p.road_lod}; mesh codes {', '.join(self.p.mesh_codes)}.",
        ]
        if stats["uv_clamped"]:
            notes.append(f"{stats['uv_clamped']} textured rings had coordinates outside [0, 1] (clamped).")
        if stats["wallless"]:
            notes.append(f"{stats['wallless']} structures without walls (building class 3003/3004: canopies, "
                         "arcades) are shown by their roofs only and are not collision walls.")
        if stats["no_footprint"]:
            notes.append(f"{stats['no_footprint']} buildings have no collision footprint (no downward bottom face "
                         "in LOD1 and no LOD2 ground surface); they are displayed but not walls.")
        if stats["skipped_polygons"]:
            notes.append(f"{stats['skipped_polygons']} degenerate polygons were skipped.")
        return WorldManifest(
            name=self.definition["name"], title=self.definition["title"], origin_lat=self.p.origin[0],
            origin_lon=self.p.origin[1], bounds=(float(np.floor(lo[0])), float(np.ceil(hi[0])),
                                                 float(np.floor(lo[1])), float(np.ceil(hi[1]))),
            layers=layers, collision="collision.json", surfaces="surfaces.json", flattened=True, attribution=self.p.attribution,
            sources=[{**self.p.dataset, "citygml_url": self.p.citygml_url, "mesh_codes": self.p.mesh_codes}],
            notes=notes)

    # ------------------------------------------------------------------ helpers
    def _project(self, ring: np.ndarray, base: float, flat: bool) -> np.ndarray:
        x, y = self.proj.to_map(ring[:, 0], ring[:, 1])
        z = np.zeros(len(ring)) if flat else ring[:, 2] - base
        return np.stack([x, y, z], axis=1)

    def _inside(self, xy: np.ndarray) -> bool:
        if self.p.extent is None:
            return True
        cx, cy = xy.mean(axis=0)
        xmin, xmax, ymin, ymax = self.p.extent
        return xmin <= cx <= xmax and ymin <= cy <= ymax

    def _chunk(self, xy: np.ndarray) -> Tuple[int, int]:
        c = xy.mean(axis=0) / self.p.chunk_size
        return int(np.floor(c[0])), int(np.floor(c[1]))

    # ------------------------------------------------------------------ buildings
    def _buildings(self, code: str, objs: List[CityObject], tex: Dict[str, TextureCoords], gml_dir: Path,
                   out_dir: Path, stats) -> Tuple[Optional[WorldLayer], List[Dict[str, Any]], Tuple]:
        # parts[(chunk, material key)] -> list of (vertices, triangles, uv or None)
        parts: Dict[Tuple[Tuple[int, int], Any], List] = defaultdict(list)
        images: Dict[str, Path] = {}
        textured: List[Tuple[Tuple[int, int], str, np.ndarray, np.ndarray, np.ndarray]] = []
        fps: List[Dict[str, Any]] = []
        lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
        for obj in objs:
            lod = obj.best_lod(self.p.building_lod)
            if lod is None:
                continue
            polys = obj.lods[lod]
            base = min(float(r[:, 2].min()) for p in polys for r in p.rings)
            proj = [[self._project(r, base, False) for r in p.rings] for p in polys]
            xy = np.concatenate([r[:, :2] for rings in proj for r in rings])
            if not self._inside(xy):
                continue
            lo, hi = np.minimum(lo, xy.min(axis=0)), np.maximum(hi, xy.max(axis=0))
            chunk = self._chunk(xy)
            group = _USAGE_GROUP.get(obj.usage, "other")
            wallless = obj.cls in WALLLESS_CLASSES
            if wallless:
                stats["wallless"] += 1
            for p, rings in zip(polys, proj):
                if wallless and not _is_roof(p.kind, rings[0]):
                    continue
                tri = triangulate(rings)
                if tri is None:
                    stats["skipped_polygons"] += 1
                    continue
                verts, idx = tri
                t = tex.get(p.ring_ids[0]) if self.p.textures and len(p.rings) == 1 else None
                if t is not None and len(t.uv) == len(p.rings[0]):
                    images.setdefault(t.image, gml_dir / t.image)
                    textured.append((chunk, t.image, verts, idx, t.uv))
                else:
                    roof = p.kind in ("roof", "ceiling") or (p.kind == "lod1" and _faces_up(verts))
                    parts[(chunk, "roof" if roof else group)].append((verts, idx, None))
            outline = [] if wallless else _building_footprints(obj, self)
            if not wallless and not outline:
                stats["no_footprint"] += 1       # e.g. a solid whose bottom face is mis-oriented: reported
            for k, poly in enumerate(outline):
                poly = shapely.geometry.polygon.orient(poly, 1.0)            # outer ring counter-clockwise
                fps.append({"id": obj.gml_id if k == 0 else f"{obj.gml_id}#{k}", "kind": "building",
                            "points": np.round(np.asarray(poly.exterior.coords)[:-1], 3).tolist(),
                            "holes": [np.round(np.asarray(h.coords)[:-1], 3).tolist() for h in poly.interiors]})
        atlas = None
        if textured:
            atlas = Atlas(images, scale=self.p.texture_scale)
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
                    mats[key] = w.add_material(Material("roof", (*_ROOF, 1.0), 0.8, double_sided=True))
                else:
                    mats[key] = w.add_material(Material(f"wall_{key}", (*_WALL[key], 1.0), 0.9, double_sided=True))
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

    # ------------------------------------------------------------------ roads
    def _roads(self, code: str, objs: List[CityObject], out_dir: Path, stats,
               surfaces: List[Dict[str, Any]]) -> Tuple[Optional[WorldLayer], Tuple]:
        parts: Dict[Tuple[Tuple[int, int], str], List] = defaultdict(list)
        lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
        for obj in objs:
            if obj.type != "road":
                continue
            lod = obj.best_lod(self.p.road_lod)
            if lod is None:
                continue
            for p in obj.lods[lod]:
                cls = road_surface(p.kind, p.function)
                rings = [self._project(r, 0.0, True) for r in p.rings]
                xy = rings[0][:, :2]
                if not self._inside(xy):
                    continue
                for r in rings:
                    r[:, 2] = _ROAD[cls][1]
                tri = triangulate(rings)
                if tri is None:
                    stats["skipped_polygons"] += 1
                    continue
                verts, idx = tri
                if _normal_z(verts, idx) < 0:            # face up (seen from above)
                    idx = idx[:, ::-1]
                lo, hi = np.minimum(lo, xy.min(axis=0)), np.maximum(hi, xy.max(axis=0))
                parts[(self._chunk(xy), cls)].append((verts, idx))
                if cls in _KERB:
                    for k, r in enumerate(rings):    # holes (tree pits, cut-outs): kerbs face into the hole
                        parts[(self._chunk(xy), cls)].append(_kerb(r[:, :2], _ROAD[cls][1], hole=k > 0))
                surfaces.append({"id": obj.gml_id, "class": cls,
                                 "points": np.round(rings[0][:, :2], 3).tolist(),
                                 "holes": [np.round(r[:, :2], 3).tolist() for r in rings[1:]]})
        if not parts:
            return None, (lo, hi)
        w = GlbWriter()
        mats = {cls: w.add_material(Material(f"road_{cls}", (*_ROAD[cls][0], 1.0), 0.95, double_sided=cls in _KERB))
                for cls in _ROAD}
        triangles = 0
        for chunk in sorted({c for c, _ in parts}):
            mesh = Mesh(f"roads_{code}_{chunk[0]}_{chunk[1]}")
            for cls in sorted(k for c, k in parts if c == chunk):
                pos, nrm = [], []
                for v, i in parts[(chunk, cls)]:
                    p_, n_ = flat_normals(map_to_godot(v), np.asarray(i).reshape(-1))
                    pos.append(p_)
                    nrm.append(n_)
                pos_a = np.concatenate(pos)
                triangles += len(pos_a) // 3
                mesh.primitives.append(Primitive(pos_a, np.arange(len(pos_a)), mats[cls], np.concatenate(nrm)))
            w.add_mesh(mesh)
        name = f"roads_{code}.glb"
        w.write(out_dir / name, extras={"source": "PLATEAU", "mesh_code": code})
        return WorldLayer(f"roads_{code}", "roads", name, triangles), (lo, hi)


def _kerb(ring_xy: np.ndarray, height: float, hole: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Vertical faces along a ring from z = 0 to ``height``, facing away from the
    raised surface: outwards for an outer ring, into the hole for a hole."""
    a = ring_xy
    b = np.roll(ring_xy, -1, axis=0)
    n = len(a)
    z0, z1 = np.zeros((n, 1)), np.full((n, 1), height)
    verts = np.concatenate([np.hstack([a, z0]), np.hstack([b, z0]), np.hstack([b, z1]), np.hstack([a, z1])])
    k = np.arange(n)
    quads = np.stack([k, k + n, k + 2 * n, k, k + 2 * n, k + 3 * n], axis=1).reshape(-1, 3)
    if (_signed_area(ring_xy) < 0) != hole:            # counter-clockwise outer ring faces outwards
        quads = quads[:, ::-1]
    return verts, quads


def _signed_area(p: np.ndarray) -> float:
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _normal_z(verts: np.ndarray, idx: np.ndarray) -> float:
    a, b, c = verts[idx[:, 0]], verts[idx[:, 1]], verts[idx[:, 2]]
    return float(np.sum((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])))


def _is_roof(kind: str, ring: np.ndarray) -> bool:
    """A roof-like polygon: an LOD2 roof / ceiling, or the top face of an LOD1 solid."""
    if kind in ("roof", "ceiling"):
        return True
    return kind == "lod1" and float(np.ptp(ring[:, 2])) < 1e-3 and float(ring[:, 2].max()) > 0.5


def _faces_up(verts: np.ndarray) -> bool:
    return float(np.ptp(verts[:, 2])) < 1e-3 and float(verts[:, 2].max()) > 0.5


def _building_footprints(obj: CityObject, src: PlateauSource) -> List[shapely.Polygon]:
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
            xy = [np.stack(src.proj.to_map(ring[:, 0], ring[:, 1]), axis=1) for ring in p.rings]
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
