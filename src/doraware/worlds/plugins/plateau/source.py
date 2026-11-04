"""``plateau`` world source: PLATEAU 3D city models (CityGML) -> a textured 3D world.

Pipeline (``prepare``):

1. Download the needed parts of the city's CityGML archive (``citygml_url``,
   HTTP range requests, cached; ``fetch.py``): for each 3rd-order mesh code
   (標準地域メッシュ 3次, ~1 km) the ``bldg`` and ``tran`` files with the
   building textures, and the terrain (``dem``, one file per 2nd-order mesh).
2. Project everything onto the map frame around ``origin`` (``worlds/geo.py``),
   keep the objects whose centre is inside ``extent``, and subtract the height
   datum: the terrain height at the origin (``origin_height``).
3. **Terrain** (``terrain.py``): the DEM's TIN resampled to a grid of
   ``terrain.resolution``; displayed as a mesh textured with the at-grade road
   surfaces painted onto it (``ground.paint``), and the vehicle's ground.
4. **Roads** (``elevation.py``): PLATEAU road surfaces have no heights
   (LOD1/2: z = 0 by specification), so roads at grade lie on the terrain,
   bridges (sectionType 3) span between their abutments, and urban expressways
   and viaducts are raised to *estimated* heights (``elevation`` parameters);
   roads with measured heights (LOD3 of some cities) keep them. Raised
   sidewalks and medians are draped onto the terrain with kerbs; decks get
   slabs, estimated piers and barriers (``decks.py``).
5. **Buildings** at their surveyed heights, textured (``worlds/atlas.py``); the
   footprints (LOD1 solids) with base and top heights are collision walls.
6. Write one GLB per layer (``chunk_size`` chunks: separate nodes for culling),
   ``ground.bin`` (the drivable ground for the simulator), ``collision.json``
   and ``surfaces.json``.

Parameters: see ``data/worlds/kamata.yaml`` and docs/worlds.md.
"""
from __future__ import annotations

import io
import json
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import shapely
import shapely.geometry
from shapely import STRtree
from shapely.ops import unary_union

from doraware.worlds.atlas import Atlas
from doraware.worlds.geo import LocalProjection
from doraware.worlds.gltf import GlbWriter, Material, Mesh, Primitive, flat_normals
from doraware.worlds.manifest import WorldLayer, WorldManifest
from doraware.worlds.mesh import map_to_godot, triangulate
from doraware.worlds.plugins.plateau.citygml import CityObject, TextureCoords, read_citygml
from doraware.worlds.plugins.plateau.decks import build_decks
from doraware.worlds.plugins.plateau.elevation import (BRIDGE, CLEARANCE, DRIVABLE_GRADE, EXPRESSWAY, GROUND,
                                                       MEASURED, OVERPASS, ROOM, ElevationParams, RoadHeights)
from doraware.worlds.plugins.plateau.fetch import RemoteZip
from doraware.worlds.plugins.plateau.ground import densify, drape, merge, paint, rings_out, side_faces
from doraware.worlds.plugins.plateau.terrain import HeightField, dem_file, flat_field, read_tin, terrain_field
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
# passes under them, and their solid (walls from the ground to the roof) would block the road below.
WALLLESS_CLASSES = ("3003", "3004")
# Road surfaces by function (codelists/TrafficArea_function.xml, AuxiliaryTrafficArea_function.xml):
# (colour, height of the surface above the road level [m]; only raised classes use it)
_ROAD = {"carriageway": ((0.15, 0.155, 0.17), 0.004), "sidewalk": ((0.42, 0.41, 0.39), 0.15),
         "median": ((0.25, 0.31, 0.21), 0.18), "parking": ((0.21, 0.215, 0.23), 0.006),
         "track": ((0.33, 0.30, 0.27), 0.008)}
# Raised surfaces: draped onto the terrain at their height, with a kerb (display only: the
# vehicle's ground is the road level, so a car may still cross them).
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




# The terrain texture (sRGB, unlike the linear material colours above): the ground outside the
# roads, the road classes at grade, and their painting order.
_GROUND = (0.55, 0.53, 0.48)
_PAINT = {"carriageway": (0.25, 0.255, 0.27), "parking": (0.32, 0.325, 0.34), "track": (0.44, 0.40, 0.35),
          "sidewalk": (0.63, 0.61, 0.57), "median": (0.36, 0.45, 0.30)}
_PAINT_ORDER = ("parking", "track", "carriageway", "sidewalk", "median")
_DECK_CONCRETE = (0.62, 0.62, 0.60)
_PARAPET = (0.74, 0.74, 0.72)


def mesh_code_latlon(code: str) -> Tuple[float, float, float, float]:
    """South-west and north-east corners (lat0, lon0, lat1, lon1) [deg] of a
    3rd-order mesh code (標準地域メッシュ: 40' x 1 deg, / 8 x 8, / 10 x 10)."""
    c = str(code)
    lat0 = int(c[0:2]) / 1.5 + int(c[4]) * (5.0 / 60.0) + int(c[6]) * (30.0 / 3600.0)
    lon0 = int(c[2:4]) + 100 + int(c[5]) * (7.5 / 60.0) + int(c[7]) * (45.0 / 3600.0)
    return lat0, lon0, lat0 + 30.0 / 3600.0, lon0 + 45.0 / 3600.0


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
    terrain: bool = True
    terrain_resolution: float = 4.0
    paint_resolution: float = 0.5
    elevation: ElevationParams = field(default_factory=ElevationParams)

    @staticmethod
    def parse(p: Dict[str, Any]) -> "_Params":
        known = {"citygml_url", "mesh_codes", "origin", "extent", "buildings", "roads", "chunk_size",
                 "attribution", "dataset", "terrain", "elevation"}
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
        b, r, t = dict(p.get("buildings") or {}), dict(p.get("roads") or {}), dict(p.get("terrain") or {})
        if set(t) - {"enabled", "resolution", "paint_resolution"}:
            raise ValueError(f"plateau world: unknown terrain parameters {sorted(set(t) - {'enabled', 'resolution', 'paint_resolution'})}")
        ext = p.get("extent")
        out = _Params(str(p["citygml_url"]), codes, (float(p["origin"]["lat"]), float(p["origin"]["lon"])),
                      None if ext is None else (float(ext["xmin"]), float(ext["xmax"]), float(ext["ymin"]),
                                                float(ext["ymax"])),
                      int(b.get("lod", 2)), bool(b.get("textures", True)), float(b.get("texture_scale", 1.0)),
                      int(r.get("lod", 2)), float(p.get("chunk_size", 200.0)), list(p["attribution"]),
                      dict(p["dataset"]), bool(t.get("enabled", True)), float(t.get("resolution", 4.0)),
                      float(t.get("paint_resolution", 0.5)), ElevationParams.parse(p.get("elevation")))
        if not (0.5 <= out.terrain_resolution <= 20.0):
            raise ValueError("plateau world: terrain.resolution must be in [0.5, 20] m")
        if not (0.05 <= out.paint_resolution <= 2.0):
            raise ValueError("plateau world: terrain.paint_resolution must be in [0.05, 2] m")
        return out


@dataclass
class _Road:
    """One road surface polygon (map frame) of road ``owner`` (index into the roads)."""
    owner: int
    cls: str
    poly: shapely.Polygon
    gml_id: str
    ring: Optional[np.ndarray] = None     # measured: the surface's own vertices (map x, y, z on the datum)


class PlateauSource:
    def __init__(self, params: Dict[str, Any], definition: Dict[str, Any]):
        self.p = _Params.parse(params)
        self.definition = definition
        self.proj = LocalProjection(*self.p.origin)
        self.datum = 0.0
        self.terrain_gaps = False

    # ------------------------------------------------------------------ prepare
    def prepare(self, out_dir: Path, log: Callable[[str], None] = print) -> WorldManifest:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        archive = RemoteZip(self.p.citygml_url, cache_dir() / "downloads" / "plateau", log)
        names = set(archive.names())
        stats: Dict[str, int] = defaultdict(int)
        notes: List[str] = []

        # 1. read
        buildings: List[Tuple[str, List[CityObject], Dict[str, TextureCoords], Path]] = []
        road_objs: List[CityObject] = []
        for code in self.p.mesh_codes:
            bldg = f"udx/bldg/{code}_bldg_6697_op.gml"
            tran = f"udx/tran/{code}_tran_6697_op.gml"
            if bldg in names:
                members = [bldg]
                app = f"udx/bldg/{code}_bldg_6697_appearance"
                if self.p.textures and any(n.startswith(app + "/") for n in names):
                    members.append(app)
                archive.fetch(members)
                objs, tex = read_citygml(archive.local(bldg))
                buildings.append((code, objs, tex, archive.local(bldg).parent))
            else:
                log(f"  {code}: no buildings in the archive")
            if tran in names:
                archive.fetch([tran])
                road_objs += read_citygml(archive.local(tran))[0]
            else:
                log(f"  {code}: no roads in the archive")

        # 2. road surfaces (2D), terrain and datum
        t0 = time.monotonic()
        roads, owners, raw = self._road_polygons(road_objs, stats)
        area = self._area(roads, [o for _, objs, _, _ in buildings for o in objs])
        terrain = self._terrain(archive, names, area, notes, log)
        log(f"  terrain: {terrain.z.shape[1]} x {terrain.z.shape[0]} grid at {terrain.res} m, datum "
            f"{self.datum:.2f} m T.P. ({time.monotonic() - t0:.1f} s)")

        # 3. road heights
        t0 = time.monotonic()
        measured = [None if i not in raw else np.concatenate(raw[i]) - np.array([0.0, 0.0, self.datum])
                    for i in range(len(owners))]
        heights = RoadHeights([o.function for o in owners], [o.section for o in owners],
                              [unary_union([r.poly for r in roads if r.owner == i]) for i in range(len(owners))]
                              if roads else [], terrain, self.p.elevation, ids=[o.gml_id for o in owners],
                              measured=measured)
        kinds = heights.kinds()
        for r in roads:
            if r.ring is not None:
                r.ring = r.ring - np.array([0.0, 0.0, self.datum])
        decks = build_decks([(r.owner, r.cls, r.poly) for r in roads], heights, terrain, [r.ring for r in roads])
        log(f"  roads: {len(roads)} surfaces of {len(owners)} roads, levels {heights.summary()} "
            f"({time.monotonic() - t0:.1f} s)")

        layers: List[WorldLayer] = []
        lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
        # 4. buildings
        footprints: List[Dict[str, Any]] = []
        base_offsets: List[float] = []
        for code, objs, tex, gml_dir in buildings:
            t0 = time.monotonic()
            layer, fps, (a, b) = self._buildings(code, objs, tex, gml_dir, out_dir, stats, terrain, base_offsets)
            if layer is not None:
                layers.append(layer)
                footprints += fps
                lo, hi = np.minimum(lo, a), np.maximum(hi, b)
            log(f"  {code} buildings: {len(fps)} footprints, {layer.triangles if layer else 0} triangles "
                f"({time.monotonic() - t0:.1f} s)")
        if roads:
            xy = np.concatenate([np.asarray(r.poly.exterior.coords) for r in roads])
            lo, hi = np.minimum(lo, xy.min(axis=0)), np.maximum(hi, xy.max(axis=0))
        if not np.all(np.isfinite(lo)):
            raise RuntimeError(f"plateau world: nothing to convert for mesh codes {self.p.mesh_codes}")

        # 5. terrain, roads, decks
        t0 = time.monotonic()
        at_grade = [r for r in roads if kinds[r.owner] == GROUND]
        # under estimated decks: paved (the at-grade roads of e.g. heiwajima end at the expressway's edges)
        under = [_Road(r.owner, "parking", r.poly, r.gml_id) for r in roads if kinds[r.owner] in (EXPRESSWAY, OVERPASS)]
        layers.append(self._terrain_layer(terrain, under + at_grade, out_dir))
        layer = self._road_layer(terrain, at_grade, out_dir)
        if layer is not None:
            layers.append(layer)
        layer = self._deck_layer(decks, out_dir)
        if layer is not None:
            layers.append(layer)
        log(f"  terrain, roads and decks: {sum(x.triangles for x in layers if x.kind != 'buildings')} triangles "
            f"({time.monotonic() - t0:.1f} s)")

        # 6. ground, collision, surfaces
        ground = [self._terrain_triangles(terrain)]
        for parts in decks.tops.values():
            for v, t in parts:
                ground.append(map_to_godot(v)[t])
        np.concatenate(ground).astype("<f4").tofile(out_dir / "ground.bin")
        (out_dir / "collision.json").write_text(json.dumps(
            {"frame": "map", "datum": "origin_height", "polygons": footprints, "barriers": decks.barriers},
            separators=(",", ":")), encoding="utf-8")
        surfaces = [{"id": r.gml_id, "class": r.cls,
                     "level": "unplaced" if r.owner in heights.unplaced else kinds[r.owner],
                     "points": np.round(np.asarray(r.poly.exterior.coords)[:-1], 3).tolist(),
                     "holes": [np.round(np.asarray(h.coords)[:-1], 3).tolist() for h in r.poly.interiors]}
                    for r in roads]
        (out_dir / "surfaces.json").write_text(json.dumps({"frame": "map", "polygons": surfaces},
                                                          separators=(",", ":")), encoding="utf-8")
        if archive.requests:
            log(f"  downloaded with {archive.requests} range requests")
        steep = _steep_ground(terrain, [r.poly for r in at_grade if r.cls in ("carriageway", "parking")])
        notes += self._notes(heights, decks, stats, base_offsets, steep)
        return WorldManifest(
            name=self.definition["name"], title=self.definition["title"], origin_lat=self.p.origin[0],
            origin_lon=self.p.origin[1], origin_height=round(self.datum, 3),
            bounds=(float(np.floor(lo[0])), float(np.ceil(hi[0])), float(np.floor(lo[1])), float(np.ceil(hi[1]))),
            layers=layers, collision="collision.json", surfaces="surfaces.json", ground="ground.bin",
            flattened=False, estimated_heights=bool(set(kinds) & {BRIDGE, EXPRESSWAY, OVERPASS} or heights.blended
                                   or self.terrain_gaps),
            deck_room=ROOM if decks.count else 0.0, attribution=self.p.attribution,
            sources=[{**self.p.dataset, "citygml_url": self.p.citygml_url, "mesh_codes": self.p.mesh_codes}],
            notes=notes)

    def _notes(self, heights: RoadHeights, decks, stats, base_offsets: List[float], steep) -> List[str]:
        n = heights.summary()
        e = self.p.elevation
        notes = [
            f"Buildings LOD <= {self.p.building_lod}" + (" with textures" if self.p.textures else "")
            + f", roads LOD <= {self.p.road_lod}; mesh codes {', '.join(self.p.mesh_codes)}.",
            "Heights are relative to the terrain height at the origin (origin_height, T.P.). Buildings stand at "
            "their surveyed heights.",
            "Road surfaces without measured heights (PLATEAU LOD1/2 roads are 2D) lie on the terrain; "
            f"{n.get(BRIDGE, 0)} bridge roads (sectionType 3) span between the heights of the roads at their ends "
            "(ESTIMATED: interpolated between those heights).",
        ]
        if heights.crossings():
            notes.append(f"ESTIMATED: {heights.crossings()} bridge roads cross over roads at grade and are lifted "
                         f"towards {e.crossing_clearance} m above them (4.5 m road clearance + deck), with ramps of "
                         f"{e.grade:.0%} to {e.max_grade:.0%}.")
        if n.get(MEASURED, 0):
            notes.append(f"{n[MEASURED]} roads keep their measured (LOD3) heights, all their surfaces: somewhere they "
                         f"rise more than {e.measured_deck} m above the terrain (the other measured roads are at grade).")
        if heights.unsupported:
            notes.append(f"{heights.unsupported} bridge roads (sectionType 3) reach no road at grade at their ends: "
                         "drawn on the terrain, level 'unplaced' in surfaces.json (no spawn surfaces).")
        if heights.steep:
            notes.append(f"ESTIMATED: {heights.steep} ramps are steeper than {e.grade:.0%} to clear the road they "
                         "cross.")
        if heights.junctions:
            notes.append(f"ESTIMATED: {heights.junctions} bridge / viaduct roads are less than {CLEARANCE} m above a road "
                         f"they overlap even with a {e.max_grade:.0%} ramp: they come down to its height there (a "
                         "junction, not a crossing).")
        if heights.reduced:
            notes.append(f"ESTIMATED: {heights.reduced} bridge / viaduct roads clear a road below by less than "
                         f"{e.crossing_clearance} m (ramps no steeper than {e.max_grade:.0%}).")
        if heights.blended:
            notes.append(f"ESTIMATED: {heights.blended} measured roads are blended into the terrain where they join "
                         f"roads at grade end-on (heights within 1.5 m; at most {e.max_grade:.0%}; the measured "
                         "heights and the DEM differ).")
        if decks.closed_joints:
            notes.append(f"CHECK: {decks.closed_joints:.0f} m of barriers close joints between decks and roads at grade.")
        if n.get(EXPRESSWAY, 0) or n.get(OVERPASS, 0):
            notes.append(f"ESTIMATED heights (not in the data): {n.get(EXPRESSWAY, 0)} urban expressway roads "
                         f"(function 5) at {e.expressway_height} m above the terrain, {n.get(OVERPASS, 0)} viaduct "
                         f"roads (sectionType 2) at up to {e.overpass_height} m with {e.grade:.0%} ramps to their "
                         "ends; their piers are drawn at assumed positions.")
        if decks.buried_area:
            notes.append(f"{decks.buried_area:.0f} m2 of deck surface lie more than 0.5 m below the terrain "
                         "(measured underpasses and tunnels, decks beside embankments the DEM does not show): left out.")
        if decks.steep_area:
            notes.append(f"{decks.steep_area:.0f} m2 of deck surface are steeper than {e.max_grade:.0%} (interpolated "
                         "bridge decks, measured surfaces).")
        if decks.measured_changed:
            notes.append(f"CHECK: {decks.measured_changed} measured road surfaces moved more than 1.5 m from the "
                         "data.")
        if decks.sagging:
            notes.append(f"CHECK: {decks.sagging} bridge surfaces sag below every road they join.")
        if decks.low_area:
            notes.append(f"CHECK: {decks.low_area:.0f} m2 of deck lie less than {CLEARANCE} m above a road at grade "
                         "below them.")
        if heights.rejected_joints:
            notes.append(f"{heights.rejected_joints} end-on joints of measured roads with roads at grade differ by "
                         "more than 1.5 m: not blended, a barrier stands there (a drop between levels).")
        if heights.joined:
            notes.append(f"ESTIMATED: {heights.joined} bridge roads overlap a lower road right at their end: it is "
                         "met at its height (a level junction).")
        if heights.steep_junction:
            notes.append(f"{'CHECK' if heights.steep_junction > DRIVABLE_GRADE else 'ESTIMATED'}: a junction deck "
                         f"comes down at up to {heights.steep_junction:.0%} (its abutment is that close to the road it "
                         "meets).")
        notes.append(f"Roads at grade over terrain steeper than 12 % / 25 % / 50 %: {steep[0]:.0f} / {steep[1]:.0f} / "
                     f"{steep[2]:.0f} m2 (the {self.p.terrain_resolution:g} m DEM grid smooths kerbs, retaining walls and banks into "
                     "slopes; underpasses are pits).")
        if decks.barriers:
            notes.append(f"{len(decks.barriers)} barriers along deck edges that do not continue into a road at the "
                         "same height.")
        if base_offsets:
            d = np.abs(np.asarray(base_offsets))
            notes.append(f"Building bases vs the terrain: median {np.median(d):.2f} m, 95th percentile "
                         f"{np.percentile(d, 95):.2f} m (different surveys).")
        if stats["uv_clamped"]:
            notes.append(f"{stats['uv_clamped']} textured rings had coordinates outside [0, 1] (clamped).")
        if stats["wallless"]:
            notes.append(f"{stats['wallless']} structures without walls (building class 3003/3004: canopies, "
                         "arcades) are shown by their roofs only and are not collision walls.")
        if stats["no_footprint"]:
            notes.append(f"{stats['no_footprint']} buildings have no collision footprint (no downward bottom face "
                         "in LOD1 and no LOD2 ground surface); they are displayed but not walls.")
        if stats["duplicate_surfaces"]:
            notes.append(f"{stats['duplicate_surfaces']} road surfaces listed twice in the data were read once.")
        if stats["skipped_polygons"]:
            notes.append(f"{stats['skipped_polygons']} degenerate polygons were skipped.")
        return notes

    # ------------------------------------------------------------------ terrain
    def _area(self, roads: List[_Road], buildings: List[CityObject]) -> Tuple[float, float, float, float]:
        """Map rectangle of the terrain: the mesh codes' tiles cut to ``extent``, grown
        to every road and building of the world (objects reach beyond their tile)."""
        xs, ys = [], []
        for r in roads:
            x0, y0, x1, y1 = r.poly.bounds
            xs += [x0, x1]
            ys += [y0, y1]
        for obj in buildings:
            lod = obj.best_lod(self.p.building_lod)
            if lod is None:
                continue
            v = np.concatenate([r for p in obj.lods[lod] for r in p.rings])
            xy = np.stack(self.proj.to_map(v[:, 0], v[:, 1]), axis=1)
            if self._inside(xy):
                xs += [float(xy[:, 0].min()), float(xy[:, 0].max())]
                ys += [float(xy[:, 1].min()), float(xy[:, 1].max())]
        objects = (min(xs), max(xs), min(ys), max(ys)) if xs else None
        xs, ys = [], []
        for code in self.p.mesh_codes:
            lat0, lon0, lat1, lon1 = mesh_code_latlon(code)
            x, y = self.proj.to_map(np.array([lat0, lat0, lat1, lat1]), np.array([lon0, lon1, lon0, lon1]))
            xs += list(x)
            ys += list(y)
        a = [min(xs), max(xs), min(ys), max(ys)]
        if self.p.extent is not None:
            e = self.p.extent
            a = [max(a[0], e[0]), min(a[1], e[1]), max(a[2], e[2]), min(a[3], e[3])]
        if not (a[0] < a[1] and a[2] < a[3]):
            raise ValueError(f"plateau world: the extent does not overlap the mesh codes {self.p.mesh_codes}")
        if objects is not None:
            a = [min(a[0], objects[0]), max(a[1], objects[1]), min(a[2], objects[2]), max(a[3], objects[3])]
        return a[0], a[1], a[2], a[3]

    def _terrain(self, archive: RemoteZip, names, area, notes: List[str], log) -> HeightField:
        res = self.p.terrain_resolution
        files = sorted({dem_file(c) for c in self.p.mesh_codes} & names) if self.p.terrain else []
        if not files:
            why = "disabled (terrain.enabled: false)" if not self.p.terrain else "no DEM in the archive"
            log(f"  terrain: {why}: level ground")
            notes.append(f"Terrain {why}: the ground is level (z = 0).")
            self.datum = 0.0
            return flat_field(area, res)
        tins = {}
        for f in files:
            tins.update(self._tin(archive, f, log))
        missing = [c for c in self.p.mesh_codes if len(tins.get(c, ())) == 0]
        field_ = terrain_field(np.concatenate([v for v in tins.values()] or [np.zeros((0, 3))]),
                               self.proj.to_map, area, res)
        self.datum = float(field_.sample(0.0, 0.0))
        field_.z = field_.z - self.datum
        notes.append(f"Terrain: PLATEAU DEM (TIN) of the mesh codes on a {res} m grid, "
                     f"{field_.z.min():.1f} .. {field_.z.max():.1f} m; {field_.filled:.1%} of the grid lies outside "
                     "the DEM and takes the nearest height.")
        if missing:
            self.terrain_gaps = True
            log(f"  terrain: no DEM for mesh codes {', '.join(missing)}")
            notes.append(f"ESTIMATED: no DEM for mesh codes {', '.join(missing)}: the terrain there takes the "
                         "nearest height of the neighbouring DEM.")
        return field_

    def _tin(self, archive: RemoteZip, member: str, log) -> Dict[str, np.ndarray]:
        """TIN vertices of the world's mesh codes in one DEM file. The file is read
        straight from the archive (not stored: 0.1-0.7 GB of XML each); the TIN of each
        mesh code is cached (``<archive cache>/dem_tin/<code>.npy``)."""
        codes = [c for c in self.p.mesh_codes if c[:6] == member.split("/")[-1][:6]]
        cache = archive.dir / "dem_tin"
        missing = [c for c in codes if not (cache / f"{c}.npy").is_file()]
        if missing:
            t0 = time.monotonic()
            with archive.stream(member) as f:
                tins = read_tin(f, missing)
            cache.mkdir(parents=True, exist_ok=True)
            for c, v in tins.items():
                tmp = cache / f"{c}.part.npy"
                np.save(tmp, v)
                tmp.replace(cache / f"{c}.npy")
            log(f"  terrain: {member} streamed ({time.monotonic() - t0:.1f} s), TIN of {', '.join(missing)} cached")
        return {c: np.load(cache / f"{c}.npy") for c in codes}

    def _terrain_triangles(self, terrain: HeightField) -> np.ndarray:
        ny, nx = terrain.z.shape
        v, t = terrain.mesh(slice(0, ny - 1), slice(0, nx - 1))
        return map_to_godot(v)[t]

    def _chunks(self, terrain: HeightField):
        """Cell index ranges of the terrain per chunk (``chunk_size``, aligned to the map origin)."""
        cs = self.p.chunk_size
        xmin, xmax, ymin, ymax = terrain.bounds
        for cy in range(int(np.floor(ymin / cs)), int(np.ceil(ymax / cs))):
            for cx in range(int(np.floor(xmin / cs)), int(np.ceil(xmax / cs))):
                x0, x1 = max(cx * cs, xmin), min((cx + 1) * cs, xmax)
                y0, y1 = max(cy * cs, ymin), min((cy + 1) * cs, ymax)
                if x1 - x0 < terrain.res / 2 or y1 - y0 < terrain.res / 2:
                    continue
                iy, ix = terrain.cells(x0 + 1e-6, x1 - 1e-6, y0 + 1e-6, y1 - 1e-6)
                yield (cx, cy), iy, ix

    def _terrain_layer(self, terrain: HeightField, at_grade: List[_Road], out_dir: Path) -> WorldLayer:
        by_cls: Dict[str, List[shapely.Polygon]] = defaultdict(list)
        for r in at_grade:
            by_cls[r.cls].append(r.poly)
        trees = {c: (STRtree(p), p) for c, p in by_cls.items()}
        w = GlbWriter()
        triangles = 0
        for (cx, cy), iy, ix in self._chunks(terrain):
            verts, tris = terrain.mesh(iy, ix)
            x0, x1 = float(verts[:, 0].min()), float(verts[:, 0].max())
            y0, y1 = float(verts[:, 1].min()), float(verts[:, 1].max())
            box = shapely.box(x0, y0, x1, y1)
            layers = []
            for c in _PAINT_ORDER:
                if c in trees:
                    tree, polys = trees[c]
                    layers.append((_PAINT[c], [polys[k] for k in tree.query(box)]))
            seed = zlib.crc32(f"{cx},{cy}".encode())
            img = paint(layers, _GROUND, (x0, x1, y0, y1), self.p.paint_resolution, seed=seed)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=88, optimize=True)
            mat = w.add_material(Material(f"terrain_{cx}_{cy}", (1.0, 1.0, 1.0, 1.0), 0.95, image=buf.getvalue()))
            uv = np.stack([(verts[:, 0] - x0) / (x1 - x0), (y1 - verts[:, 1]) / (y1 - y0)], axis=1)
            mesh = Mesh(f"terrain_{cx}_{cy}")
            mesh.primitives.append(Primitive(map_to_godot(verts), tris.reshape(-1), mat,
                                             map_to_godot(terrain.normals(iy, ix)), uv))
            w.add_mesh(mesh)
            triangles += len(tris)
        w.write(out_dir / "terrain.glb", extras={"source": "PLATEAU", "kind": "terrain"})
        return WorldLayer("terrain", "terrain", "terrain.glb", triangles)

    # ------------------------------------------------------------------ roads
    def _road_polygons(self, objs: List[CityObject], stats):
        """Road surface polygons inside the extent, their roads, and per road (index)
        the measured surface vertices (map x, y, T.P. z) if the data has heights (LOD3).
        A road is placed as a whole (measured or at grade, ``elevation.RoadHeights``):
        per surface, the measured heights and the DEM disagree by more than a step in
        too many places (Shinjuku: thousands of surfaces) to tell decks apart."""
        roads: List[_Road] = []
        owners: List[CityObject] = []
        raw: Dict[int, List[np.ndarray]] = {}
        for obj in objs:
            if obj.type != "road":
                continue
            lod = obj.best_lod(self.p.road_lod)
            if lod is None:
                continue
            mine, mine_raw, seen = [], [], set()
            for p in obj.lods[lod]:
                x, y = self.proj.to_map(p.rings[0][:, 0], p.rings[0][:, 1])
                ext = np.stack([x, y], axis=1)
                if not self._inside(ext):
                    continue
                key = p.rings[0].tobytes()
                if key in seen:                               # the same surface listed again (LOD3 data)
                    stats["duplicate_surfaces"] += 1
                    continue
                seen.add(key)
                holes = [np.stack(self.proj.to_map(r[:, 0], r[:, 1]), axis=1) for r in p.rings[1:]]
                poly = shapely.Polygon(ext, holes)
                if not poly.is_valid:
                    poly = shapely.make_valid(poly)
                parts = [g for g in getattr(poly, "geoms", [poly]) if isinstance(g, shapely.Polygon) and g.area > 1e-3]
                if not parts:
                    stats["skipped_polygons"] += 1
                    continue
                cls = road_surface(p.kind, p.function)
                ring = None
                if lod >= 3 and np.any(p.rings[0][:, 2] != 0.0):
                    ring = np.column_stack([ext, p.rings[0][:, 2]])
                    mine_raw.append(ring)
                mine += [(cls, shapely.geometry.polygon.orient(g, 1.0), ring) for g in parts]
            if not mine:
                continue
            owners.append(obj)
            if mine_raw:
                raw[len(owners) - 1] = mine_raw
            roads += [_Road(len(owners) - 1, cls, g, obj.gml_id, ring) for cls, g, ring in mine]
        return roads, owners, raw

    def _road_layer(self, terrain: HeightField, at_grade: List[_Road], out_dir: Path) -> Optional[WorldLayer]:
        """Raised at-grade surfaces (sidewalks, medians) draped onto the terrain, with kerbs."""
        parts: Dict[Tuple[Tuple[int, int], str], List] = defaultdict(list)
        step = terrain.res / 2.0
        for r in at_grade:
            if r.cls not in _KERB:
                continue
            h = _ROAD[r.cls][1]
            top = drape(r.poly, terrain, offset=h)
            if top is None:
                continue
            chunk = self._chunk(np.asarray(r.poly.exterior.coords))
            parts[(chunk, r.cls)].append(top)
            for ring in rings_out(r.poly):
                pts = densify(ring, step, closed=True)
                g = terrain.sample(pts[:, 0], pts[:, 1])
                parts[(chunk, r.cls)].append(side_faces(pts, g - 0.05, g + h, closed=True, facing_right=True))
        if not parts:
            return None
        return self._write_parts(out_dir, "roads", "roads",
                                 {k: v for k, v in parts.items()},
                                 {c: Material(f"road_{c}", (*_ROAD[c][0], 1.0), 0.95, double_sided=True)
                                  for c in _KERB})

    def _deck_layer(self, decks, out_dir: Path) -> Optional[WorldLayer]:
        parts: Dict[Tuple[Tuple[int, int], str], List] = defaultdict(list)
        for cls, tops in decks.tops.items():
            parts[((0, 0), cls)] += tops
        parts[((0, 0), "concrete")] += decks.concrete
        parts[((0, 0), "parapet")] += decks.parapets
        if not decks.tops:
            return None
        mats = {c: Material(f"deck_{c}", (*_ROAD[c][0], 1.0), 0.95) for c in _ROAD}
        mats["concrete"] = Material("deck_concrete", (*_DECK_CONCRETE, 1.0), 0.9)
        mats["parapet"] = Material("deck_parapet", (*_PARAPET, 1.0), 0.85, double_sided=True)
        return self._write_parts(out_dir, "decks", "bridges", parts, mats)

    def _write_parts(self, out_dir: Path, name: str, kind: str, parts, materials: Dict[str, Material]) -> WorldLayer:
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

    # ------------------------------------------------------------------ helpers
    def _project(self, ring: np.ndarray) -> np.ndarray:
        x, y = self.proj.to_map(ring[:, 0], ring[:, 1])
        return np.stack([x, y, ring[:, 2] - self.datum], axis=1)

    def _inside(self, xy: np.ndarray) -> bool:
        if self.p.extent is None:
            return True
        cx, cy = xy.mean(axis=0)
        xmin, xmax, ymin, ymax = self.p.extent
        return xmin <= cx <= xmax and ymin <= cy <= ymax

    def _chunk(self, xy: np.ndarray) -> Tuple[int, int]:
        c = xy[:, :2].mean(axis=0) / self.p.chunk_size
        return int(np.floor(c[0])), int(np.floor(c[1]))

    # ------------------------------------------------------------------ buildings
    def _buildings(self, code: str, objs: List[CityObject], tex: Dict[str, TextureCoords], gml_dir: Path,
                   out_dir: Path, stats, terrain: HeightField,
                   base_offsets: List[float]) -> Tuple[Optional[WorldLayer], List[Dict[str, Any]], Tuple]:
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
            proj = [[self._project(r) for r in p.rings] for p in polys]
            allv = np.concatenate([r for rings in proj for r in rings])
            xy = allv[:, :2]
            if not self._inside(xy):
                continue
            base, top = float(allv[:, 2].min()), float(allv[:, 2].max())
            lo, hi = np.minimum(lo, xy.min(axis=0)), np.maximum(hi, xy.max(axis=0))
            chunk = self._chunk(xy)
            group = _USAGE_GROUP.get(obj.usage, "other")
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
                t = tex.get(p.ring_ids[0]) if self.p.textures and len(p.rings) == 1 else None
                if t is not None and len(t.uv) == len(p.rings[0]):
                    images.setdefault(t.image, gml_dir / t.image)
                    textured.append((chunk, t.image, verts, idx, t.uv))
                else:
                    roof = p.kind in ("roof", "ceiling") or (p.kind == "lod1" and _faces_up(verts, base))
                    parts[(chunk, "roof" if roof else group)].append((verts, idx, None))
            outline = [] if wallless else _building_footprints(obj, self)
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


def _steep_ground(terrain: HeightField, polys: List[shapely.Polygon]) -> Tuple[float, float, float]:
    """Area [m2] (2 m lattice) of the given surfaces over terrain steeper than 12 / 25 / 50 %."""
    counts = np.zeros(3)
    for poly in polys:
        x0, y0, x1, y1 = poly.bounds
        gx, gy = np.meshgrid(np.arange(np.floor(x0) + 1.0, x1, 2.0), np.arange(np.floor(y0) + 1.0, y1, 2.0))
        p = np.stack([gx.ravel(), gy.ravel()], axis=1)
        p = p[shapely.contains_xy(poly, p[:, 0], p[:, 1])]
        if not len(p):
            continue
        dx = terrain.sample(p[:, 0] + 0.5, p[:, 1]) - terrain.sample(p[:, 0] - 0.5, p[:, 1])
        dy = terrain.sample(p[:, 0], p[:, 1] + 0.5) - terrain.sample(p[:, 0], p[:, 1] - 0.5)
        grade = np.hypot(dx, dy)
        counts += [np.sum(grade > 0.12), np.sum(grade > 0.25), np.sum(grade > 0.50)]
    return tuple(float(c) * 4.0 for c in counts)


def _is_roof(kind: str, ring: np.ndarray, base: float) -> bool:
    """A roof-like polygon: an LOD2 roof / ceiling, or the top face of an LOD1 solid
    (horizontal, above the building's base)."""
    if kind in ("roof", "ceiling"):
        return True
    return kind == "lod1" and _faces_up(ring, base)


def _faces_up(verts: np.ndarray, base: float) -> bool:
    return float(np.ptp(verts[:, 2])) < 1e-3 and float(verts[:, 2].max()) - base > 0.5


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
