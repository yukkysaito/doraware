"""``plateau`` world source: PLATEAU 3D city models (CityGML) -> a textured 3D world.

Pipeline (``prepare``):

1. Download the needed parts of the city's CityGML archive (``citygml_url``,
   HTTP range requests, cached; ``fetch.py``): for each 3rd-order mesh code
   (標準地域メッシュ 3次, ~1 km) the ``bldg`` and ``tran`` files with the
   building textures, and the terrain (``dem``, one file per 2nd-order mesh).
2. Project everything onto the map frame around ``origin`` (``worlds/geo.py``,
   ``params.MapFrame``), keep the objects whose centre is inside ``extent``, and
   subtract the height datum: the terrain height at the origin (``origin_height``).
   Road surfaces: ``roads.py``.
3. **Terrain** (``terrain.py``): the DEM's TIN resampled to a grid of
   ``terrain.resolution``; under the roads it is conditioned (``conditioning.py``:
   measured surfaces at grade burnt in, tunnels carved, the rest smoothed, lowered
   under bridges: estimates, noted); displayed as a mesh textured with the at-grade
   road surfaces painted onto it (``ground.paint``, ``layers.py``), and the vehicle's
   ground.
4. **Roads** (``elevation.py``): PLATEAU road surfaces have no heights
   (LOD1/2: z = 0 by specification), so roads at grade lie on the terrain,
   bridges (sectionType 3) span between their abutments, and urban expressways
   and viaducts are raised to *estimated* heights (``elevation`` parameters);
   roads with measured heights (LOD3 of some cities) keep them. Raised
   sidewalks and medians are draped onto the terrain with kerbs; decks get
   slabs, estimated piers and barriers (``decks.py``).
5. **Buildings** at their surveyed heights, textured (``worlds/atlas.py``); the
   footprints (LOD1 solids) with base and top heights are collision walls
   (``buildings.py``).
6. Write one GLB per layer (``chunk_size`` chunks: separate nodes for culling;
   colours: ``style.py``), ``ground.bin`` (the drivable ground for the simulator),
   ``collision.json`` and ``surfaces.json``; the manifest's notes (``notes.py``).

Parameters: ``params.py``; see ``data/worlds/kamata.yaml`` and docs/worlds.md.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import shapely
from shapely.ops import unary_union

from doraware.worlds.geo import LocalProjection
from doraware.worlds.manifest import WorldLayer, WorldManifest
from doraware.worlds.mesh import map_to_godot
from doraware.worlds.plugins.plateau import conditioning
from doraware.worlds.plugins.plateau.buildings import building_layer
from doraware.worlds.plugins.plateau.citygml import CityObject, TextureCoords, read_citygml
from doraware.worlds.plugins.plateau.decks import build_decks
from doraware.worlds.plugins.plateau.elevation import BRIDGE, EXPRESSWAY, GROUND, OVERPASS, ROOM, RoadHeights
from doraware.worlds.plugins.plateau.fetch import RemoteZip
from doraware.worlds.plugins.plateau.layers import (deck_layer, resting_area, road_layer, terrain_layer,
                                                    terrain_triangles)
from doraware.worlds.plugins.plateau.notes import steep_ground, world_notes
from doraware.worlds.plugins.plateau.params import MapFrame, PlateauParams, mesh_code_latlon
from doraware.worlds.plugins.plateau.roads import RoadSurface, road_polygons
from doraware.worlds.plugins.plateau.style import road_surface  # noqa: F401  (part of this module's interface)
from doraware.worlds.plugins.plateau.terrain import HeightField, dem_file, flat_field, read_tin, terrain_field
from doraware.worlds.registry import cache_dir


class PlateauSource:
    def __init__(self, params: Dict[str, Any], definition: Dict[str, Any]):
        self.p = PlateauParams.parse(params)
        self.definition = definition
        self.frame = MapFrame(LocalProjection(*self.p.origin), self.p.extent, self.p.chunk_size)
        self.level_ground = False        # no DEM: level ground, not conditioned (set by _terrain)
        self.terrain_estimated = False   # the terrain has estimated parts (gaps, smoothing, carving)

    # ------------------------------------------------------------------ prepare
    def prepare(self, out_dir: Path, log: Callable[[str], None] = print) -> WorldManifest:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        archive = RemoteZip(self.p.citygml_url, cache_dir() / "downloads" / "plateau", log)
        names = set(archive.names())
        stats: Dict[str, int] = defaultdict(int)
        notes: List[str] = []
        frame = self.frame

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
        roads, owners, raw = road_polygons(road_objs, frame, self.p.road_lod, stats)
        area = self._area(roads, [o for _, objs, _, _ in buildings for o in objs])
        terrain = self._terrain(archive, names, area, notes, log)
        measured_decks, estimated = conditioning.condition_terrain(
            terrain, roads, owners, raw, notes, datum=frame.datum, elevation=self.p.elevation,
            smoothing=self.p.road_smoothing, level=self.level_ground)
        self.terrain_estimated |= estimated
        log(f"  terrain: {terrain.z.shape[1]} x {terrain.z.shape[0]} grid at {terrain.res} m, datum "
            f"{frame.datum:.2f} m T.P. ({time.monotonic() - t0:.1f} s)")

        # 3. road heights
        t0 = time.monotonic()
        measured = [None if i not in raw else np.concatenate(raw[i]) - np.array([0.0, 0.0, frame.datum])
                    for i in range(len(owners))]
        heights = RoadHeights([o.function for o in owners], [o.section for o in owners],
                              [unary_union([r.poly for r in roads if r.owner == i]) for i in range(len(owners))]
                              if roads else [], terrain, self.p.elevation, ids=[o.gml_id for o in owners],
                              measured=measured, decks=[i in measured_decks for i in range(len(owners))])
        kinds = heights.kinds()
        for r in roads:
            if r.ring is not None:
                r.ring = r.ring - np.array([0.0, 0.0, frame.datum])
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
            layer, fps, (a, b) = building_layer(code, objs, tex, gml_dir, out_dir, stats, terrain, base_offsets,
                                                frame, lod=self.p.building_lod, textures=self.p.textures,
                                                texture_scale=self.p.texture_scale)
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
        under = [RoadSurface(r.owner, "parking", r.poly, r.gml_id) for r in roads
                 if kinds[r.owner] in (EXPRESSWAY, OVERPASS)]
        hole, deck_z = resting_area(decks.resting)
        layers.append(terrain_layer(terrain, under + at_grade, out_dir, chunk_size=self.p.chunk_size,
                                    paint_resolution=self.p.paint_resolution, hole=hole, deck_z=deck_z))
        layer = road_layer(terrain, at_grade, out_dir, frame)
        if layer is not None:
            layers.append(layer)
        layer = deck_layer(decks, out_dir)
        if layer is not None:
            layers.append(layer)
        log(f"  terrain, roads and decks: {sum(x.triangles for x in layers if x.kind != 'buildings')} triangles "
            f"({time.monotonic() - t0:.1f} s)")

        # 6. ground, collision, surfaces
        ground = [terrain_triangles(terrain, hole)]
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
        traffic = self._lane_graph(roads, heights, kinds, terrain, out_dir, notes, log, footprints)
        if archive.requests:
            log(f"  downloaded with {archive.requests} range requests")
        steep = steep_ground(terrain, [r.poly for r in at_grade if r.cls in ("carriageway", "parking")])
        notes += world_notes(self.p, heights, decks, stats, base_offsets, steep, self.level_ground)
        return WorldManifest(
            name=self.definition["name"], title=self.definition["title"], origin_lat=self.p.origin[0],
            origin_lon=self.p.origin[1], origin_height=round(frame.datum, 3),
            bounds=(float(np.floor(lo[0])), float(np.ceil(hi[0])), float(np.floor(lo[1])), float(np.ceil(hi[1]))),
            layers=layers, collision="collision.json", surfaces="surfaces.json", ground="ground.bin", traffic=traffic,
            flattened=False, estimated_heights=bool(set(kinds) & {BRIDGE, EXPRESSWAY, OVERPASS} or heights.blended
                                   or self.terrain_estimated),
            deck_room=ROOM if decks.count else 0.0, attribution=self.p.attribution,
            sources=[{**self.p.dataset, "citygml_url": self.p.citygml_url, "mesh_codes": self.p.mesh_codes}],
            notes=notes)

    # ------------------------------------------------------------------ traffic
    def _lane_graph(self, roads: List[RoadSurface], heights: RoadHeights, kinds: List[str], terrain, out_dir: Path,
                    notes: List[str], log, footprints: List[Dict[str, Any]]) -> str:
        """``traffic.json``: a lane graph estimated from the at-grade and bridge carriageways
        (``lanes.py``), its points at the road's height; "" if none comes out."""
        from doraware.worlds.plugins.plateau.lanes import lane_graph
        drive = [r for r in roads if r.cls == "carriageway" and r.owner not in heights.unplaced
                 and kinds[r.owner] in (GROUND, BRIDGE)]
        if not drive:
            return ""
        t0 = time.monotonic()
        tree = shapely.STRtree([r.poly for r in drive])

        def height(x: float, y: float) -> float:
            pt = shapely.Point(x, y)
            k = tree.nearest(pt)                          # the surface it is on (or the nearest)
            if k is None or drive[int(k)].poly.distance(pt) > 3.0:
                return float(terrain.sample(x, y))
            return float(heights.z(drive[int(k)].owner, np.array([[x, y]]))[0])
        walls = [shapely.Polygon(p["points"]) for p in footprints if p.get("kind") == "building" and len(p["points"]) >= 3]
        graph, stats = lane_graph([r.poly for r in drive], height, log=log, buildings=walls)
        if not stats.get("lanes"):
            return ""
        (out_dir / "traffic.json").write_text(json.dumps(graph, separators=(",", ":")), encoding="utf-8")
        log(f"  traffic: {stats['roads']} roads, {stats['lanes']} lanes ({stats['km']} km), {stats['connectors']} "
            f"connectors, {stats['stop_signs']} stop signs, {stats['steep_roads']} steep roads left out "
            f"({time.monotonic() - t0:.1f} s)")
        notes.append(f"ESTIMATED: the traffic's lane graph is derived from the carriageway areas ({stats['roads']} roads, "
                     f"{stats['km']} km of lanes; at-grade and bridge roads of 5 m or more): lane counts from the width, "
                     "priority roads and stop signs from the widths, no signals, one-way streets or turn rules "
                     "(not in the data)")
        if stats["close_junctions"]:              # (a known limit of the estimate, docs/worlds.md: not a converter check)
            notes.append(f"ESTIMATED: {stats['close_junctions']} junctions of the lane graph keep lanes of different "
                         "roads closer than a vehicle's width (vehicles may touch there)")
        return "traffic.json"

    # ------------------------------------------------------------------ terrain
    def _area(self, roads: List[RoadSurface], buildings: List[CityObject]) -> Tuple[float, float, float, float]:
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
            xy = np.stack(self.frame.proj.to_map(v[:, 0], v[:, 1]), axis=1)
            if self.frame.inside(xy):
                xs += [float(xy[:, 0].min()), float(xy[:, 0].max())]
                ys += [float(xy[:, 1].min()), float(xy[:, 1].max())]
        objects = (min(xs), max(xs), min(ys), max(ys)) if xs else None
        xs, ys = [], []
        for code in self.p.mesh_codes:
            lat0, lon0, lat1, lon1 = mesh_code_latlon(code)
            x, y = self.frame.proj.to_map(np.array([lat0, lat0, lat1, lat1]), np.array([lon0, lon1, lon0, lon1]))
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
        """The terrain grid over ``area`` from the DEM (level ground without one) and the
        height datum (``frame.datum``: the DEM at the origin), subtracted from it."""
        res = self.p.terrain_resolution
        files = sorted({dem_file(c) for c in self.p.mesh_codes} & names) if self.p.terrain else []
        self.level_ground = not files                     # (then nothing conditions it: it stays level)
        if not files:
            why = "disabled (terrain.enabled: false)" if not self.p.terrain else "no DEM in the archive"
            log(f"  terrain: {why}: level ground")
            notes.append(f"Terrain {why}: the ground is level (z = 0).")
            self.frame.datum = 0.0
            return flat_field(area, res)
        tins = {}
        for f in files:
            tins.update(self._tin(archive, f, log))
        missing = [c for c in self.p.mesh_codes if len(tins.get(c, ())) == 0]
        field_ = terrain_field(np.concatenate([v for v in tins.values()] or [np.zeros((0, 3))]),
                               self.frame.proj.to_map, area, res)
        self.frame.datum = float(field_.sample(0.0, 0.0))
        field_.z = field_.z - self.frame.datum
        notes.append(f"Terrain: PLATEAU DEM (TIN) of the mesh codes on a {res} m grid, "
                     f"{field_.z.min():.1f} .. {field_.z.max():.1f} m; {field_.filled:.1%} of the grid lies outside "
                     "the DEM and takes the nearest height.")
        if missing:
            self.terrain_estimated = True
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
