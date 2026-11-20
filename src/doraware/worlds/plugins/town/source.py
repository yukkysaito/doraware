"""World source ``town``: a procedurally generated, original city (no external data).

    title: doraware Town
    source: town
    town: {seed: 1, drive_side: left, attribution: [...]}     # worlds/plugins/town/params.py

``prepare`` builds, deterministically from the parameters:

1. the road network (``network.py``): lanes, junction connectors, crosswalks,
   signal plans, conflicts;
2. the land use (``layout.py``): carriageway, sidewalks, blocks, walkways;
3. markings, buildings and street furniture (``markings.py``, ``buildings.py``,
   ``furniture.py``);

and writes the layers (roads with markings and sidewalks, the ground of the
blocks, buildings), ``collision.json`` (buildings, tree trunks, poles),
``surfaces.json``, ``traffic.json`` (the lane graph, signals and walkways the
simulator's traffic runs on) and ``furniture.json`` (instanced by the GUI).
The ground is level (z = 0); sidewalks and blocks are raised 15 cm for display only,
like the kerbs of every world (the vehicle's ground is the road level).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import shapely
from shapely.ops import unary_union

from doraware.worlds.gltf import Material
from doraware.worlds.manifest import WorldManifest
from doraware.worlds.plugins.town.buildings import (DETAILS, alleys, REAR, ROOFS, STYLES, WINDOWS, building_meshes, facade_material,
                                                    plan_buildings)
from doraware.worlds.plugins.town.furniture import furniture_footprints, furniture_meshes, park_paths, plan_furniture
from doraware.worlds.plugins.town.layout import KERB_HEIGHT, KERB_STONE, build_layout
from doraware.worlds.plugins.town.markings import markings
from doraware.worlds.plugins.town.meshkit import Builder, polygons, ring_points
from doraware.worlds.plugins.town.network import ARMS, CROSSWALK, build_network, to_json
from doraware.worlds.plugins.town.outskirts import outskirts
from doraware.worlds.plugins.town.params import TownParams

MARK_Z = 0.012            # [m] markings above the road surface
TACTILE = 0.6             # [m] depth of the tactile paving strip at a crosswalk

# linear colours (glTF base colour factors); the GUI adds texture and wear by material name
MATERIALS = {
    "road_carriageway": Material("road_carriageway", (0.055, 0.058, 0.064, 1.0), 0.85),
    "road_parking": Material("road_parking", (0.075, 0.078, 0.084, 1.0), 0.85),
    "road_sidewalk": Material("road_sidewalk", (0.36, 0.33, 0.30, 1.0), 0.9),
    "kerb": Material("kerb", (0.50, 0.50, 0.48, 1.0), 0.85),
    "tactile": Material("tactile", (0.80, 0.58, 0.04, 1.0), 0.7),
    "marking_white": Material("marking_white", (0.80, 0.80, 0.78, 1.0), 0.6),
    "marking_yellow": Material("marking_yellow", (0.80, 0.50, 0.04, 1.0), 0.6),
    "marking_blue": Material("marking_blue", (0.05, 0.25, 0.65, 1.0), 0.6),
    "fence": Material("fence", (0.78, 0.79, 0.77, 1.0), 0.5),
    "shelter_frame": Material("shelter_frame", (0.22, 0.23, 0.25, 1.0), 0.45),
    "shelter_panel": Material("shelter_panel", (0.30, 0.38, 0.42, 1.0), 0.15),
    "sign_busstop": Material("sign_busstop", (0.85, 0.85, 0.80, 1.0), 0.5),
    "sign_timetable": Material("sign_timetable", (0.80, 0.82, 0.78, 1.0), 0.5),
    "bench_wood": Material("bench_wood", (0.36, 0.22, 0.12, 1.0), 0.8),
    "bench_frame": Material("bench_frame", (0.12, 0.12, 0.13, 1.0), 0.5),
    "bin": Material("bin", (0.10, 0.28, 0.18, 1.0), 0.6),
    "ground_paving": Material("ground_paving", (0.30, 0.29, 0.27, 1.0), 0.9),
    "ground_grass": Material("ground_grass", (0.10, 0.20, 0.05, 1.0), 0.95),
    "ground_garden": Material("ground_garden", (0.14, 0.20, 0.08, 1.0), 0.95),
    "ground_path": Material("ground_path", (0.36, 0.32, 0.26, 1.0), 0.95),     # a park's gravel paths
    "ground_hedge": Material("ground_hedge", (0.06, 0.16, 0.04, 1.0), 0.95),
    "ground_hill": Material("ground_hill", (0.07, 0.13, 0.05, 1.0), 0.95),     # the distant hills (outskirts.py)
    **{f"wall_{k}": Material(f"wall_{k}", (*v, 1.0), 0.85) for k, v in STYLES.items()},
    "block_wall": Material("block_wall", (0.50, 0.49, 0.46, 1.0), 0.9),
    "road_surface_wear": Material("road_surface_wear", (0.05, 0.05, 0.055, 1.0), 0.8),
    "roof_gutter": Material("roof_gutter", (0.55, 0.52, 0.46, 1.0), 0.6),
    "solar_panel": Material("solar_panel", (0.05, 0.07, 0.14, 1.0), 0.25),
    **{facade_material(k, w) + r: Material(facade_material(k, w) + r, (*v, 1.0), 0.85) for k, v in STYLES.items()
       for w in range(WINDOWS) for r in ("", REAR)},
    **{f"roof_{k}": Material(f"roof_{k}", (*v, 1.0), 0.9) for k, v in ROOFS.items()},
    **{k: Material(k, (*v, 1.0), 0.6 if k.startswith("sign") else 0.85) for k, v in DETAILS.items()},
}


COURT_EDGE = 3.0      # [m] a courtyard's lawn keeps this far from the buildings round it
COURT_TREES = 8.0     # [m] trees in a courtyard about this far apart


WEAR = (0.8, 0.6, 0.006)  # [m] wheel paths: each from its lane's centre line, their width, height over the road


def wheel_paths(net, mesh: Builder) -> None:
    """The darker wheel paths of the road lanes (two strips each, under the markings; their UV
    v across from 0 to 1, u along in metres: the GUI fades their edges and varies them along)."""
    for ln in net.lanes:
        if ln.kind != "road" or len(ln.points) < 2:
            continue
        pts = np.asarray(ln.points, float)
        d = np.gradient(pts, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        nl = np.column_stack([-d[:, 1], d[:, 0]])
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        n = len(pts)
        for off in (-WEAR[0], WEAR[0]):
            right = pts + nl * (off - WEAR[1] / 2)
            left = pts + nl * (off + WEAR[1] / 2)
            pos = np.vstack([np.column_stack([right, np.full(n, WEAR[2])]), np.column_stack([left, np.full(n, WEAR[2])])])
            tris = []
            for i in range(n - 1):                       # right i, right i+1, left i+1 / left i (ccw from above)
                tris += [[i, i + 1, n + i + 1], [i, n + i + 1, n + i]]
            uv = np.vstack([np.column_stack([along, np.zeros(n)]), np.column_stack([along, np.ones(n)])])
            mesh.add("road_surface_wear", pos, np.array(tris), np.tile([0.0, 0.0, 1.0], (2 * n, 1)), uv)


GARDEN = (4.0, 0.55, 3.5)   # [m] garden trees of the residential blocks: grid, share of its points, clear of the street


def garden_trees(blocks, buildings, seed: int):
    """Small trees in the houses' gardens (pine or cherry, about two thirds of a street tree):
    behind the front walls (GARDEN[2] in from the lot's edge), clear of the houses and the
    alleys (their own random stream). Returns [x, y, kind, scale, yaw, 1] (on a lawn)."""
    rng = random.Random(seed * 52529)
    out = []
    for b in blocks:
        if b.kind != "residential":
            continue
        houses = unary_union([bd.footprint for bd in buildings if bd.kind == b.kind and bd.footprint.intersects(b.lot)])
        ground = b.lot.buffer(-GARDEN[2], join_style="mitre").difference(houses.buffer(1.3)).difference(
            unary_union(alleys([b], buildings)).buffer(0.8))
        x0, y0, x1, y1 = b.lot.bounds
        for gx in range(int((x1 - x0) // GARDEN[0])):
            for gy in range(int((y1 - y0) // GARDEN[0])):
                x = x0 + (gx + 0.5 + rng.uniform(-0.3, 0.3)) * GARDEN[0]
                y = y0 + (gy + 0.5 + rng.uniform(-0.3, 0.3)) * GARDEN[0]
                if rng.random() < GARDEN[1] and ground.contains(shapely.Point(x, y)):
                    out.append([round(x, 3), round(y, 3), rng.choice(["pine", "cherry"]),
                                round(rng.uniform(0.55, 0.8), 3), round(rng.uniform(0.0, 6.28), 3), 1])
    return out


def courtyards(blocks, buildings, seed: int):
    """The open ground of the urban blocks (courtyards, the lot left behind and between the
    buildings, COURT_EDGE in from the lot's edge): a lawn and a few trees on each (their own
    random stream: the rest of the town is as before).
    Returns the lawns and the trees ([x, y, kind, scale, yaw, 1]: on a lawn, no tree pit)."""
    rng = random.Random(seed * 66617)
    lawns, trees = [], []
    for b in blocks:
        if b.kind not in ("mixed", "outer", "downtown"):
            continue
        built = unary_union([g for bd in buildings if bd.footprint.intersects(b.lot)
                             for g in [bd.footprint] + ([bd.podium[0]] if bd.podium else [])])
        open_ground = b.lot.buffer(-COURT_EDGE, join_style="mitre").difference(
            built.buffer(COURT_EDGE, join_style="mitre"))
        for court in polygons(open_ground):
            if court.area < 150.0:
                continue
            lawn = court.buffer(-0.5, join_style="mitre")
            if lawn.is_empty:
                continue
            lawns.append(lawn)
            x0, y0, x1, y1 = lawn.bounds
            inner = lawn.buffer(-2.5)
            for gx in range(int((x1 - x0) // COURT_TREES)):
                for gy in range(int((y1 - y0) // COURT_TREES)):
                    x = x0 + (gx + 0.5 + rng.uniform(-0.25, 0.25)) * COURT_TREES
                    y = y0 + (gy + 0.5 + rng.uniform(-0.25, 0.25)) * COURT_TREES
                    if rng.random() < 0.6 and inner.contains(shapely.Point(x, y)):
                        trees.append([round(x, 3), round(y, 3), rng.choice(["zelkova", "ginkgo", "cherry"]),
                                      round(rng.uniform(0.8, 1.1), 3), round(rng.uniform(0.0, 6.28), 3), 1])
    return lawns, trees


def walkway_doors(doors) -> list:
    """The buildings' doors for the pedestrians (``traffic.json`` walkways ``doors``): [x, y, ox, oy],
    the door on its wall and (ox, oy) the way it faces (out to the street)."""
    return [[round(float(x), 3), round(float(y), 3), round(float(uy), 4), round(float(-ux), 4)]
            for x, y, ux, uy, _ in doors]


def bus_stop_lanes(net, bus_stops) -> dict:
    """Each bus stop on the road lane nearest it (the kerb-side lane of that side): lane id ->
    the arc lengths of its stops."""
    roads = [ln for ln in net.lanes if ln.kind == "road" and ln.index >= 0]
    lines = [shapely.LineString(ln.points) for ln in roads]
    out: dict = {}
    for x, y, *_ in bus_stops:
        p = shapely.Point(x, y)
        k = min(range(len(roads)), key=lambda i: lines[i].distance(p))
        out.setdefault(roads[k].id, []).append(lines[k].project(p))
    return out


class TownSource:
    def __init__(self, params: Dict[str, Any], definition: Dict[str, Any]):
        self.params = TownParams.parse(params)
        self.definition = definition

    def prepare(self, out_dir: Path, log: Callable[[str], None] = print) -> WorldManifest:
        p = self.params
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        net = build_network(p)
        layout = build_layout(net)
        log(f"  network: {len(net.junctions)} junctions, {len(net.lanes)} lanes and connectors, "
            f"{len(net.crosswalks)} crosswalks, {len(net.signals)} signal groups")
        parking = [b.lot for b in layout.blocks if b.kind == "parking"]
        lot = parking[0] if parking else None
        roads = Builder()
        carriageway = unary_union([layout.carriageway, layout.driveways])
        roads.flat("road_carriageway", carriageway, 0.0)
        if lot is not None:                               # (not under the driveway: one surface each)
            roads.flat("road_parking", lot.difference(carriageway), 0.0)
        drivable = unary_union([layout.carriageway, layout.driveways] + parking)
        paint = markings(net, lot)
        wheel_paths(net, roads)
        roads.flat("marking_white", paint["white"].intersection(drivable), MARK_Z)
        roads.flat("marking_yellow", paint["yellow"].intersection(drivable), MARK_Z)
        roads.flat("marking_blue", paint["blue"].intersection(drivable), MARK_Z)
        kerb_strip = layout.sidewalks.intersection(layout.carriageway.buffer(KERB_STONE))
        tactile = self._tactile(net).intersection(layout.sidewalks).difference(kerb_strip)
        roads.flat("road_sidewalk", layout.sidewalks.difference(kerb_strip).difference(tactile), KERB_HEIGHT)
        roads.flat("kerb", kerb_strip, KERB_HEIGHT)
        roads.flat("tactile", tactile, KERB_HEIGHT + 0.004)
        for ring in ring_points([shapely.geometry.polygon.orient(g, 1.0) for g in polygons(layout.sidewalks)]):
            roads.wall("kerb", ring, 0.0, KERB_HEIGHT, True)
        for island in layout.islands:                     # roundabouts: a kerbed island of grass
            for ring in ring_points([shapely.geometry.polygon.orient(island, 1.0)]):
                roads.wall("kerb", ring, 0.0, KERB_HEIGHT, True)
        ground = Builder()
        for b in layout.blocks:
            if b.kind == "parking":
                continue
            mat = {"park": "ground_grass", "residential": "ground_garden"}.get(b.kind, "ground_paving")
            ground.flat(mat, b.lot, KERB_HEIGHT)
        for island in layout.islands:
            ground.flat("ground_grass", island, KERB_HEIGHT)
        for b in layout.blocks:
            if b.kind == "park":
                ground.flat("ground_path", park_paths(b.lot), KERB_HEIGHT + 0.02)
        buildings = plan_buildings(layout.blocks, p.seed)
        bmesh = Builder()
        bicycles, aircons, facades, doors, house_walls = building_meshes(buildings, bmesh, p.seed)
        furniture = plan_furniture(net, layout, p.seed)
        furniture["bicycles"] = bicycles          # parked in front of buildings (drawn by the GUI)
        furniture["aircons"] = aircons            # on the buildings' walls (drawn by the GUI)
        furniture["facades"] = facades            # rows of window bays: trims by the GUI
        furniture["doors"] = doors                # entrances and house doors (drawn by the GUI)
        furniture["house_walls"] = house_walls    # block walls in front of the houses (collision)
        for g in alleys(layout.blocks, buildings):
            ground.flat("ground_paving", g, KERB_HEIGHT + 0.02)
        lawns, court_trees = courtyards(layout.blocks, buildings, p.seed)
        court_trees += garden_trees(layout.blocks, buildings, p.seed)
        for g in lawns:
            ground.flat("ground_grass", g, KERB_HEIGHT + 0.02)
        furniture["trees"] += court_trees
        furniture_meshes(furniture, roads)
        log(f"  {len(buildings)} buildings, {len(furniture['trees'])} trees, {len(furniture['lights'])} street "
            f"lights, {len(furniture['signals'])} signal heads, {len(furniture['fences'])} guard fence runs, "
            f"{len(furniture['bus_stops'])} bus stops, {len(furniture['benches'])} benches")
        around, around_houses = Builder(), Builder()
        around_collision = outskirts(layout.bounds, p.seed, around, around_houses)
        log(f"  outskirts: {len(around_collision)} buildings within reach of a LiDAR, "
            f"{around.triangles() + around_houses.triangles()} triangles")
        layers = [roads.write(out_dir / "roads.glb", "roads", "roads", MATERIALS),
                  ground.write(out_dir / "ground.glb", "blocks", "other", MATERIALS),
                  bmesh.write(out_dir / "buildings.glb", "buildings", "buildings", MATERIALS),
                  around.write(out_dir / "outskirts.glb", "outskirts", "other", MATERIALS),
                  around_houses.write(out_dir / "outskirts_buildings.glb", "outskirts_buildings", "buildings",
                                      MATERIALS)]
        collision = [{"id": f"building_{k}", "kind": "building",
                      "points": [list(c) for c in unary_union([bd.footprint] + ([bd.podium[0]] if bd.podium else []))
                                 .exterior.coords[:-1]],
                      "base": 0.0, "top": KERB_HEIGHT + bd.height} for k, bd in enumerate(buildings)]
        collision += furniture_footprints(furniture)
        collision += around_collision
        collision += [{"id": f"island_{k}", "kind": "island", "points": [list(c) for c in g.exterior.coords[:-1]],
                       "base": 0.0, "top": KERB_HEIGHT + 0.3} for k, g in enumerate(layout.islands)]
        (out_dir / "collision.json").write_text(json.dumps({"frame": "map", "polygons": collision}), encoding="utf-8")
        surfaces = []
        for cls, geom in (("carriageway", unary_union([layout.carriageway, layout.driveways])),
                          ("parking", unary_union(parking) if parking else shapely.Polygon()),
                          ("sidewalk", layout.sidewalks)):
            for k, g in enumerate(polygons(geom)):
                surfaces.append({"id": f"{cls}_{k}", "class": cls, "points": [list(c) for c in g.exterior.coords[:-1]],
                                 "holes": [[list(c) for c in h.coords[:-1]] for h in g.interiors]})
        (out_dir / "surfaces.json").write_text(json.dumps({"frame": "map", "polygons": surfaces}), encoding="utf-8")
        stops = bus_stop_lanes(net, furniture["bus_stops"])
        walkways = layout.walkways_json()
        walkways["doors"] = walkway_doors(doors)  # where the pedestrians go in and out
        (out_dir / "traffic.json").write_text(json.dumps(to_json(net, walkways, stops)), encoding="utf-8")
        (out_dir / "furniture.json").write_text(json.dumps(furniture), encoding="utf-8")
        return WorldManifest(
            name=self.definition["name"], title=self.definition["title"], origin_lat=0.0, origin_lon=0.0,
            bounds=layout.bounds, layers=layers, collision="collision.json", surfaces="surfaces.json",
            ground="", flattened=True, estimated_heights=False, attribution=list(p.attribution),
            sources=[{"name": "doraware town generator", "seed": p.seed,
                      "terms": "generated by doraware (the repository's licence); no external data"}],
            notes=["a fictional city: the map frame has no geodetic origin (origin_lat / origin_lon are 0)"],
            traffic="traffic.json", furniture="furniture.json")

    @staticmethod
    def _tactile(net) -> shapely.Geometry:
        """Tactile paving (点字ブロック) on the sidewalk at both ends of every crosswalk."""
        import numpy as np
        parts = []
        for cw in net.crosswalks:
            along = np.array(ARMS[cw.arm])
            for end in (0, 1):
                a, b = cw.points[end], cw.points[1 - end]
                out = (a - b) / np.linalg.norm(a - b)
                c = a + out * (KERB_STONE + 0.1 + TACTILE / 2)
                parts.append(shapely.LineString([c - along * (CROSSWALK / 2 - 0.3), c + along * (CROSSWALK / 2 - 0.3)])
                             .buffer(TACTILE / 2, cap_style="flat"))
        return unary_union(parts)
