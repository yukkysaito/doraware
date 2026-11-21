"""Buildings of a ``town`` world: parcels along the street frontage of every block
and a building on each, by the block's kind (map frame; deterministic per seed).

* downtown: two to four towers on podiums (some with glass curtain walls),
* mixed: a perimeter of 4 to 11 storey buildings around a courtyard,
* residential: 2 to 3 storey houses, most with gable roofs,
* outer belt: a row of mid-rise buildings facing the perimeter road,
* park and parking lot: none.

Facades facing the street get the details of a Japanese street: balconies on
apartment blocks, awnings over shops, vertical signboards (袖看板), cornices under
the roof line of urban buildings, and vending
machines (自動販売機) against the wall, in the setback between the sidewalk and the
building (display only, like the other details: not in the collision footprints).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import shapely
import shapely.affinity
from shapely.ops import unary_union

from doraware.worlds.plugins.town.layout import KERB_HEIGHT, Block
from doraware.worlds.plugins.town.meshkit import Builder, facade_u, polygons

# wall styles: linear base colours (the GUI draws storeys and windows: facade.gdshader)
STYLES = {"tile": (0.74, 0.66, 0.55), "white": (0.84, 0.84, 0.82), "concrete": (0.58, 0.59, 0.60),
          "brick": (0.46, 0.30, 0.22), "dark": (0.30, 0.31, 0.33), "glass": (0.16, 0.22, 0.28),
          "glass_bronze": (0.24, 0.20, 0.16), "glass_green": (0.15, 0.24, 0.22), "glass_silver": (0.30, 0.32, 0.34),
          "cream": (0.86, 0.80, 0.66), "house_white": (0.88, 0.87, 0.84), "house_beige": (0.80, 0.72, 0.60),
          "house_grey": (0.62, 0.62, 0.61), "house_brown": (0.52, 0.40, 0.31),
          "red_brick": (0.45, 0.20, 0.13), "sand": (0.76, 0.64, 0.46), "slate": (0.36, 0.41, 0.47),
          "terracotta": (0.62, 0.36, 0.24), "sage": (0.55, 0.62, 0.55),
          "stone": (0.40, 0.32, 0.23), "granite": (0.29, 0.28, 0.27)}
GLASS_STYLES = ("glass", "glass_bronze", "glass_green", "glass_silver")   # curtain walls: glass tints
CLASSIC_STYLES = ("stone", "granite")
BASE_STYLES = ("granite", "dark", "slate", "stone")   # two-tone facades: the lowest storeys' walls
PODIUM_STYLES = ("granite", "stone", "dark")   # the podiums under the glass towers (shops on the street)
GLASS_STOREY = 3.8                      # [m] a curtain wall's storey (world_view.gd: wall_glass storey)
BASE_STOREY = 3.2                       # [m] the facade shader's storey (a two-tone base: one or two)   # the classic facades' walls (window type 3)
CLASSIC_SHARE = 0.15                    # share of the mixed and outer buildings with a classic facade
URBAN = ("tile", "white", "concrete", "brick", "dark", "cream", "red_brick", "sand", "slate", "terracotta", "sage")
HOUSES = ("house_white", "house_beige", "house_grey", "house_brown")
ROOFS = {"flat": (0.42, 0.43, 0.44), "tile_roof": (0.24, 0.26, 0.30), "rooftop": (0.66, 0.67, 0.68),
         "unit": (0.62, 0.61, 0.56), "tank": (0.36, 0.44, 0.48), "steel": (0.22, 0.23, 0.24),
         "tile_roof_1": (0.33, 0.22, 0.17), "tile_roof_2": (0.22, 0.28, 0.36), "tile_roof_3": (0.15, 0.15, 0.16)}
TILE_ROOFS = ("roof_tile_roof", "roof_tile_roof_1", "roof_tile_roof_2", "roof_tile_roof_3")   # 瓦: grey, brown, blue, black
EAVE = 0.45                      # [m] a gable roof's eaves out past the long walls
VERGE = 0.3                      # [m] ... and past the gable ends
SOFFIT = 0.12                    # [m] the roof's thickness at its edges (the underside of the eaves)
DETAILS = {"balcony": (0.80, 0.80, 0.78), "awning_0": (0.45, 0.06, 0.05), "awning_1": (0.08, 0.25, 0.12),
           "awning_2": (0.06, 0.10, 0.28), "awning_3": (0.70, 0.62, 0.45), "awning_4": (0.30, 0.30, 0.30),
           "sign_0": (0.85, 0.10, 0.08), "sign_1": (0.08, 0.30, 0.75), "sign_2": (0.95, 0.75, 0.10),
           "sign_3": (0.92, 0.92, 0.90), "sign_4": (0.10, 0.55, 0.30), "sign_5": (0.95, 0.45, 0.10),
           "vending_0": (0.85, 0.85, 0.83), "vending_1": (0.60, 0.05, 0.04), "vending_2": (0.06, 0.18, 0.50),
           "sign_vending": (0.80, 0.84, 0.86), "recycle_bin": (0.20, 0.32, 0.62),
           "cornice": (0.80, 0.79, 0.75), "planter": (0.52, 0.50, 0.47)}
CORNICE = (0.35, 0.55)         # [m] how far a cornice stands out, its height (under the roof line)
VENDING = (0.95, 0.72, 1.83)   # [m] width, depth, height of a vending machine
VENDING_SHARE = 0.2            # share of the buildings with some (in front of their street side)
BIKE_SHARE = 0.3               # share of the mixed and residential buildings with parked bicycles
AIRCON_SHARE = 0.5             # share of the buildings with air conditioner units on the street side
STOREY = 3.2              # [m] (the GUI's facade storeys)
BAY = 3.0                 # [m] window bays of the urban facades (facade.gdshader's default bay)
WINDOWS = 4               # window types of the urban facades: narrow, wide, ribbon, classic (facade.gdshader)
CLASSIC = 3               # the classic window type: tall windows with pediments, an arcade below
FORMS = ("box", "setback", "chamfer", "round", "twist", "crown")   # downtown towers' shapes
TWIST_SLAB = 3.8          # [m] a twisting tower's floors (slabs turned a little each)


@dataclass
class Building:
    footprint: shapely.Polygon
    height: float                # above the lot (which is KERB_HEIGHT above the road)
    style: str
    gable: bool = False
    podium: Optional[Tuple[shapely.Polygon, float]] = None
    kind: str = ""                                        # the block's kind
    street: Optional[Tuple[np.ndarray, np.ndarray]] = None   # the footprint edge facing the street (ccw order)
    carport: Optional[Tuple[float, float, float]] = None     # a house's parking space beside it: x, y, yaw (nose in)
    fronts: Optional[List[np.ndarray]] = None   # the outward normals of its walls along the lot's streets


def _rows(lot: shapely.Polygon, rng: random.Random, depth: Tuple[float, float], width: Tuple[float, float],
          setback: float, gap: float, frame: Optional[Tuple[float, float, float, float]] = None,
          sides: str = "snwe") -> List[shapely.Polygon]:
    """Parcels along the edges of a (roughly rectangular) area: rows of ``width`` wide,
    ``depth`` deep rectangles, clipped to the lot less the setback."""
    x0, y0, x1, y1 = frame or lot.bounds
    x0, y0, x1, y1 = x0 + setback, y0 + setback, x1 - setback, y1 - setback
    inner = lot.buffer(-setback, join_style="mitre")
    out = []
    ds, dn = rng.uniform(*depth), rng.uniform(*depth)

    def row(a0, a1, make):
        a = a0
        while a < a1 - 4.0:
            w = min(rng.uniform(*width), a1 - a)
            if a1 - (a + w) < width[0] * 0.6:
                w = a1 - a
            g = make(a, a + w).buffer(-gap / 2.0, join_style="mitre").intersection(inner)
            if g.geom_type == "Polygon" and g.area > 40.0:
                out.append(g)
            a += w
    if "s" in sides:
        row(x0, x1, lambda a, b: shapely.box(a, y0, b, y0 + ds + rng.uniform(-2, 2)))
    if "n" in sides:
        row(x0, x1, lambda a, b: shapely.box(a, y1 - dn - rng.uniform(-2, 2), b, y1))
    if "w" in sides:
        row(y0 + ds + 2.0, y1 - dn - 2.0, lambda a, b: shapely.box(x0, a, x0 + rng.uniform(*depth), b))
    if "e" in sides:
        row(y0 + ds + 2.0, y1 - dn - 2.0, lambda a, b: shapely.box(x1 - rng.uniform(*depth), a, x1, b))
    return out


def _street_edge(fp: shapely.Polygon, edge_of_lot) -> Tuple[np.ndarray, np.ndarray]:
    """The footprint's edge nearest the lot's street side (counter-clockwise order, so its
    outward normal is to the right)."""
    ring = np.asarray(shapely.geometry.polygon.orient(fp, 1.0).exterior.coords)
    best, edge = float("inf"), (ring[0], ring[1])
    for a, b in zip(ring[:-1], ring[1:]):
        if np.linalg.norm(b - a) < 3.0:
            continue
        d = edge_of_lot.distance(shapely.Point((a + b) / 2))
        if d < best:
            best, edge = d, (a, b)
    return edge


def _fronts(fp: shapely.Polygon, edge_of_lot) -> List[np.ndarray]:
    """The outward normals of the footprint's walls along the lot's streets: the street side and,
    on a corner, the side street too (walls within 1.5 m as near the lot's edge as the nearest)."""
    ring = np.asarray(shapely.geometry.polygon.orient(fp, 1.0).exterior.coords)[:, :2]
    walls = []
    for a, b in zip(ring[:-1], ring[1:]):
        ln = float(np.linalg.norm(b - a))
        if ln >= 3.0:
            walls.append((edge_of_lot.distance(shapely.Point(*((a + b) / 2))), np.array([(b - a)[1], -(b - a)[0]]) / ln))
    if not walls:
        return []
    near = min(d for d, _ in walls)
    return [n for d, n in walls if d <= near + 1.5]


def _carport(bd: Building, edge_of_lot, rng: random.Random) -> None:
    """Some houses (``CARPORT_SHARE``, at least ``CARPORT_MIN`` m along the street) give a
    ``CARPORT[0]`` m strip at one end of their street side to a parking space (駐車場 of a
    Japanese house): the house is that much narrower, the space's car stands nose in."""
    if rng.random() >= CARPORT_SHARE:
        return
    a, b = bd.street
    e = b - a
    length = float(np.linalg.norm(e))
    if length < CARPORT_MIN:
        rng.random()
        return
    u = e / length
    out = np.array([u[1], -u[0]])                       # (to the street: away from the house, whichever way
    centre = np.asarray(bd.footprint.centroid.coords[0])  # its outline runs)
    if float(np.dot(out, centre - (a + b) / 2)) > 0.0:
        out = -out
    at_end = rng.random() < 0.5
    o = b - u * CARPORT[0] if at_end else a
    strip = shapely.Polygon([o - out * 40.0, o + u * CARPORT[0] - out * 40.0, o + u * CARPORT[0] + out, o + out])
    c = o + u * CARPORT[0] / 2 + out * (HOUSE_WALL[0] - 0.2 - CARPORT[1] / 2)   # its rear by the wall's line
    rear, nose = c + out * CARPORT[1] / 2, c - out * CARPORT[1] / 2
    if edge_of_lot.distance(shapely.Point(rear)) >= edge_of_lot.distance(shapely.Point(nose)):
        return                                          # (a corner: that side is not the street's)
    rest = bd.footprint.difference(strip)
    if rest.geom_type != "Polygon" or rest.area < 40.0:
        return
    bd.footprint = rest
    bd.street = _street_edge(rest, edge_of_lot)
    bd.carport = (float(c[0]), float(c[1]), float(math.atan2(-out[1], -out[0])))


def plan_buildings(blocks: List[Block], seed: int) -> List[Building]:
    out: List[Building] = []
    carports = random.Random(seed * 7349 + 11)          # (its own: the buildings stay as they were)
    back: List[Building] = []                           # the residential blocks' back rows
    for b in blocks:
        first = len(out)
        rng = random.Random(seed * 7919 + b.id * 104729)
        if b.kind == "downtown":
            x0, y0, x1, y1 = b.lot.bounds
            nx, ny = rng.choice([(2, 2), (2, 1), (1, 2), (2, 2)])
            inner = b.lot.buffer(-1.0, join_style="mitre")
            for i in range(nx):
                for j in range(ny):
                    cell = shapely.box(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny,
                                       x0 + (x1 - x0) * (i + 1) / nx, y0 + (y1 - y0) * (j + 1) / ny)
                    pod = cell.buffer(-3.0, join_style="mitre").intersection(inner)
                    if pod.geom_type != "Polygon" or pod.area < 200:
                        continue
                    inset = rng.uniform(3.0, 7.0)
                    tower = pod.buffer(-inset, join_style="mitre")
                    if tower.geom_type != "Polygon" or tower.area < 150:
                        tower = pod
                    style = "glass" if rng.random() < 0.45 else rng.choice(URBAN)
                    if style == "glass":                   # its tint by its place (no random draw)
                        c = tower.centroid
                        style = GLASS_STYLES[int(abs(c.x * 3.7 + c.y * 1.3)) % len(GLASS_STYLES)]
                    out.append(Building(tower, rng.uniform(42.0, 105.0), style,
                                        podium=(pod, rng.choice([7.5, 10.5, 13.5]))))
        elif b.kind == "mixed":
            for fp in _rows(b.lot, rng, (15.0, 21.0), (11.0, 24.0), 1.0, 1.0):
                out.append(Building(fp, rng.choice([3.5, 3.2]) * rng.randint(4, 11), rng.choice(URBAN)))
        elif b.kind == "residential":
            for fp in _rows(b.lot, rng, (10.0, 13.0), (8.0, 12.0), 2.0, 2.0):
                out.append(Building(fp, rng.choice([5.8, 6.0, 8.6]), rng.choice(HOUSES), gable=rng.random() < 0.75))
            built = [bd.footprint for bd in out[first:]]
            irng = random.Random(seed * 7919 + b.id * 104729 + 17)   # (its own: the front row stays)
            for ring in range(2):                    # back rows along alleys behind it, rings inwards
                inner = b.lot.buffer(-BACK_ROW[0] - ring * sum(BACK_ROW[1:]), join_style="mitre")
                if inner.geom_type != "Polygon" or _short_side(inner) < BACK_ROW[1]:
                    break
                behind = unary_union(built).buffer(BACK_ROW[2] - 0.01, join_style="mitre")   # (the alley)
                for fp in _rows(inner, irng, (BACK_ROW[1] - 2.0, BACK_ROW[1]), (8.0, 11.0), 0.0, 2.0):
                    if not fp.intersects(behind) and all(fp.distance(g) > 1.9 for g in built):
                        built.append(fp)
                        bd = Building(fp, irng.choice([5.8, 6.0, 8.6]), irng.choice(HOUSES),
                                      gable=irng.random() < 0.75, kind=b.kind)
                        bd.street = _street_edge(fp, b.lot.exterior)
                        bd.fronts = _fronts(fp, b.lot.exterior)
                        back.append(bd)
        elif b.kind == "outer":
            hole = shapely.Polygon(b.lot.interiors[0])
            hx0, hy0, hx1, hy1 = hole.bounds
            frame = (hx0 - 22.0, hy0 - 22.0, hx1 + 22.0, hy1 + 22.0)
            area = b.lot.intersection(shapely.box(*frame))
            for fp in _rows(area, rng, (16.0, 20.0), (14.0, 30.0), 1.0, 1.5, frame=frame):
                if fp.intersects(hole):
                    continue
                out.append(Building(fp, rng.choice([3.3, 3.5]) * rng.randint(3, 12), rng.choice(URBAN)))
        edge_of_lot = b.lot.interiors[0] if b.kind == "outer" else b.lot.exterior
        for bd in out[first:]:
            bd.kind = b.kind
            bd.street = _street_edge(bd.podium[0] if bd.podium else bd.footprint, edge_of_lot)
            bd.fronts = _fronts(bd.podium[0] if bd.podium else bd.footprint, edge_of_lot)
            if bd.kind == "residential":
                _carport(bd, edge_of_lot, carports)
    return out + back                  # (after the rest: their details' random draws stay as they were)


def alleys(blocks: List[Block], buildings: List[Building]) -> List[shapely.Polygon]:
    """The paved alleys of the residential blocks (BACK_ROW[2] wide, in front of each ring of
    back rows; not under a house)."""
    out = []
    for b in blocks:
        if b.kind != "residential":
            continue
        houses = unary_union([bd.footprint for bd in buildings if bd.kind == b.kind and bd.footprint.intersects(b.lot)])
        for ring in range(2):
            d = BACK_ROW[0] + ring * sum(BACK_ROW[1:])
            band = b.lot.buffer(-(d - BACK_ROW[2]), join_style="mitre").difference(b.lot.buffer(-d, join_style="mitre"))
            out += [g for g in polygons(band.difference(houses)) if g.area > 2.0]
    return out


def facade_material(style: str, windows: int) -> str:
    """The material of an urban facade: its wall style and window type (facade.gdshader)."""
    return f"urban_{style}_{windows}"


# the trims' variants per window type (tools/blender/make_facades.py: window_<type>_<variant>; 0: plain)
FACADE_VARIANTS = {0: ("", "balcony", "parapet", "box"), 1: ("", "louver"), 2: ("", "fins"), 3: ("", "balustrade", "arch")}


def facade_variant(poly: shapely.Polygon, windows: int) -> int:
    """A building's trim variant for its window type, by its place (no random draw)."""
    c = poly.centroid
    return int(abs(c.x * 2.3 + c.y * 4.1)) % len(FACADE_VARIANTS[windows])


REAR = "_rear"        # an urban facade material's ground storey off the street side: no shop front


def _urban_prism(mesh: Builder, wall: str, top_mat: Optional[str], poly: shapely.Polygon, z0: float, z1: float,
                 grid: Optional[float], street: Optional[List[np.ndarray]]) -> None:
    """``Builder.prism`` for an urban facade; with the outward normals of the walls along the
    streets ``street`` (Building.fronts), its ground storey (below the facade shader's first storey
    line) is laid wall by wall, the walls off the streets in the material without a shop front
    (``wall`` + REAR)."""
    if street is None or z0 >= BASE_STOREY - 0.5:
        mesh.prism(wall, top_mat, poly, z0, z1, grid=grid)
        return
    g = min(BASE_STOREY, z1)
    poly = shapely.geometry.polygon.orient(poly, 1.0)
    for ring in [poly.exterior, *poly.interiors]:
        r = np.asarray(ring.coords)[:, :2]
        for a, b in zip(r[:-1], r[1:]):
            ln = float(np.hypot(*(b - a)))
            if ln < 1e-6:
                continue
            normal = np.array([(b - a)[1], -(b - a)[0]]) / ln
            mat = wall if any(float(normal @ f) > 0.7 for f in street) else wall + REAR
            mesh.wall(mat, np.array([a, b]), z0, g, True, closed=False, grid=grid)
    if z1 > g + 1e-6:
        mesh.prism(wall, top_mat, poly, g, z1, grid=grid)
    elif top_mat:
        mesh.flat(top_mat, poly, z1)


def _facades(poly: shapely.Polygon, z0: float, z1: float, windows: int, style: str, variant: int = 0,
             street: Optional[List[np.ndarray]] = None) -> List[list]:
    """The rows of window bays of a prism's walls (as ``Builder.wall`` with ``grid=BAY`` lays
    them out): [x0, y0, x1, y1, z0, z1, window type, margin, bays, r, g, b, variant, street] per wall
    with a bay (map frame, the wall from its start to its end, facing right of that; the wall colour;
    the trims' variant: FACADE_VARIANTS; street 1: the wall faces a street, ``street`` the outward
    normals of the building's walls along the streets (Building.fronts), None: all do)."""
    out = []
    poly = shapely.geometry.polygon.orient(poly, 1.0)
    for ring in [poly.exterior, *poly.interiors]:
        r = np.asarray(ring.coords)[:, :2]
        for a, b in zip(r[:-1], r[1:]):
            ln = float(np.hypot(*(b - a)))
            _, n, margin = facade_u(ln, BAY)
            if n:
                normal = np.array([(b - a)[1], -(b - a)[0]]) / ln
                front = 1 if street is None or any(float(normal @ f) > 0.7 for f in street) else 0
                out.append([float(a[0]), float(a[1]), float(b[0]), float(b[1]), z0, z1, windows, margin, n,
                            *STYLES[style], variant, front])
    return out


def _short_side(poly: shapely.Polygon) -> float:
    r = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    return float(min(np.hypot(*(r[1] - r[0])), np.hypot(*(r[2] - r[1]))))


def _solid(poly, min_area: float = 80.0) -> bool:
    return poly.geom_type == "Polygon" and poly.area >= min_area


def tower_form(bd: Building, base: float, top: float, rng: random.Random) -> Tuple[str, List[tuple]]:
    """A downtown tower's shape: its form (FORMS) and tiers [(footprint, bottom, top)] from its
    base (over the podium) to its top, each within the one below (other buildings: one box).
    ``twist``: slabs of TWIST_SLAB turned a little each about the middle (a square inside the
    footprint, so that turned it stays inside); ``crown``: a narrower top tier (a spire on it)."""
    fp = bd.footprint
    if bd.kind != "downtown":
        return "box", [(fp, base, top)]
    form = rng.choice(FORMS)
    h, short = top - base, _short_side(fp)
    if form == "setback":
        z1, z2 = base + h * rng.uniform(0.5, 0.65), base + h * rng.uniform(0.78, 0.88)
        t1 = fp.buffer(-rng.uniform(2.5, 4.0), join_style="mitre")
        t2 = t1.buffer(-rng.uniform(2.5, 4.0), join_style="mitre") if _solid(t1) else t1
        if _solid(t1) and _solid(t2):
            return form, [(fp, base, z1), (t1, z1, z2), (t2, z2, top)]
    elif form == "chamfer":
        c = min(5.0, short * 0.2)
        p = fp.buffer(-c, join_style="mitre").buffer(c, join_style="bevel")
        if _solid(p):
            return form, [(p, base, top)]
    elif form == "round":
        r = min(9.0, short * 0.35)
        p = fp.buffer(-r, join_style="mitre").buffer(r, quad_segs=4)
        if _solid(p):
            return form, [(p, base, top)]
    elif form == "twist":
        side = 0.68 * short
        c = fp.centroid
        n = int(h // TWIST_SLAB)
        turn = math.radians(rng.uniform(90.0, 130.0)) / max(n - 1, 1)
        if n >= 6 and side >= 12.0:
            sq = shapely.box(c.x - side / 2, c.y - side / 2, c.x + side / 2, c.y + side / 2)
            return form, [(shapely.affinity.rotate(sq, k * turn, origin=c, use_radians=True),
                           base + k * TWIST_SLAB, base + (k + 1) * TWIST_SLAB) for k in range(n)]
    elif form == "crown":
        ch = rng.uniform(8.0, 14.0)
        p = fp.buffer(-short * 0.22, join_style="mitre")
        if _solid(p) and h > ch + 20.0:
            return form, [(fp, base, top - ch), (p, top - ch, top)]
    return "box", [(fp, base, top)]


BACK_ROW = (20.0, 11.0, 3.0)      # [m] residential blocks' back rows: from the lot's edge, deepest
                                 # house, the alley to the front row (houses with no street of their own)
CARPORT = (3.0, 4.8)             # [m] a house's parking space: width along the street, depth
CARPORT_SHARE = 0.5              # share of the houses with one ...
CARPORT_MIN = 8.0                # [m] ... of those this wide along the street (5 m of house left)
HOUSE_WALL = (1.6, 1.1, 0.12)   # [m] a house's block wall: out from its front, height, thickness
GATE = 1.3                       # [m] the gap in it in front of the door


def _doors(bd: Building) -> Tuple[List[list], List[list]]:
    """The door on the street side ([x, y, ux, uy, kind] on the wall, (ux, uy) along it
    counter-clockwise; kind ``entrance`` (urban: in the middle bay of its row) or ``house``)
    and a house's block wall in front ([x0, y0, x1, y1] runs, open at the gate)."""
    if bd.street is None:
        return [], []
    a, b = bd.street
    length = float(np.linalg.norm(b - a))
    if length < 4.0:
        return [], []
    u = (b - a) / length
    out = np.array([u[1], -u[0]])
    if bd.kind == "residential":
        s = 0.35 * length
        p = a + u * s
        doors = [[float(p[0]), float(p[1]), float(u[0]), float(u[1]), "house"]]
        w0, w1 = a + out * HOUSE_WALL[0] - u * 0.6, b + out * HOUSE_WALL[0] + u * 0.6
        g0, g1 = p + out * HOUSE_WALL[0] - u * GATE / 2, p + out * HOUSE_WALL[0] + u * GATE / 2
        walls = [[float(w0[0]), float(w0[1]), float(g0[0]), float(g0[1])],
                 [float(g1[0]), float(g1[1]), float(w1[0]), float(w1[1])]]
        return doors, walls
    _, n, margin = facade_u(length, BAY)
    s = margin + (n // 2 + 0.5) * BAY if n else length / 2
    p = a + u * s
    return [[float(p[0]), float(p[1]), float(u[0]), float(u[1]), "entrance"]], []


POT = (0.18, 0.45, 0.5)          # [m] a plant pot's radius, height, its shrub's height over it
POT_SHARE = (0.6, 0.35)          # share of the houses, of the urban entrances with some


def _pots(mesh: Builder, bd: Building, z: float, rng: random.Random) -> None:
    """Plant pots by the front door: one to three beside a house's door (inside its block wall),
    a pair either side of an urban building's entrance."""
    doors, _ = _doors(bd)
    if not doors:
        return
    x, y, ux, uy, kind = doors[0]
    house = kind == "house"
    if rng.random() >= POT_SHARE[0 if house else 1]:
        return
    p, u = np.array([x, y]), np.array([ux, uy])
    out = np.array([u[1], -u[0]])
    if house:
        side = rng.choice((-1.0, 1.0))
        spots = [p + u * side * (0.9 + 0.5 * k) + out * 0.35 for k in range(rng.randint(1, 3))]
    else:
        spots = [p + u * d + out * 0.45 for d in (-1.4, 1.4)]
    for c in spots:
        r = POT[0] * rng.uniform(0.8, 1.3)
        pot = shapely.Point(float(c[0]), float(c[1])).buffer(r, quad_segs=2)          # (octagons)
        mesh.prism("planter", None, pot, z, z + POT[1])
        shrub = shapely.affinity.scale(pot, 1.35, 1.35)
        mesh.prism("ground_hedge", "ground_hedge", shrub, z + POT[1], z + POT[1] + POT[2] * rng.uniform(0.6, 1.4))


AFRAME = (0.55, 0.9, 0.5, 0.4)   # [m] a shop's A-frame sign: width, height, foot spread; share of the shop rows


def _aframe(mesh: Builder, bd: Building, z: float, rng: random.Random) -> Optional[float]:
    """An A-frame signboard (立て看板) out on the setback in front of a shop, clear of its entrance;
    returns where along the street wall it stands (None: no board)."""
    if bd.kind not in ("mixed", "outer") or bd.street is None or rng.random() >= AFRAME[3]:
        return None
    a, b = bd.street
    length = float(np.linalg.norm(b - a))
    doors, _ = _doors(bd)
    if length < 6.0 or not doors:
        return None
    u = (b - a) / length
    out = np.array([u[1], -u[0]])
    door = float(np.dot(np.array(doors[0][:2]) - a, u))
    s = rng.uniform(1.0, length - 1.0)
    if abs(s - door) < 2.2:                                   # (not in front of the entrance)
        s = door + 2.2 if door + 2.2 < length - 1.0 else door - 2.2
    c = a + u * s + out * 0.75
    w, h, d = AFRAME[0] / 2, AFRAME[1], AFRAME[2] / 2
    mat = f"sign_{rng.randrange(6)}"
    p = lambda e, o, zz: [float(c[0] + u[0] * e + out[0] * o), float(c[1] + u[1] * e + out[1] * o), zz]  # noqa: E731
    for side in (-1.0, 1.0):                                  # its two boards, leaning together
        q = np.array([p(-w, side * d, z), p(w, side * d, z), p(w, 0.0, z + h), p(-w, 0.0, z + h)])
        n = np.cross(q[1] - q[0], q[3] - q[0])
        n /= np.linalg.norm(n)
        if np.dot(n[:2], out * side) < 0:
            q, n = q[::-1], -n
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        mesh.add(mat, q, np.array([[0, 1, 2], [0, 2, 3]]), np.tile(n, (4, 1)), uv)
        mesh.add(mat, q[::-1], np.array([[0, 1, 2], [0, 2, 3]]), np.tile(-n, (4, 1)), uv)
    return s


NOBORI = (0.45, 1.6, 2.4, 0.25)   # [m] a shop flag's width, length, its pole's height; share of the shop rows


def _nobori(mesh: Builder, bd: Building, z: float, rng: random.Random, board: Optional[float] = None) -> None:
    """Two or three shop flags (のぼり旗) on poles at the front of the setback, clear of the door and
    on the other side of it from the A-frame sign (``board``: where that stands along the wall):
    tall narrow boards in a sign colour (lettered by the GUI's sign shader)."""
    if bd.kind not in ("mixed", "outer") or bd.street is None or rng.random() >= NOBORI[3]:
        return
    a, b = bd.street
    length = float(np.linalg.norm(b - a))
    doors, _ = _doors(bd)
    if length < 8.0 or not doors:
        return
    u = (b - a) / length
    out = np.array([u[1], -u[0]])
    door = float(np.dot(np.array(doors[0][:2]) - a, u))
    mat = f"sign_{rng.randrange(6)}"
    side = rng.choice((-1.0, 1.0))
    if board is not None:
        side = -1.0 if board > door else 1.0                  # (away from the A-frame sign)
    yaw = math.atan2(out[1], out[0])                          # (the flags face the street)
    for k in range(rng.randint(2, 3)):
        s = door + side * (DOOR_CLEAR + 0.6 + k * 0.9)
        if not 0.5 <= s <= length - 0.5:
            break
        c = a + u * s + out * 0.85
        mesh.box("roof_steel", float(c[0]), float(c[1]), 0.0, 0.03, 0.03, z, z + NOBORI[2])
        f = c + u * NOBORI[0] / 2 * side
        mesh.box(mat, float(f[0]), float(f[1]), yaw + math.pi / 2, NOBORI[0], 0.01,
                 z + NOBORI[2] - NOBORI[1] - 0.05, z + NOBORI[2] - 0.05)


def _letterbox(mesh: Builder, post: np.ndarray, along_from: np.ndarray, z: float) -> None:
    """A house's letterbox (郵便受け) on its gate post's street face and a nameplate (表札) above it.
    ``along_from``: the block wall's other end (the wall runs from there to the post, as _doors lays
    it out: the street to its right)."""
    u = post - along_from
    n = float(np.linalg.norm(u))
    if n < 1e-6:
        return
    u /= n
    street = np.array([u[1], -u[0]])
    yaw = math.atan2(u[1], u[0])
    c = post + street * 0.19
    mesh.box("roof_steel", float(c[0]), float(c[1]), yaw, 0.26, 0.08, z + HOUSE_WALL[1] - 0.35,
             z + HOUSE_WALL[1] - 0.05)                         # the letterbox
    p = post + street * 0.155
    mesh.box("sign_3", float(p[0]), float(p[1]), yaw, 0.12, 0.01, z + HOUSE_WALL[1] + 0.02,
             z + HOUSE_WALL[1] + 0.2)                          # the nameplate


CROWN_SIGN = (1.6, 0.6, 0.5)   # [m] a tower's name board near its top: height, below the top, share of the towers


def _crown_sign(mesh: Builder, bd: Building, roof: shapely.Polygon, top: float) -> None:
    """A company name board (社名看板) on a downtown tower's top storey, on the wall facing its
    street (half its width, standing 0.15 m out of it; lettered by the GUI's sign shader)."""
    c = roof.centroid
    if int(abs(c.x * 7.7 + c.y * 3.1)) % 100 >= CROWN_SIGN[2] * 100 or bd.street is None:
        return
    ring = np.asarray(shapely.geometry.polygon.orient(roof, 1.0).exterior.coords)[:, :2]
    a0, b0 = bd.street
    want = np.array([(b0 - a0)[1], -(b0 - a0)[0]]) / max(float(np.linalg.norm(b0 - a0)), 1e-9)   # the street side
    best = None
    for a, b in zip(ring[:-1], ring[1:]):
        e = b - a
        ln = float(np.linalg.norm(e))
        if ln < 8.0:
            continue
        n = np.array([e[1], -e[0]]) / ln
        if best is None or np.dot(n, want) > best[0]:
            best = (float(np.dot(n, want)), a, b, n, ln)
    if best is None or best[0] < 0.7:
        return
    _, a, b, n, ln = best
    mid = (a + b) / 2 + n * 0.15
    yaw = math.atan2((b - a)[1], (b - a)[0])
    mesh.box(f"sign_{int(abs(c.x + c.y)) % 6}", float(mid[0]), float(mid[1]), yaw, ln * 0.5, 0.12,
             top - CROWN_SIGN[1] - CROWN_SIGN[0], top - CROWN_SIGN[1])


HOUSE_BALCONY = (0.9, 2.9, 1.0, 0.5)   # [m] a house's balcony: depth, floor height, parapet height; share


def _house_balcony(mesh: Builder, bd: Building, z: float) -> None:
    """A second-floor balcony on half the houses' street walls (by place; houses of two storeys):
    a slab on the wall over 60 % of its width, a solid parapet round it and a laundry pole."""
    if bd.street is None or bd.height < 5.5:
        return
    c = bd.footprint.centroid
    if int(abs(c.x * 5.1 + c.y * 8.3)) % 100 >= HOUSE_BALCONY[3] * 100:
        return
    a, b = bd.street
    length = float(np.linalg.norm(b - a))
    if length < 5.0:
        return
    u = (b - a) / length
    out = np.array([u[1], -u[0]])
    yaw = math.atan2(u[1], u[0])
    w, d = length * 0.6, HOUSE_BALCONY[0]
    mid = a + u * (length * (0.6 if int(c.x) % 2 else 0.4)) + out * d / 2
    floor = z + HOUSE_BALCONY[1]
    mesh.box("balcony", float(mid[0]), float(mid[1]), yaw, w, d, floor - 0.15, floor)            # the slab
    front = mid + out * (d / 2 - 0.05)
    mesh.box("balcony", float(front[0]), float(front[1]), yaw, w, 0.1, floor, floor + HOUSE_BALCONY[2])
    for sgn in (-1.0, 1.0):                                                                    # its sides
        side = mid + u * sgn * (w / 2 - 0.05)
        mesh.box("balcony", float(side[0]), float(side[1]), yaw, 0.1, d, floor, floor + HOUSE_BALCONY[2])
    pole = mid + out * 0.15
    mesh.box("roof_steel", float(pole[0]), float(pole[1]), yaw, w - 0.3, 0.03, floor + 1.55, floor + 1.58)


PENTHOUSE = (3.2, 4.4, 2.8, 2.0)   # [m] a stair penthouse's width, depth, height; kept this far from the roof's edge


def _penthouse(mesh: Builder, bd: Building, roof: shapely.Polygon, top: float, wall: str) -> None:
    """A stair and lift penthouse (塔屋) on a mid-rise building's flat roof: a box in the building's
    own wall, at the roof's back (away from the street), clear of the roof's edge; a door on it."""
    if bd.kind not in ("mixed", "outer") or bd.street is None:
        return
    inner = roof.buffer(-PENTHOUSE[3], join_style="mitre")
    if inner.is_empty or inner.geom_type != "Polygon":
        return
    a, b = bd.street
    u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
    out = np.array([u[1], -u[0]])
    c = np.array(inner.centroid.coords[0])
    back = inner.exterior.interpolate(inner.exterior.project(shapely.Point(*(c - out * 100.0))))
    p = np.array(back.coords[0]) + out * PENTHOUSE[1] / 2 - u * 0.0
    box = shapely.affinity.rotate(shapely.box(-PENTHOUSE[0] / 2, -PENTHOUSE[1] / 2, PENTHOUSE[0] / 2, PENTHOUSE[1] / 2),
                                  math.atan2(u[1], u[0]), origin=(0, 0), use_radians=True)
    box = shapely.affinity.translate(box, float(p[0]), float(p[1]))
    if not inner.contains(box):
        return
    mesh.prism(wall, "roof_flat", box, top, top + PENTHOUSE[2])
    door = p + out * (PENTHOUSE[1] / 2 + 0.02)                    # its door, towards the roof
    mesh.box("roof_steel", float(door[0]), float(door[1]), math.atan2(u[1], u[0]), 0.9, 0.04, top, top + 2.0)


ROOF_UNIT = (0.9, 0.35, 0.75)    # [m] an air conditioner's outdoor unit on a roof (length, depth, height)


def _roof_units(mesh: Builder, roof: shapely.Polygon, top: float, rng: random.Random) -> None:
    """A row of air conditioners' outdoor units along the inside of the parapet and, on some
    roofs, a water tank on legs (a flat roof's usual equipment)."""
    inner = roof.buffer(-1.2, join_style="mitre")
    if inner.is_empty or inner.geom_type != "Polygon" or inner.area < 60.0:
        return
    ring = np.asarray(inner.exterior.coords)
    k = int(np.argmax(np.hypot(*np.diff(ring, axis=0).T)))      # along its longest edge
    a, b = ring[k], ring[k + 1]
    edge = float(np.hypot(*(b - a)))
    u = (b - a) / edge
    yaw = math.atan2(u[1], u[0])
    n = min(int(edge * rng.uniform(0.3, 0.7) / (ROOF_UNIT[0] + 0.25)), 12)
    s0 = rng.uniform(0.5, max(edge - n * (ROOF_UNIT[0] + 0.25), 0.5))
    side = np.array([-u[1], u[0]])
    if not inner.contains(shapely.Point(*(a + u * edge / 2 + side * 0.5))):
        side = -side                                             # (towards the roof's inside)
    for i in range(n):
        c = a + u * (s0 + i * (ROOF_UNIT[0] + 0.25) + ROOF_UNIT[0] / 2) + side * ROOF_UNIT[1] / 2
        mesh.box("roof_unit", float(c[0]), float(c[1]), yaw, ROOF_UNIT[0], ROOF_UNIT[1], top,
                 top + ROOF_UNIT[2])
    if inner.area > 150.0 and rng.random() < 0.4:                 # a water tank on its stand
        c = inner.centroid
        r = rng.uniform(1.0, 1.6)
        tank = shapely.Point(c.x, c.y).buffer(r, quad_segs=4)
        if inner.contains(tank):
            for dx, dy in ((-0.7, -0.7), (-0.7, 0.7), (0.7, -0.7), (0.7, 0.7)):        # its steel stand
                mesh.box("roof_steel", c.x + dx * r, c.y + dy * r, 0.0, 0.15, 0.15, top, top + 1.2)
            mesh.box("roof_steel", c.x, c.y, 0.0, 1.6 * r, 1.6 * r, top + 1.1, top + 1.2)
            mesh.prism("roof_tank", "roof_tank", tank, top + 1.2, top + 1.2 + rng.uniform(1.6, 2.6))


TERRACE_EDGE = 1.5        # [m] a roof garden's beds: back from the terrace's parapet and the wall above
TERRACE_BED = (4.0, 1.2)  # [m] ... laid out in squares of this side, paths of this width between them
TERRACE_SHARE = 0.6       # share of the podium roofs planted


def _terrace(mesh: Builder, lower: shapely.Polygon, upper: shapely.Polygon, top: float, wall: str,
             garden: bool) -> None:
    """A lower roof with a tier or tower standing on it (a podium, a setback): its parapet where
    it is open and, when ``garden``, planted beds between paved paths (a roof garden)."""
    rim = lower.difference(lower.buffer(-0.35, join_style="mitre")).difference(upper)
    for g in polygons(rim):
        if g.area > 0.05:
            mesh.prism(wall, wall, g, top, top + 1.0)
    if not garden:
        return
    free = lower.buffer(-TERRACE_EDGE, join_style="mitre").difference(upper.buffer(TERRACE_EDGE, join_style="mitre"))
    if free.is_empty:
        return
    x0, y0, x1, y1 = free.bounds
    step = sum(TERRACE_BED)
    k = 0
    for i in range(int((x1 - x0) // step) + 1):
        for j in range(int((y1 - y0) // step) + 1):
            cell = shapely.box(x0 + i * step, y0 + j * step, x0 + i * step + TERRACE_BED[0],
                               y0 + j * step + TERRACE_BED[0])
            for bed in polygons(free.intersection(cell)):
                if bed.area < 4.0:
                    continue
                k += 1
                mesh.prism("planter", None, bed, top, top + 0.45)            # its kerb
                soil = bed.buffer(-0.15, join_style="mitre")
                if soil.is_empty:
                    continue
                if k % 3 == 0:                                                # shrubs, or a lawn
                    mesh.prism("ground_hedge", "ground_hedge", soil, top + 0.45, top + 1.1)
                else:
                    mesh.flat("ground_grass", soil, top + 0.4)


DENTIL = (0.16, 0.22, 0.42)    # [m] a dentil's width and height, the pitch between them


def _dentils(mesh: Builder, bd: Building, depth: float, under: float) -> None:
    """A row of dentils under the cornice along the street wall: small blocks standing out as far
    as the cornice, with gaps between them."""
    a, b = bd.street
    e = b - a
    length = float(np.linalg.norm(e))
    if length < 3.0:
        return
    u = e / length
    out = np.array([u[1], -u[0]])
    yaw = math.atan2(u[1], u[0])
    n = int((length - 0.4) // DENTIL[2])
    s0 = (length - n * DENTIL[2]) / 2 + DENTIL[2] / 2
    for k in range(n):
        c = a + u * (s0 + k * DENTIL[2]) + out * depth * 0.45
        mesh.box("cornice", float(c[0]), float(c[1]), yaw, DENTIL[0], depth * 0.9, under - DENTIL[1], under)


DOWNSPOUT = (0.055, 0.12)      # [m] a rain pipe's radius, its centre out from the wall's corner


def _downspouts(mesh: Builder, bd: Building, z: float, top: float) -> None:
    """Rain pipes (縦樋) down the corners of a mid-rise building's street wall, from the roof's edge
    to the ground, with a short spout at the foot; by its place, on one or both corners."""
    if bd.kind not in ("mixed", "outer") or bd.street is None or bd.podium is not None:
        return
    a, b = bd.street
    e = b - a
    length = float(np.linalg.norm(e))
    if length < 6.0:
        return
    u = e / length
    out = np.array([u[1], -u[0]])
    c = bd.footprint.centroid
    pick = int(abs(c.x * 3.3 + c.y * 5.9)) % 3                 # 0: both corners, 1: the first, 2: the second
    for k, corner in enumerate((a + u * 0.25, b - u * 0.25)):
        if pick and pick - 1 != k:
            continue
        p = corner + out * DOWNSPOUT[1]
        pipe = shapely.Point(float(p[0]), float(p[1])).buffer(DOWNSPOUT[0], quad_segs=2)
        mesh.prism("roof_steel", None, pipe, z + 0.25, top - 0.15)
        foot = shapely.Point(float((p + out * 0.12)[0]), float((p + out * 0.12)[1])).buffer(DOWNSPOUT[0], quad_segs=2)
        mesh.prism("roof_steel", "roof_steel", foot.union(pipe).convex_hull, z + 0.05, z + 0.25)


STAIR = (2.6, 1.3, 3.2)    # [m] an outside stair's width along the wall, depth out of it, storey


def _rear_stairs(mesh: Builder, bd: Building, z: float, top: float) -> None:
    """A steel outside stair (外階段) on the rear wall of a third of the mid-rise urban buildings
    (by their place): a landing at each storey with its railing, flights of steps between them
    and the corner posts."""
    if bd.street is None or bd.kind not in ("mixed", "outer") or bd.style.startswith("glass") \
            or bd.podium is not None or bd.height > 36.0:
        return
    c = bd.footprint.centroid
    if int(abs(c.x * 4.3 + c.y * 1.9)) % 3:
        return
    a, b = (np.asarray(p, float)[:2] for p in bd.street)
    sn = np.array([(b - a)[1], -(b - a)[0]]) / float(np.hypot(*(b - a)))    # out of the street side
    ring = np.asarray(shapely.geometry.polygon.orient(bd.footprint, 1.0).exterior.coords)[:, :2]
    best = None
    for p0, p1 in zip(ring[:-1], ring[1:]):
        ln = float(np.hypot(*(p1 - p0)))
        if ln < STAIR[0] + 1.0:
            continue
        u = (p1 - p0) / ln
        n = np.array([u[1], -u[0]])
        if float(n @ sn) < -0.9 and (best is None or ln > best[2]):
            best = (p0, u, ln, n)
    if best is None:
        return
    p0, u, ln, n = best
    w, d, st = STAIR
    centre = p0 + u * (0.4 + w / 2.0) + n * d / 2.0          # at the wall's start, out of it
    yaw = math.atan2(u[1], u[0])
    floors = int((top - z) // st)
    for k in range(1, floors + 1):                           # landings with their railings
        y = z + k * st
        mesh.box("roof_steel", float(centre[0]), float(centre[1]), yaw, w, d, y - 0.12, y)
        out = centre + n * (d / 2.0 - 0.03)
        mesh.box("roof_steel", float(out[0]), float(out[1]), yaw, w, 0.05, y + 0.95, y + 1.0)
        for s in (-w / 2.0 + 0.03, w / 2.0 - 0.03):
            q = centre + u * s
            mesh.box("roof_steel", float(q[0]), float(q[1]), yaw, 0.05, d, y + 0.95, y + 1.0)
    steps = 12
    for k in range(floors):                                  # a flight up to each landing (zigzag)
        y0 = z + k * st
        sgn = 1.0 if k % 2 == 0 else -1.0
        for i in range(steps):
            f = (i + 0.5) / steps
            q = centre + u * (sgn * (f - 0.5) * (w - 0.5)) - n * d * 0.2       # (on the wall's half)
            mesh.box("roof_steel", float(q[0]), float(q[1]), yaw, (w - 0.5) / steps + 0.02, d * 0.45,
                     y0 + f * st - 0.05, y0 + f * st)
    for s in (-w / 2.0, w / 2.0):                             # the corner posts
        for t in (-d / 2.0 + 0.05, d / 2.0 - 0.05):
            q = centre + u * s + n * t
            mesh.box("roof_steel", float(q[0]), float(q[1]), yaw, 0.08, 0.08, z, z + floors * st + 1.0)


def _quoins(mesh: Builder, poly: shapely.Polygon, z0: float, z1: float) -> None:
    """A classic facade's quoins (隅石): stones at its convex corners, long and short in turn on
    each wall, standing a little out of it."""
    ring = np.asarray(shapely.geometry.polygon.orient(poly, 1.0).exterior.coords)[:-1, :2]
    k = len(ring)
    for i in range(k):
        p, prev, nxt = ring[i], ring[i - 1], ring[(i + 1) % k]
        u_in, u_out = p - prev, nxt - p
        if np.hypot(*u_in) < 3.0 or np.hypot(*u_out) < 3.0:
            continue
        u_in, u_out = u_in / np.hypot(*u_in), u_out / np.hypot(*u_out)
        if u_in[0] * u_out[1] - u_in[1] * u_out[0] <= 0.3:
            continue                                     # (convex corners only)
        y, row = z0, 0
        while y + 0.6 <= z1:
            for u, long_side in ((u_out, row % 2 == 0), (-u_in, row % 2 == 1)):
                ln = 0.9 if long_side else 0.55
                n = np.array([u[1], -u[0]]) if u is u_out else np.array([-u[1], u[0]])   # out of that wall
                c = p + u * ln / 2.0 + n * 0.02
                mesh.box("cornice", float(c[0]), float(c[1]), math.atan2(u[1], u[0]), ln, 0.16, y, y + 0.55)
            y += 0.6
            row += 1


def _entrance_canopy(mesh: Builder, bd: Building, z: float) -> None:
    """A downtown tower's entrance canopy: a thin slab over the middle of its street side, 4 m up,
    on two slender columns at its outer corners."""
    if bd.street is None or bd.kind != "downtown":
        return
    a, b = (np.asarray(p, float)[:2] for p in bd.street)
    edge = float(np.hypot(*(b - a)))
    if edge < 14.0:
        return
    u = (b - a) / edge
    n = np.array([u[1], -u[0]])
    m = (a + b) / 2.0
    w, d, h = min(12.0, edge * 0.45), 3.2, 4.2
    yaw = math.atan2(u[1], u[0])
    c = m + n * d / 2.0
    mesh.box("cornice", float(c[0]), float(c[1]), yaw, w, d, z + h, z + h + 0.3)        # the canopy
    for s in (-w / 2.0 + 0.3, w / 2.0 - 0.3):
        q = m + u * s + n * (d - 0.3)
        mesh.box("cornice", float(q[0]), float(q[1]), yaw, 0.3, 0.3, z, z + h)          # its columns (stone clad)


def _roof_billboard(mesh: Builder, bd: Building, roof: shapely.Polygon, top: float) -> None:
    """A billboard (屋上看板) on a quarter of the mid-rise urban roofs (by their place): a lettered
    board facing the street on a steel frame, set back from the parapet."""
    if bd.street is None or bd.kind not in ("mixed", "outer") or bd.style.startswith("glass") \
            or bd.height > 40.0:
        return
    c = bd.footprint.centroid
    h = int(abs(c.x * 6.1 + c.y * 2.7))
    if h % 4:
        return
    a, b = (np.asarray(p, float)[:2] for p in bd.street)
    edge = float(np.hypot(*(b - a)))
    if edge < 8.0:
        return
    u = (b - a) / edge
    n = np.array([u[1], -u[0]])                          # out of the footprint (ccw: right of the edge)
    w = min(10.0, edge * 0.6)
    hb = 2.5 + (h // 4) % 3 * 0.5
    m = (a + b) / 2.0 - n * 1.6
    if not roof.contains(shapely.Point(*(m - n * 0.6))):
        return
    yaw = math.atan2(u[1], u[0])
    z0 = top + 1.2
    mesh.box(f"sign_{(h // 12) % 6}", float(m[0]), float(m[1]), yaw, w, 0.15, z0, z0 + hb)   # the board
    for s in np.linspace(-w / 2 + 0.3, w / 2 - 0.3, max(2, int(w // 2.5) + 1)):   # the frame's legs
        p = m + u * s - n * 0.5
        mesh.box("roof_steel", float(p[0]), float(p[1]), yaw, 0.12, 1.1, top, z0 + hb - 0.2)
    q = m - n * 0.5
    for z in (z0 + 0.1, z0 + hb - 0.3):                  # and its rails behind the board
        mesh.box("roof_steel", float(q[0]), float(q[1]), yaw, w - 0.4, 0.08, z, z + 0.08)


def building_meshes(buildings: List[Building], mesh: Builder, seed: int) -> Tuple[List[list], ...]:
    """The buildings' meshes; returns the parked bicycles in front of them, the air
    conditioner units on their walls, the urban facades' rows of window bays, the doors on
    their street sides (drawn by the GUI) and the houses' block walls (in the mesh too)."""
    rng = random.Random(seed * 31337)
    vrng = random.Random(seed * 52361)         # its own stream: the other details stay as they were
    brng = random.Random(seed * 71993)
    arng = random.Random(seed * 81131)
    wrng = random.Random(seed * 91541)
    frng = random.Random(seed * 60811)                 # the towers' forms
    qrng = random.Random(seed * 47123)                 # the rooftop units and tanks
    trng = random.Random(seed * 38261)                 # the roof gardens
    prng = random.Random(seed * 29303)                 # the plant pots
    srng = random.Random(seed * 17713)                 # the A-frame signs
    nrng = random.Random(seed * 23561)                 # the shop flags
    bikes: List[list] = []
    aircons: List[list] = []
    facades: List[list] = []
    doors: List[list] = []
    walls: List[list] = []
    z = KERB_HEIGHT
    for bd in buildings:
        dr, wl = _doors(bd)
        doors += dr
        walls += wl
        for x0, y0, x1, y1 in wl:                           # block walls with gate posts at the gate
            run = shapely.LineString([(x0, y0), (x1, y1)]).buffer(HOUSE_WALL[2] / 2, cap_style="flat")
            mesh.prism("block_wall", "block_wall", run, z, z + HOUSE_WALL[1])
        for k in range(0, len(wl), 2):
            for x, y in (wl[k][2:4], wl[k + 1][:2]) if k + 1 < len(wl) else ():
                mesh.box("block_wall", x, y, 0.0, 0.3, 0.3, z, z + HOUSE_WALL[1] + 0.25)
            if k + 1 < len(wl):                              # a letterbox and a nameplate on the first post
                _letterbox(mesh, np.array(wl[k][2:4], float), np.array(wl[k][:2], float), z)
        taken = _vending(mesh, bd, z, vrng)
        _pots(mesh, bd, z, prng)
        board = _aframe(mesh, bd, z, srng)
        _nobori(mesh, bd, z, nrng, board)
        bikes += _bicycles(bd, brng, taken)
        aircons += _aircons(bd, KERB_HEIGHT, arng)
        wall = f"wall_{bd.style}"
        grid = None
        if not bd.gable and bd.kind in ("mixed", "outer", "downtown") and not bd.style.startswith("glass"):
            windows = wrng.randrange(CLASSIC)          # urban: bays laid out per wall, trims by the GUI
            if bd.kind in ("mixed", "outer") and wrng.random() < CLASSIC_SHARE:
                windows, bd.style = CLASSIC, wrng.choice(CLASSIC_STYLES)   # a classic stone facade
            wall, grid = facade_material(bd.style, windows), BAY
            variant = facade_variant(bd.footprint, windows)
            street_n = bd.fronts or None               # (its shop fronts: on the streets)
        top = z + bd.height
        if bd.podium is not None:
            pod, ph = bd.podium
            if grid is None and bd.style.startswith("glass"):  # a glass tower on a stone podium with shops
                c = pod.centroid
                pstyle = PODIUM_STYLES[int(abs(c.x * 2.7 + c.y * 4.3)) % len(PODIUM_STYLES)]
                pwin = 1                                       # (wide windows above the shops)
                _urban_prism(mesh, facade_material(pstyle, pwin), "roof_flat", pod, z, z + ph, BAY, bd.fronts or None)
                facades += _facades(pod, z, z + ph, pwin, pstyle, 0, bd.fronts or None)
            else:
                _urban_prism(mesh, wall, "roof_flat", pod, z, z + ph, grid, street_n if grid else None)
                if grid:
                    facades += _facades(pod, z, z + ph, windows, bd.style, variant, street_n)
            base = z + ph
        else:
            base = z
        if bd.kind == "residential":
            _house_balcony(mesh, bd, z)
        if bd.gable and _gable(mesh, bd.footprint, base, top, wall):
            continue
        form, tiers = tower_form(bd, base, top, frng)
        if form == "twist":
            wall, grid = "wall_glass", None                  # a glass tower, its floors' edges show
        if grid and windows != CLASSIC and bd.podium is None and form != "twist" and len(tiers) == 1:
            c = bd.footprint.centroid                   # a two-tone facade: the lowest storeys in another
            h = int(abs(c.x * 5.3 + c.y * 2.9))         # wall (stone or dark tiles), by its place
            if h % 5 < 2 and tiers[0][2] - tiers[0][1] > 4 * BASE_STOREY:
                poly, t0, t1 = tiers[0]
                cut = BASE_STOREY * (1 + h % 2)          # (on a storey line of the facade shader)
                base_style = BASE_STYLES[h % len(BASE_STYLES)]
                _urban_prism(mesh, facade_material(base_style, windows), None, poly, t0, cut, grid, street_n)
                facades += _facades(poly, t0, cut, windows, base_style, variant, street_n)
                tiers = [(poly, cut, t1)]
        if bd.style.startswith("glass") and form != "twist":
            c = bd.footprint.centroid                    # some curtain walls: a slab edge band out of
            if int(abs(c.x * 1.7 + c.y * 3.3)) % 3 == 0:  # the glass every other storey (by its place)
                for poly, t0, t1 in tiers:
                    edge = poly.buffer(0.45, join_style="mitre").difference(poly)
                    y = (math.floor(t0 / (2 * GLASS_STOREY)) + 1) * 2 * GLASS_STOREY     # (on its storey lines)
                    while y < t1 - 1.0:
                        for g in getattr(edge, "geoms", [edge]):
                            mesh.prism("cornice", "cornice", g, y - 0.35, y)
                        y += GLASS_STOREY * 2
        for poly, t0, t1 in tiers:
            _urban_prism(mesh, wall, "roof_flat", poly, t0, t1, grid, street_n if grid else None)
            if grid:
                facades += _facades(poly, t0, t1, windows, bd.style, variant, street_n)
            if form == "twist":
                edge = poly.buffer(0.6, join_style="mitre")      # each floor's slab edge, standing out
                mesh.prism("cornice", "cornice", edge, t1 - 0.45, t1)
        roof, top = tiers[-1][0], tiers[-1][2]
        if bd.kind == "downtown" and form != "twist":
            _crown_sign(mesh, bd, roof, top)
        if bd.podium is not None:                       # the podium's roof: a terrace round the tower
            _terrace(mesh, bd.podium[0], tiers[0][0], z + bd.podium[1], wall,
                     trng.random() < TERRACE_SHARE)
        for (low, _, t1), (up, _, _) in zip(tiers, tiers[1:]):
            if form != "twist":                         # a setback's terraces
                _terrace(mesh, low, up, t1, wall, False)
        _street_details(mesh, bd, z, rng)
        _entrance_canopy(mesh, bd, z)
        if form == "twist":
            continue
        if not bd.gable and bd.kind in ("mixed", "outer", "downtown") and not bd.style.startswith("glass"):
            depth, height = (0.7, 0.9) if grid and windows == CLASSIC else CORNICE   # classic: heavier
            band = roof.buffer(depth, join_style="mitre").difference(roof)
            for g in getattr(band, "geoms", [band]):                 # a cornice under the parapet
                mesh.prism("cornice", "cornice", g, top - height, top)
            c = roof.centroid
            if bd.street is not None and bd.kind != "downtown" and (
                    (grid and windows == CLASSIC) or int(abs(c.x * 4.1 + c.y * 2.3)) % 10 < 1):
                _dentils(mesh, bd, depth, top - height)              # (classic facades and a tenth of the others)
        rim = roof.difference(roof.buffer(-0.35, join_style="mitre"))
        if not rim.is_empty:                                     # parapet, a metal coping on it (笠木)
            for g in getattr(rim, "geoms", [rim]):
                mesh.prism(wall, wall, g, top, top + 0.9)
            cap = roof.buffer(0.04, join_style="mitre").difference(roof.buffer(-0.39, join_style="mitre"))
            for g in getattr(cap, "geoms", [cap]):
                mesh.prism("roof_gutter", "roof_gutter", g, top + 0.9, top + 0.96)
        if form == "crown":                                      # a spire on the crown
            c = roof.centroid
            mesh.box("roof_rooftop", c.x, c.y, 0.0, 0.9, 0.9, top, top + frng.uniform(8.0, 16.0))
            continue
        if roof.area > 250.0:                                    # rooftop equipment
            c = roof.buffer(-4.0)
            for _ in range(rng.randint(1, 3)):
                if c.is_empty:
                    break
                x0, y0, x1, y1 = c.bounds
                px, py = rng.uniform(x0, x1), rng.uniform(y0, y1)
                if c.contains(shapely.Point(px, py)):
                    mesh.box("roof_rooftop", px, py, 0.0, rng.uniform(2.0, 5.0), rng.uniform(2.0, 4.0), top,
                             top + rng.uniform(1.2, 3.0))
        _penthouse(mesh, bd, roof, top, wall)
        _roof_units(mesh, roof, top, qrng)
        if grid and windows == CLASSIC:
            _quoins(mesh, tiers[0][0], z + BASE_STOREY, top - 1.0)
        _roof_billboard(mesh, bd, roof, top)
        _downspouts(mesh, bd, z, top)
        _rear_stairs(mesh, bd, z, top)
    return bikes, aircons, facades, doors, walls


def _street_details(mesh: Builder, bd: Building, z: float, rng: random.Random) -> None:
    """Balconies (apartment blocks), an awning over the shop and signboards on the street side."""
    if bd.street is None:
        return
    a, b = bd.street
    e = b - a
    length = float(np.linalg.norm(e))
    if length < 6.0:
        return
    u = e / length
    out = np.array([u[1], -u[0]])                       # outward (right of a ccw edge)
    yaw = math.atan2(u[1], u[0])
    mid = (a + b) / 2
    if bd.kind in ("mixed", "outer") and bd.style in ("tile", "white", "cream", "concrete") and bd.height <= 45.0 \
            and rng.random() < 0.6:
        w = length - 1.2
        for k in range(1, int(bd.height / STOREY)):
            floor = z + k * STOREY
            c = mid + out * 0.55
            mesh.box("balcony", float(c[0]), float(c[1]), yaw, w, 1.1, floor - 0.18, floor)          # slab
            p = mid + out * 1.07
            mesh.box("balcony", float(p[0]), float(p[1]), yaw, w, 0.08, floor, floor + 1.05)          # parapet
    if bd.kind in ("mixed", "downtown", "outer") and bd.podium is None and rng.random() < 0.55:
        w = length * rng.uniform(0.4, 0.85)
        c = a + u * rng.uniform(0.3, length - w - 0.3 if length - w > 0.6 else 0.3) + u * w / 2 + out * 0.5
        mesh.box(f"awning_{rng.randrange(5)}", float(c[0]), float(c[1]), yaw, w, 1.0, z + 2.32, z + 2.5)    # (under the fascia band)
    if bd.kind in ("mixed", "downtown") and rng.random() < 0.65:
        for _ in range(rng.randint(1, 2)):
            s = rng.uniform(0.8, length - 0.8)
            c = a + u * s + out * 0.45
            h = rng.uniform(2.5, min(7.0, max(bd.height - 5.0, 2.6)))
            mesh.box(f"sign_{rng.randrange(6)}", float(c[0]), float(c[1]), yaw + math.pi / 2, 0.85, 0.25,
                     z + 3.6, z + 3.6 + h)


def _vending(mesh: Builder, bd: Building, z: float, rng: random.Random) -> Optional[Tuple[float, float]]:
    """One to three vending machines side by side against the street side of a building and
    a recycling bin beside them, clear of its door
    (the setback is at least 1 m: they stay off the sidewalk), a lit display in the
    upper half of each front."""
    if rng.random() >= VENDING_SHARE or bd.street is None or bd.kind not in ("mixed", "residential", "outer"):
        return None
    a, b = bd.street
    e = b - a
    length = float(np.linalg.norm(e))
    n = rng.randint(1, 3)
    w, d, h = VENDING
    if length < n * w + 2.6:
        return None
    u = e / length
    out = np.array([u[1], -u[0]])
    yaw = math.atan2(u[1], u[0])
    s0 = rng.uniform(1.0, length - 1.6 - n * w)
    colour = f"vending_{rng.randrange(3)}"
    doors, _ = _doors(bd)                                    # not in front of the door: beside it
    if doors:
        door = float(np.dot(np.array(doors[0][:2]) - a, u))
        span = n * w + 0.6                                   # (the machines and the bin beside them)
        if s0 < door + DOOR_CLEAR and s0 + span > door - DOOR_CLEAR:
            if door + DOOR_CLEAR + span <= length - 1.0:
                s0 = door + DOOR_CLEAR
            elif door - DOOR_CLEAR - span >= 1.0:
                s0 = door - DOOR_CLEAR - span
            else:
                return None
    for k in range(n):
        c = a + u * (s0 + (k + 0.5) * w) + out * (d / 2 + 0.02)
        mesh.box(colour, float(c[0]), float(c[1]), yaw, w - 0.04, d, z, z + h)
        f = c + out * (d / 2 + 0.01)
        mesh.box("sign_vending", float(f[0]), float(f[1]), yaw, w - 0.2, 0.02, z + 0.95, z + 1.6)
    c = a + u * (s0 + n * w + 0.3) + out * 0.27                 # the recycling bin beside them
    mesh.box("recycle_bin", float(c[0]), float(c[1]), yaw, 0.45, 0.45, z, z + 0.9)
    return (s0, s0 + n * w + 0.6)


def _aircons(bd: Building, z: float, rng: random.Random) -> List[list]:
    """Air conditioner outdoor units (室外機) on the street side of some buildings: on
    brackets at storey height on mixed and outer-belt buildings, on the ground against the
    wall of houses. Rows of [x, y, z (the unit's bottom), yaw (it faces outwards)]."""
    if rng.random() >= AIRCON_SHARE or bd.street is None or bd.kind not in ("mixed", "outer", "residential"):
        return []
    a, b = bd.street
    e = b - a
    length = float(np.linalg.norm(e))
    if length < 4.0:
        return []
    u = e / length
    out = np.array([u[1], -u[0]])
    yaw = math.atan2(out[1], out[0])
    rows = []
    if bd.kind == "residential":
        s = rng.uniform(1.0, length - 1.0)
        c = a + u * s + out * 0.3
        return [[round(float(c[0]), 3), round(float(c[1]), 3), round(z, 3), round(yaw, 4)]]
    storeys = max(int(bd.height / STOREY), 1)
    for k in range(1, min(storeys, 8)):
        if rng.random() < 0.5:
            continue
        s = rng.uniform(1.0, length - 1.0)
        c = a + u * s + out * 0.3
        rows.append([round(float(c[0]), 3), round(float(c[1]), 3), round(z + k * STOREY + 0.1, 3), round(yaw, 4)])
    return rows


DOOR_CLEAR = 1.3      # [m] parked bicycles keep this far either side of a door


def _bicycles(bd: Building, rng: random.Random, taken: Optional[Tuple[float, float]]) -> List[list]:
    """A row of 2-6 parked bicycles against the street side of some mixed and residential
    buildings, clear of their vending machines and doors: across the wall where the setback is deep
    enough (houses: 2 m), else along it. Rows of [x, y, yaw] (map frame; yaw: the
    bicycle's front)."""
    if rng.random() >= BIKE_SHARE or bd.street is None or bd.kind not in ("mixed", "residential"):
        return []
    a, b = bd.street
    e = b - a
    length = float(np.linalg.norm(e))
    n = rng.randint(2, 6)
    across = bd.kind == "residential"
    pitch = 0.6 if across else 1.85
    if length < n * pitch + 2.0:
        return []
    u = e / length
    out = np.array([u[1], -u[0]])
    s0 = rng.uniform(1.0, length - 1.0 - n * pitch)
    if taken is not None and s0 < taken[1] and s0 + n * pitch > taken[0]:
        return []                                            # where the vending machines stand
    doors, _ = _doors(bd)                                    # not in front of the door: beside it
    if doors:
        door = float(np.dot(np.array(doors[0][:2]) - a, u))
        if s0 < door + DOOR_CLEAR and s0 + n * pitch > door - DOOR_CLEAR:
            if door + DOOR_CLEAR + n * pitch <= length - 1.0:
                s0 = door + DOOR_CLEAR
            elif door - DOOR_CLEAR - n * pitch >= 1.0:
                s0 = door - DOOR_CLEAR - n * pitch
            else:
                return []
            if taken is not None and s0 < taken[1] and s0 + n * pitch > taken[0]:
                return []
    yaw_wall = math.atan2(-out[1], -out[0])                  # front towards the wall
    yaw_along = math.atan2(u[1], u[0])
    rows = []
    for k in range(n):
        c = a + u * (s0 + (k + 0.5) * pitch) + out * (0.9 if across else 0.4)
        yaw = (yaw_wall if across else yaw_along) + rng.uniform(-0.12, 0.12)
        rows.append([round(float(c[0]), 3), round(float(c[1]), 3), round(yaw, 3)])
    return rows


AERIAL_SHARE = 0.4               # share of the gable roofs with a TV aerial (八木アンテナ) on the ridge


def _aerial(mesh: Builder, at: np.ndarray, ridge: float, along: np.ndarray) -> None:
    """A TV aerial on the ridge at ``at``: a mast and a Yagi boom with its elements across it."""
    x, y = float(at[0]), float(at[1])
    mesh.box("roof_steel", x, y, 0.0, 0.06, 0.06, ridge, ridge + 1.6)                   # the mast
    yaw = math.atan2(along[1], along[0])
    mesh.box("roof_steel", x, y, yaw, 1.4, 0.04, ridge + 1.44, ridge + 1.48)          # the boom
    for k in range(6):                                                                  # its elements
        p = at + along * (-0.6 + 0.24 * k)
        mesh.box("roof_steel", float(p[0]), float(p[1]), yaw + math.pi / 2, 0.5 - 0.04 * k, 0.025,
                 ridge + 1.45, ridge + 1.475)


SOLAR_SHARE = 0.25                # share of the gable roofs with solar panels (on their south slope)
SOLAR_GRID = (4, 2, 0.06)         # panels along the ridge, up the slope, the gap between them [m]


def _solar_panels(mesh: Builder, q: np.ndarray, n: np.ndarray) -> None:
    """A grid of panels on a roof slope ``q`` (eave corners, then ridge corners), clear of its
    edges, a few centimetres over the tiles."""
    if q[0][2] > q[3][2]:                                       # (eave corners first)
        q = q[[3, 2, 1, 0]]
    def at(u: float, v: float) -> np.ndarray:                   # u along the ridge, v up the slope
        low = q[0] + (q[1] - q[0]) * u
        high = q[3] + (q[2] - q[3]) * u
        return low + (high - low) * v + n * 0.07
    nu, nv, gap = SOLAR_GRID
    span_u, span_v = float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[3] - q[0]))
    gu, gv = gap / max(span_u, 1e-6), gap / max(span_v, 1e-6)
    u0, u1, v0, v1 = 0.15, 0.85, 0.22, 0.88
    for i in range(nu):
        for j in range(nv):
            a0, a1 = u0 + (u1 - u0) * i / nu + gu / 2, u0 + (u1 - u0) * (i + 1) / nu - gu / 2
            b0, b1 = v0 + (v1 - v0) * j / nv + gv / 2, v0 + (v1 - v0) * (j + 1) / nv - gv / 2
            panel = np.array([at(a0, b0), at(a1, b0), at(a1, b1), at(a0, b1)])
            tris = np.array([[0, 1, 2], [0, 2, 3]])
            if np.dot(np.cross(panel[1] - panel[0], panel[3] - panel[0]), n) < 0:
                tris = tris[:, ::-1]
            mesh.add("solar_panel", panel, tris, np.tile(n, (4, 1)), np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))


def _gable(mesh: Builder, fp: shapely.Polygon, base: float, top: float, wall: str) -> bool:
    """A gable roof over a rectangular footprint: walls to the eaves, the ridge along
    the long side. False if the footprint is not a rectangle."""
    rect = fp.minimum_rotated_rectangle
    if fp.area < 0.97 * rect.area:
        return False
    c = np.asarray(rect.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    if np.linalg.norm(e0) < np.linalg.norm(e1):
        c = np.roll(c, -1, axis=0)
        e0, e1 = c[1] - c[0], c[2] - c[1]
    short = float(np.linalg.norm(e1))
    rise = 0.29 * short
    eave = top - rise * 0.5
    mesh.prism(wall, None, shapely.Polygon(c), base, eave)
    m0, m1 = (c[0] + c[3]) / 2, (c[1] + c[2]) / 2                 # ridge ends
    ridge = eave + rise
    p = lambda xy, h: [float(xy[0]), float(xy[1]), h]            # noqa: E731
    ue = e0 / np.linalg.norm(e0)                                 # along the ridge
    uc = e1 / short                                              # across it (c[0]-c[1] side to c[2]-c[3])
    low = eave - EAVE * rise / (short / 2)                       # the eaves' edge, on the slope's plane
    centre = np.mean(c, axis=0)
    roof = TILE_ROOFS[int(abs(centre[0] * 7.31 + centre[1] * 3.17)) % len(TILE_ROOFS)]
    solar = int(abs(centre[0] * 2.93 + centre[1] * 5.71)) % 100 < SOLAR_SHARE * 100     # (by its place)
    slopes = [[p(c[0] - uc * EAVE - ue * VERGE, low), p(c[1] - uc * EAVE + ue * VERGE, low),
               p(m1 + ue * VERGE, ridge), p(m0 - ue * VERGE, ridge)],
              [p(c[2] + uc * EAVE + ue * VERGE, low), p(c[3] + uc * EAVE - ue * VERGE, low),
               p(m0 - ue * VERGE, ridge), p(m1 + ue * VERGE, ridge)]]
    for q in slopes:
        q = np.array(q)
        n = np.cross(q[1] - q[0], q[3] - q[0])
        n /= np.linalg.norm(n)
        if n[2] < 0:
            q = q[::-1]
            n = -n
        mesh.add(roof, q, np.array([[0, 1, 2], [0, 2, 3]]), np.tile(n, (4, 1)), q[:, :2])
        if solar and n[1] < 0.0:                                 # solar panels on the south slope
            _solar_panels(mesh, q, n)
        under = q - np.array([0.0, 0.0, SOFFIT])                 # the underside, seen from the street
        mesh.add("balcony", under[::-1], np.array([[0, 1, 2], [0, 2, 3]]), np.tile(-n, (4, 1)), under[::-1, :2])
        for i in range(4):                                       # the roof's edges (fascia boards)
            a, b = q[i], q[(i + 1) % 4]
            side = np.array([a, b, b - [0, 0, SOFFIT], a - [0, 0, SOFFIT]])
            sn = np.cross(side[1] - side[0], side[3] - side[0])
            if np.linalg.norm(sn) < 1e-9:
                continue
            sn /= np.linalg.norm(sn)
            mid = (a + b) / 2
            if np.dot(sn[:2], mid[:2] - centre) < 0:
                side, sn = side[::-1], -sn
            mesh.add("balcony", side, np.array([[0, 1, 2], [0, 2, 3]]), np.tile(sn, (4, 1)), side[:, [0, 2]])
    if int(abs(centre[0] * 6.1 + centre[1] * 1.9)) % 100 < AERIAL_SHARE * 100:   # a TV aerial by one gable end
        _aerial(mesh, m0 + (m1 - m0) * 0.15, ridge, ue)
    for k, (e0, e1) in enumerate(((c[0], c[1]), (c[2], c[3]))):        # gutters along both eaves (軒樋)
        out_dir = -uc if k == 0 else uc
        g0 = e0 + out_dir * (EAVE + 0.06)
        g1 = e1 + out_dir * (EAVE + 0.06)
        mid = (g0 + g1) / 2
        gl = float(np.linalg.norm(g1 - g0)) + 2 * VERGE
        mesh.box("roof_gutter", float(mid[0]), float(mid[1]), math.atan2(ue[1], ue[0]), gl, 0.12,
                 low - SOFFIT - 0.1, low - SOFFIT + 0.02)
        corner = e1 if k == 0 else e0                                    # a rain pipe down one corner: from
        along = -ue * 0.25                                               # the gutter back to the wall, then
        top = low - SOFFIT - 0.15                                        # down the wall to the ground
        wall_p = corner + along + out_dir * 0.08
        gut_p = corner + along + out_dir * (EAVE + 0.06)
        link = (wall_p + gut_p) / 2
        mesh.box("roof_gutter", float(link[0]), float(link[1]), math.atan2(out_dir[1], out_dir[0]),
                 float(np.linalg.norm(gut_p - wall_p)) + 0.07, 0.07, top - 0.07, top)
        mesh.box("roof_gutter", float(wall_p[0]), float(wall_p[1]), 0.0, 0.07, 0.07, base, top)
    for a, b, m in ((c[1], c[2], m1), (c[3], c[0], m0)):        # gable ends
        t = np.array([p(a, eave), p(b, eave), p(m, ridge)])
        n = np.cross(t[1] - t[0], t[2] - t[0])
        n /= np.linalg.norm(n)
        centre = np.mean(c, axis=0)
        if np.dot(n[:2], np.asarray(m) - centre) < 0:
            t = t[[0, 2, 1]]
            n = -n
        uv = np.array([[0.0, eave], [math.dist(a, b), eave], [math.dist(a, b) / 2, ridge]])
        mesh.add(wall, t, np.array([[0, 1, 2]]), np.tile(n, (3, 1)), uv)
    return True
