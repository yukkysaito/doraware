"""Terrain conditioning under the roads of a ``plateau`` world.

The DEM (4 m grid) turns kerbs, walls and banks beside a road into slopes across it and
runs over tunnels. Before the road heights are placed (``elevation.RoadHeights``), the
terrain under the roads is conditioned: measured surfaces at grade are burnt in, roads
through tunnels and underpasses are carved, the rest is smoothed and the terrain under
bridges lowered. The measured decks (measured roads leaving the terrain) are decided on
the DEM before any of it. Each function adds its notes and returns whether it estimated
something (the world's terrain then has estimated parts).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import shapely
from shapely import STRtree

from doraware.worlds.plugins.plateau.citygml import CityObject
from doraware.worlds.plugins.plateau.elevation import ElevationParams, inside_road
from doraware.worlds.plugins.plateau.roads import RoadSurface
from doraware.worlds.plugins.plateau.terrain import HeightField


def condition_terrain(terrain: HeightField, roads: List[RoadSurface], owners: Sequence[CityObject],
                      raw: Dict[int, list], notes: List[str], *, datum: float, elevation: ElevationParams,
                      smoothing: float, level: bool) -> Tuple[set, bool]:
    """The terrain under the roads (tunnels carved, measured surfaces burnt in, the rest
    smoothed); not the ``level`` ground without a DEM. Returns the measured decks, decided
    on the DEM before (RoadHeights), and whether the terrain was estimated somewhere."""
    decks = measured_decks(terrain, raw, datum, elevation.measured_deck)
    estimated = False
    if not level:
        estimated |= carve_passages(terrain, roads, owners, elevation, notes)
        estimated |= smooth_roads(terrain, roads, owners, decks, notes, datum=datum, elevation=elevation,
                                  smoothing=smoothing)
    return decks, estimated


def measured_decks(terrain: HeightField, raw: Dict[int, list], datum: float, measured_deck: float) -> set:
    """Measured roads that rise more than ``measured_deck`` (``elevation.measured_deck``)
    above the DEM somewhere: decks that keep their measured heights (RoadHeights). Decided
    once, on the DEM before it is conditioned under the roads (which would move the line)."""
    out = set()
    for i, rings in raw.items():
        m = np.concatenate(rings)
        if len(m) >= 3 and float(np.max(m[:, 2] - datum - terrain.sample(m[:, 0], m[:, 1]))) > measured_deck:
            out.add(i)
    return out


def carve_passages(terrain: HeightField, roads: List[RoadSurface], owners: Sequence[CityObject],
                   elevation: ElevationParams, notes: List[str]) -> bool:
    """Roads through tunnels and underpasses (``elevation.passage_sections``): the DEM
    is the surface above them (a railway embankment), so a road there would climb over
    it. The terrain along them is lowered to the heights of the roads at their ends
    (inverse distance; only lowered), an open cut where the data has no tunnel. Touching
    passage roads are one passage (PLATEAU splits roads); one that does not meet roads at
    grade at both of its ends (two joints on opposite sides of its centre) is not carved;
    bridges, viaducts and expressways are not ends (they are not at the terrain under them),
    and an expressway section in a tunnel is not carved. An estimate: noted (returns
    whether anything was carved)."""
    sections = elevation.passage_sections
    carved = 0
    footprints = {}
    for r in roads:
        footprints.setdefault(r.owner, []).append(r.poly)
    others = [(i, shapely.union_all(p)) for i, p in footprints.items() if owners[i].section not in sections]
    tree = STRtree([g for _, g in others])
    e = elevation
    lifted = {i for i, o in enumerate(owners)
              if o.function in e.expressway_functions or o.section in e.viaduct_sections + e.bridge_sections}
    gx, gy = terrain.points()
    under = one_end = 0
    passages = [(i, shapely.union_all(p)) for i, p in footprints.items()
                if owners[i].section in sections and i not in lifted]   # (an expressway in a tunnel:
    skipped = sum(1 for i in footprints if owners[i].section in sections and i in lifted)   # its own height)
    parent = list(range(len(passages)))               # touching passage roads: one passage

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    ptree = STRtree([g for _, g in passages])
    for k, (_, g) in enumerate(passages):
        for m in ptree.query(g.buffer(1.0)):
            parent[root(int(m))] = root(k)
    groups: Dict[int, list] = {}
    for k in range(len(passages)):
        groups.setdefault(root(k), []).append(k)
    for members in groups.values():
        g = shapely.union_all([passages[k][1] for k in members])
        ends, over, contacts = [], [], []
        for k in tree.query(g.buffer(1.0)):
            j, h = others[k]
            if g.intersection(h).area >= 1.0:         # a road over it (at grade on the embankment): kept
                if j not in lifted:
                    over.append(h.buffer(terrain.res))
                continue
            if j in lifted:                           # a bridge / viaduct / expressway is not at the
                continue                              # terrain under it: not an end to cut down to
            contact = g.boundary.intersection(h.buffer(1.0))
            if contact.is_empty or contact.length >= elevation.end_contact:
                continue
            pts = shapely.get_coordinates(shapely.segmentize(contact, 2.0))
            q = inside_road(h, pts)
            ends += [(x, y, float(z)) for (x, y), z in zip(pts, terrain.sample(q[:, 0], q[:, 1]))]
            contacts.append(contact)
        mid = np.asarray(g.centroid.coords[0])         # its ends: two joints on opposite sides of it
        v = [np.asarray(p.centroid.coords[0]) - mid for c in contacts   # (more than 90 degrees apart;
             for p in shapely.get_parts(c)]           # each part: one road may touch both ends)
        if not any(float(np.dot(p, q)) < 0.0 for k, p in enumerate(v) for q in v[k + 1:]):   # seen from
            one_end += len(members)                   # its centre; lanes or carriageways side by side at
            continue                                  # one end are on one side): a dead end, no cut
        a = np.asarray(ends)
        area = g.buffer(terrain.res)
        if over:                                      # the passage stays under it (drawn over it, noted)
            area = area.difference(shapely.union_all(over))
            under += len(members)
            if area.is_empty:                         # wholly under that road: nothing to cut
                continue
        iy, ix = terrain.cells(*np.asarray(area.bounds)[[0, 2, 1, 3]])
        sl = (slice(iy.start, iy.stop + 1), slice(ix.start, ix.stop + 1))
        m = shapely.contains_xy(area, gx[sl], gy[sl])
        px, py = gx[sl][m], gy[sl][m]
        d2 = (px[:, None] - a[None, :, 0]) ** 2 + (py[:, None] - a[None, :, 1]) ** 2
        w = 1.0 / np.sqrt(np.maximum(d2, 1e-6))        # power 1: linear between two ends
        target = (w * a[None, :, 2]).sum(1) / w.sum(1)
        z = terrain.z[sl]
        z[m] = np.minimum(z[m], target)
        terrain.z[sl] = z
        carved += len(members)
    if carved:
        notes.append(f"ESTIMATED: {carved} roads through tunnels / underpasses (sectionType "
                     f"{', '.join(sections)}) are carved through the terrain to the heights of the roads at their "
                     "ends (an open cut: the DEM is the surface above them, the data has no tunnel).")
    if under:
        notes.append(f"{under} tunnel / underpass roads pass under a road at grade, which is kept: there they run "
                     "over the terrain "
                     "(no tunnel geometry).")
    if skipped:
        notes.append(f"{skipped} tunnel / underpass roads are expressway sections: not carved (they have their "
                     "own estimated height).")
    if one_end:
        notes.append(f"{one_end} tunnel / underpass roads meet roads at grade at one end only: not carved "
                     "(they run over the terrain).")
    return carved > 0


def smooth_roads(terrain: HeightField, roads: List[RoadSurface], owners: Sequence[CityObject], decks: set,
                 notes: List[str], *, datum: float, elevation: ElevationParams, smoothing: float) -> bool:
    """The DEM under the roads at grade. Where a road surface has measured heights (LOD3)
    at grade (within ``elevation.measured_deck`` of the DEM), the terrain takes them
    (each surface its own heights): the data, also of a sunken street beside a road at
    another level. Elsewhere it is smoothed: a normalised Gaussian of ``smoothing``
    (``terrain.road_smoothing``) over the grid points on the roads (not those beside them),
    applied to the grid points within one grid step of a road; on a 4 m grid the DEM
    turns kerbs, walls and banks beside a road into slopes across it. The measured
    points are not moved, nor are the surfaces of measured ``decks`` that leave the
    terrain part of it (cells near other roads may still be). Under bridges the terrain
    is lowered towards the result (never raised). Grid points more than a grid step from
    a road are unchanged (closer ones, under building edges and plots beside the road,
    are part of the smoothing). Estimates: noted (returns whether there were any)."""
    sigma = smoothing                                 # 0: no smoothing (nor lowering under bridges)
    if not roads:
        return False
    e = elevation
    estimated = False
    lifted = {i for i, o in enumerate(owners)
              if o.function in e.expressway_functions or o.section in e.viaduct_sections + e.bridge_sections}
    gx, gy = terrain.points()
    inside = np.zeros(terrain.z.shape, bool)          # changed: within a grid step of a road
    on_road = np.zeros(terrain.z.shape, bool)         # averaged: the points on the roads
    sums = np.zeros(terrain.z.shape)                  # measured surfaces at grade: their heights
    count = np.zeros(terrain.z.shape)
    bridges = []
    for r in roads:
        if r.owner in lifted:
            if owners[r.owner].section in e.bridge_sections and owners[r.owner].function not in e.expressway_functions:
                bridges.append(r.poly)
            continue
        iy, ix = terrain.cells(*np.asarray(r.poly.buffer(terrain.res).bounds)[[0, 2, 1, 3]])
        sl = (slice(iy.start, iy.stop + 1), slice(ix.start, ix.stop + 1))
        if r.ring is not None and len(r.ring) >= 3:
            zr = r.ring[:, 2] - datum
            dz = zr - terrain.sample(r.ring[:, 0], r.ring[:, 1])
            if r.owner in decks and np.any(np.abs(dz) > e.measured_deck):   # a deck's surface off the
                continue                              # terrain: not pulled up over (or down to) it
            if np.all(np.abs(dz) <= e.measured_deck):  # at grade: the terrain takes its own heights
                m = shapely.contains_xy(r.poly, gx[sl], gy[sl])
                if m.any():
                    sums[sl][m] += _ring_heights(np.column_stack([r.ring[:, :2], zr]), gx[sl][m], gy[sl][m])
                    count[sl][m] += 1.0
        inside[sl] |= shapely.contains_xy(r.poly.buffer(terrain.res), gx[sl], gy[sl])
        on_road[sl] |= shapely.contains_xy(r.poly, gx[sl], gy[sl])
    measured = count > 0                              # (a point on two surfaces: their mean)
    terrain.z[measured] = sums[measured] / count[measured]
    if measured.any():
        notes.append(f"The terrain under {int(measured.sum())} grid points of roads at grade takes their measured "
                     "(LOD3) heights.")
    if sigma <= 0.0:
        return estimated
    before = terrain.z.copy()
    moved = terrain.smooth_within(inside & ~measured, sigma, source=on_road)
    shift = np.abs(terrain.z - before)[inside & ~measured]
    p99 = float(np.percentile(shift, 99)) if shift.size else 0.0
    if moved > 0.0:
        notes.append(f"ESTIMATED: the terrain under the other roads at grade is smoothed over {sigma:g} m (the DEM "
                     f"grid makes kerbs, walls and banks beside a road slopes across it); it moved by up to "
                     f"{moved:.1f} m, 99 % of the points by less than {p99:.1f} m (embankments and sunken streets "
                     "beside a road are partly levelled with it).")
        estimated = True
    if bridges:                                       # under a bridge: its abutments take the smoothed
        under = shapely.contains_xy(shapely.union_all(bridges), gx, gy) & ~inside & ~measured   # roads,
        if under.any():                               # the DEM under its ends must not stand above them
            before = terrain.z.copy()                 # (only lowered: a river bed stays)
            terrain.smooth_within(under, sigma, source=on_road)
            terrain.z[under] = np.minimum(terrain.z[under], before[under])
            drop = (before - terrain.z)[under]
            if np.any(drop > 0.0):
                notes.append(f"ESTIMATED: the terrain under bridges is lowered towards the smoothed roads at grade "
                             f"on {int(np.sum(drop > 0.0))} grid points, by up to {float(drop.max()):.1f} m (it "
                             "is hidden under the deck, which would otherwise stand below it near its ends).")
                estimated = True
    return estimated


def _ring_heights(ring: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Heights of a measured surface (3D ring, map x, y, T.P. z) at points inside it."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    try:
        z = LinearNDInterpolator(ring[:, :2], ring[:, 2])(x, y)
    except Exception:                                    # collinear vertices
        z = np.full(len(x), np.nan)
    bad = np.isnan(z)
    if bad.any():
        z[bad] = NearestNDInterpolator(ring[:, :2], ring[:, 2])(x[bad], y[bad])
    return z
