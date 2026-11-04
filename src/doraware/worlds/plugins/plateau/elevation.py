"""Heights of road surfaces: terrain, bridges, and *estimated* elevated roads.

PLATEAU road surfaces are 2D by specification (heights 0, 3D都市モデル整備のため
の測量マニュアル), so their heights have to be placed:

* roads whose data has **measured** heights (LOD3 of some cities, e.g. Shinjuku)
  keep them, as a whole (all their surfaces), if somewhere they rise more than
  ``measured_deck`` above the terrain (decks, ramps); the others are at grade;
* ordinary roads lie on the terrain (the DEM height field);
* **bridges** (``sectionType`` 3, 橋梁) span rivers, canals and roads whose
  DEM is below the road: the deck takes the height of the roads it connects to
  at its abutments (inverse-distance weighted), not the river bed. Where a
  bridge crosses over a road at grade (overlap in plan, deck more than
  ``crossing_step`` above it) it is raised to ``crossing_clearance`` above that
  road (the 4.5 m clearance of 道路構造令 第12条 plus the deck), coming down
  at ``grade`` towards the abutments: the DEM smooths the embankments, so the
  interpolated deck would be too low;
* **elevated roads** are not in the data as heights, only as attributes. Roads
  whose function is an urban expressway (``function`` 5, 都市高速道路, e.g. the
  Shuto Expressway, which is elevated in the built-in areas) are placed
  ``expressway_height`` above the terrain over their whole length; roads with
  ``sectionType`` 2 (高架橋) are placed ``overpass_height`` above it and come
  down at a constant ``grade`` to the ends where they meet roads at grade
  end-on (a shared boundary shorter than ``end_contact``, no overlap: a road
  that overlaps in plan passes under or over). These heights are **estimates**;
  on/off ramps of expressways cannot be identified in the data and stay at
  ground level.

Pure functions of the data and the parameters: the same input always gives
the same heights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from shapely import STRtree

from doraware.worlds.plugins.plateau.terrain import HeightField

GROUND, BRIDGE, EXPRESSWAY, OVERPASS, MEASURED = "ground", "bridge", "expressway", "overpass", "measured"
JUNCTION_BLEND = 15.0     # [m] a deck that overlaps a road right at its end comes down to it over this distance


@dataclass
class ElevationParams:
    expressway_functions: Tuple[str, ...] = ("5",)   # Road_function: 都市高速道路 (Shinjuku 2023 codelist;
                                                     # Ota 2023 uses the code but its codelist omits it)
    viaduct_sections: Tuple[str, ...] = ("2",)       # RoadStructureAttribute_sectionType: 高架橋
    bridge_sections: Tuple[str, ...] = ("3",)        # 橋梁
    expressway_height: float = 12.0                  # [m] above the terrain (estimate)
    overpass_height: float = 7.0                     # [m] above the terrain (estimate)
    grade: float = 0.06                              # ramp grade at the ends of overpasses
    max_grade: float = 0.12                          # steepest ramp to clear a road; steeper: a junction instead
    end_contact: float = 20.0                        # [m] a shared boundary shorter than this joins end-on
    measured_deck: float = 1.0                       # [m] a measured road rising this far above the terrain is a deck
    crossing_step: float = 0.5                       # [m] a bridge this far above a road it overlaps crosses it
    crossing_clearance: float = 5.5                  # [m] bridge surface above a road it crosses (4.5 + deck)

    @staticmethod
    def parse(d: Optional[dict]) -> "ElevationParams":
        d = dict(d or {})
        known = set(ElevationParams.__dataclass_fields__)
        if set(d) - known:
            raise ValueError(f"plateau elevation: unknown parameters {sorted(set(d) - known)}")
        for k in ("expressway_functions", "viaduct_sections", "bridge_sections"):
            if k in d:
                d[k] = tuple(str(v) for v in d[k])
        for k in ("expressway_height", "overpass_height", "grade", "max_grade", "end_contact", "measured_deck",
                  "crossing_step",
                  "crossing_clearance"):
            if k in d:
                d[k] = float(d[k])
        return ElevationParams(**d)


@dataclass
class RoadLevel:
    kind: str
    contacts: Optional[shapely.Geometry] = None       # overpass: end contacts; bridge: abutments
    abutments: List[Tuple[float, float, float]] = field(default_factory=list)
    crossing: Optional[shapely.Geometry] = None       # bridge: where it crosses over roads at grade
    lift: float = 0.0                                 # bridge: raise over the crossing [m]
    slope: float = 0.0                                # ramp slope (viaduct ends, lifted bridge)
    junction: Optional[shapely.Geometry] = None       # bridge: a road it overlaps at its end, met at its height
    anchors: Optional[shapely.Geometry] = None        # bridge: where a lift must be zero (ends, level junctions)
    surface: Optional[LinearNDInterpolator] = None    # measured: heights of the road's own vertices
    nearest: Optional[NearestNDInterpolator] = None


class RoadHeights:
    """``z(i, xy)``: heights [m, same datum as the field] of points of road ``i``.

    ``measured``: per road, its surface vertices (n, 3: map x, y, z on the
    field's datum) if the data has real heights, else None."""

    def __init__(self, functions: Sequence[str], sections: Sequence[str], footprints: Sequence[shapely.Geometry],
                 terrain: HeightField, params: ElevationParams, ids: Sequence[str] = (),
                 measured: Optional[Sequence[Optional[np.ndarray]]] = None):
        self.t, self.p = terrain, params
        self.ids = list(ids)                              # gml:id per road (names of barriers)
        self.levels: List[RoadLevel] = []
        measured = list(measured) if measured is not None else [None] * len(functions)
        for fn, sec, m in zip(functions, sections, measured):
            if m is not None:
                lv = RoadLevel(GROUND)
                above = m[:, 2] - terrain.sample(m[:, 0], m[:, 1])
                if len(m) >= 3 and float(above.max()) > params.measured_deck:
                    lv.kind = MEASURED
                    lv.nearest = NearestNDInterpolator(m[:, :2], m[:, 2])
                    try:
                        lv.surface = LinearNDInterpolator(m[:, :2], m[:, 2])
                    except Exception:                      # collinear / degenerate vertices: nearest only
                        lv.surface = None
                self.levels.append(lv)
                continue
            if fn in params.expressway_functions:
                kind = EXPRESSWAY
            elif sec in params.viaduct_sections:
                kind = OVERPASS
            elif sec in params.bridge_sections:
                kind = BRIDGE
            else:
                kind = GROUND
            self.levels.append(RoadLevel(kind))
        self.unsupported = 0                              # bridge roads without a road at their ends (at grade)
        self.steep = 0                                    # ramps steeper than `grade` to clear a road below
        self.junctions = 0                                # decks over a road right at their end: brought down to it
        self._fp = list(footprints)
        self._tree = STRtree(self._fp)
        for i, lv in enumerate(self.levels):
            if lv.kind == OVERPASS:
                lv.contacts = self._contacts(self._fp[i], {i}, end_on=True)
                self._overpass_clearance(i, lv)
        for group in self._bridge_groups():
            self._make_bridge(group)

    # ------------------------------------------------------------------ construction
    def _contacts(self, g: shapely.Geometry, members: set, end_on: bool) -> Optional[shapely.Geometry]:
        """Where ``g`` (the footprint of ``members``) joins roads at grade: the shared
        boundary (1 m tolerance for gaps in the data), not where they overlap (another
        level); ``end_on``: only joints shorter than ``end_contact`` (not roads alongside)."""
        touching = []
        for j in self._tree.query(g.buffer(1.0)):
            if int(j) in members or self.levels[j].kind != GROUND:
                continue
            h = self._fp[j]
            if g.intersection(h).area >= 1.0:
                continue
            contact = g.boundary.intersection(h.buffer(1.0))
            if contact.is_empty or (end_on and contact.length >= self.p.end_contact):
                continue
            touching.append(contact)
        return shapely.union_all(touching) if touching else None

    def _crossed(self, g: shapely.Geometry, members: set, deck,
                 level: Optional[list] = None) -> Optional[shapely.Geometry]:
        """The parts of the roads at grade that ``g`` overlaps in plan while the deck
        (``deck(xy)``: heights) is more than ``crossing_step`` above them there (a
        junction at the same level is not a crossing; those overlaps go to ``level``)."""
        out = []
        for j in self._tree.query(g):
            if int(j) in members or self.levels[j].kind != GROUND:
                continue
            x = g.intersection(self._fp[j])
            if x.area < 1.0:
                continue
            pts = _outline(x)
            if float(np.max(deck(pts) - self.t.sample(pts[:, 0], pts[:, 1]))) > self.p.crossing_step:
                out.append(x)
            elif level is not None:
                level.append(x)
        return shapely.union_all(out) if out else None

    def _overpass_clearance(self, i: int, lv: RoadLevel) -> None:
        """A viaduct is ``crossing_clearance`` above the roads it crosses: its ramp
        from a near end is made steeper than ``grade`` if needed."""
        lv.slope = self.p.grade
        if lv.contacts is None:
            return
        cross = self._crossed(self._fp[i], {i}, lambda xy: self.z(i, xy))
        if cross is None:
            return
        d = float(shapely.distance(cross, lv.contacts))
        if self.p.crossing_clearance > self.p.max_grade * d:   # over a road at its end: it comes down to it there
            lv.contacts = shapely.union_all([lv.contacts, cross])
            self.junctions += 1
            return
        if self.p.crossing_clearance / d > lv.slope:
            lv.slope = self.p.crossing_clearance / d
            self.steep += 1

    def _bridge_groups(self) -> List[List[int]]:
        """Bridge roads that touch each other are one bridge (PLATEAU splits roads)."""
        idx = [i for i, lv in enumerate(self.levels) if lv.kind == BRIDGE]
        parent = {i: i for i in idx}

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in idx:
            for j in self._tree.query(self._fp[i].buffer(1.0)):
                j = int(j)
                if j in parent and j != i and self._fp[i].distance(self._fp[j]) <= 1.0:
                    parent[root(i)] = root(j)
        groups: Dict[int, List[int]] = {}
        for i in idx:
            groups.setdefault(root(i), []).append(i)
        return [sorted(g) for g in sorted(groups.values())]

    def _make_bridge(self, group: List[int]) -> None:
        """One bridge (``group`` of roads): it spans between the heights of the roads at
        grade at its ends (abutments), and is lifted over roads it crosses, ramping from
        zero at the abutments."""
        g = shapely.union_all([self._fp[i] for i in group])
        members = set(group)
        contacts = self._contacts(g, members, end_on=False)
        if contacts is None:                              # no road at grade at its ends: nothing to span
            for i in group:
                self.levels[i].kind = GROUND
            self.unsupported += len(group)
            return
        pts = shapely.get_coordinates(shapely.segmentize(contacts, 2.0))
        b = RoadLevel(BRIDGE, contacts=contacts, slope=self.p.grade,
                      abutments=[(float(x), float(y), float(self.t.sample(x, y))) for x, y in pts])
        level: list = []
        cross = self._crossed(g, members, lambda xy: _idw(b, xy), level)
        if cross is not None:
            q = _outline(cross)
            need = float(np.max(self.t.sample(q[:, 0], q[:, 1]) + self.p.crossing_clearance - _idw(b, q)))
            b.anchors = shapely.union_all([contacts] + level)     # the lift is zero at the ends and at level junctions
            d = float(shapely.distance(cross, b.anchors))
            if need > 0.0 and need > self.p.max_grade * d:   # over a road at its end: down to it there
                b.junction = cross
                self.junctions += len(group)
            elif need > 0.0:
                b.crossing, b.lift, b.slope = cross, need, max(self.p.grade, need / d)
                if b.slope > self.p.grade:
                    self.steep += len(group)
        for i in group:                                   # the members share the bridge's shape
            lv = self.levels[i]
            lv.contacts, lv.abutments, lv.crossing, lv.lift, lv.slope, lv.junction, lv.anchors = (
                b.contacts, b.abutments, b.crossing, b.lift, b.slope, b.junction, b.anchors)

    def kinds(self) -> List[str]:
        return [lv.kind for lv in self.levels]

    def z(self, i: int, xy: np.ndarray) -> np.ndarray:
        lv, xy = self.levels[i], np.asarray(xy, float).reshape(-1, 2)
        ground = self.t.sample(xy[:, 0], xy[:, 1])
        if lv.kind == EXPRESSWAY:
            return ground + self.p.expressway_height
        if lv.kind == OVERPASS:
            if lv.contacts is None:
                return ground + self.p.overpass_height
            d = shapely.distance(shapely.points(xy), lv.contacts)
            return ground + np.minimum(self.p.overpass_height, lv.slope * d)
        if lv.kind == MEASURED:
            z = lv.surface(xy) if lv.surface is not None else np.full(len(xy), np.nan)
            bad = np.isnan(z)
            if bad.any():
                z[bad] = lv.nearest(xy[bad])
            return z
        if lv.kind == BRIDGE:
            z = _idw(lv, xy)
            if lv.crossing is not None:                   # up from the abutments, the full lift over the crossing
                d_cross = shapely.distance(shapely.points(xy), lv.crossing)
                d_abut = shapely.distance(shapely.points(xy), lv.anchors)
                z = z + np.clip(np.minimum(lv.lift - self.p.grade * d_cross, lv.slope * d_abut), 0.0, None)
            if lv.junction is not None:                   # blends into the terrain over JUNCTION_BLEND
                w = np.clip(shapely.distance(shapely.points(xy), lv.junction) / JUNCTION_BLEND, 0.0, 1.0)
                z = w * z + (1.0 - w) * ground
            return z
        return ground

    def crossings(self) -> int:
        """Bridges raised over the roads they cross."""
        return sum(lv.crossing is not None for lv in self.levels)

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for lv in self.levels:
            out[lv.kind] = out.get(lv.kind, 0) + 1
        return out


def _idw(lv: RoadLevel, xy: np.ndarray) -> np.ndarray:
    """Inverse-distance weighted height of the bridge's abutments at ``xy``."""
    a = np.asarray(lv.abutments)
    xy = np.asarray(xy, float).reshape(-1, 2)
    d2 = (xy[:, None, 0] - a[None, :, 0]) ** 2 + (xy[:, None, 1] - a[None, :, 1]) ** 2
    w = 1.0 / np.maximum(d2, 1e-6)
    return (w * a[None, :, 2]).sum(axis=1) / w.sum(axis=1)


def _outline(g: shapely.Geometry) -> np.ndarray:
    """Points along the boundary of ``g`` (2 m apart) and one inside it."""
    rp = g.representative_point()
    return np.vstack([shapely.get_coordinates(shapely.segmentize(g.boundary, 2.0)), [[rp.x, rp.y]]])
