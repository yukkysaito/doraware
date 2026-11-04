"""Heights of road surfaces: terrain, bridges, and *estimated* elevated roads.

PLATEAU road surfaces are 2D by specification (heights 0, 3D都市モデル整備のため
の測量マニュアル), so their heights have to be placed:

* roads whose data has **measured** heights (LOD3 road surfaces of some cities,
  e.g. Shinjuku) keep them where they rise more than ``measured_deck`` above
  the terrain (decks, ramps); elsewhere they are at grade;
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


@dataclass
class ElevationParams:
    expressway_functions: Tuple[str, ...] = ("5",)   # Road_function: 都市高速道路 (Shinjuku 2023 codelist;
                                                     # Ota 2023 uses the code but its codelist omits it)
    viaduct_sections: Tuple[str, ...] = ("2",)       # RoadStructureAttribute_sectionType: 高架橋
    bridge_sections: Tuple[str, ...] = ("3",)        # 橋梁
    expressway_height: float = 12.0                  # [m] above the terrain (estimate)
    overpass_height: float = 7.0                     # [m] above the terrain (estimate)
    grade: float = 0.06                              # ramp grade at the ends of overpasses
    end_contact: float = 20.0                        # [m] a shared boundary shorter than this joins end-on
    measured_deck: float = 1.0                       # [m] measured roads this far above the terrain are decks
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
        for k in ("expressway_height", "overpass_height", "grade", "end_contact", "measured_deck", "crossing_step",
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
        tree = STRtree(list(footprints))
        for i, lv in enumerate(self.levels):
            if lv.kind not in (OVERPASS, BRIDGE):
                continue
            g = footprints[i]
            touching = []
            for j in tree.query(g.buffer(1.0)):
                if j == i or self.levels[j].kind in (EXPRESSWAY, OVERPASS, MEASURED):
                    continue
                if lv.kind == BRIDGE and self.levels[j].kind == BRIDGE:
                    continue
                h = footprints[j]
                if g.intersection(h).area >= 1.0:          # crosses: another level
                    continue
                contact = g.boundary.intersection(h.buffer(1.0))
                if contact.is_empty:
                    continue
                if lv.kind == OVERPASS and contact.length >= params.end_contact:
                    continue                               # runs alongside, not joined end-on
                touching.append(contact)
            if touching:
                lv.contacts = shapely.union_all(touching)
            if lv.kind == BRIDGE and touching:
                pts = shapely.get_coordinates(shapely.segmentize(lv.contacts, 2.0))
                lv.abutments = [(float(x), float(y), float(terrain.sample(x, y))) for x, y in pts]
        for i, lv in enumerate(self.levels):
            if lv.kind == BRIDGE and lv.abutments:
                self._crossing(i, lv, footprints, tree)

    def _crossing(self, i: int, lv: RoadLevel, footprints, tree: STRtree) -> None:
        """Roads at grade the bridge crosses over, and how far it must be raised there."""
        g, parts, need = footprints[i], [], 0.0
        for j in tree.query(g):
            if j == i or self.levels[j].kind != GROUND:
                continue
            x = g.intersection(footprints[j])
            if x.area < 1.0:
                continue
            pts = shapely.get_coordinates(shapely.segmentize(x.boundary, 2.0))
            pts = np.vstack([pts, [[x.representative_point().x, x.representative_point().y]]])
            ground = self.t.sample(pts[:, 0], pts[:, 1])
            deck = self._bridge(lv, pts)
            if float(np.max(deck - ground)) <= self.p.crossing_step:
                continue                                   # a junction at the same level, not a crossing
            parts.append(x)
            need = max(need, float(np.max(ground + self.p.crossing_clearance - deck)))
        if parts and need > 0.0:
            lv.crossing, lv.lift = shapely.union_all(parts), need

    def _bridge(self, lv: RoadLevel, xy: np.ndarray) -> np.ndarray:
        a = np.asarray(lv.abutments)
        d2 = (xy[:, None, 0] - a[None, :, 0]) ** 2 + (xy[:, None, 1] - a[None, :, 1]) ** 2
        w = 1.0 / np.maximum(d2, 1e-6)
        return (w * a[None, :, 2]).sum(axis=1) / w.sum(axis=1)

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
            return ground + np.minimum(self.p.overpass_height, self.p.grade * d)
        if lv.kind == MEASURED:
            z = lv.surface(xy) if lv.surface is not None else np.full(len(xy), np.nan)
            bad = np.isnan(z)
            if bad.any():
                z[bad] = lv.nearest(xy[bad])
            return z
        if lv.kind == BRIDGE and lv.abutments:
            z = self._bridge(lv, xy)
            if lv.crossing is not None:
                d = shapely.distance(shapely.points(xy), lv.crossing)
                z = z + np.maximum(0.0, lv.lift - self.p.grade * d)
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
