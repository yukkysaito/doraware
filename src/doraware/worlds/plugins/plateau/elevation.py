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
import shapely.ops
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from shapely import STRtree

from doraware.worlds.plugins.plateau.terrain import HeightField

GROUND, BRIDGE, EXPRESSWAY, OVERPASS, MEASURED = "ground", "bridge", "expressway", "overpass", "measured"
ROOM = 1.7                # [m] room a car needs below a deck: its 1.55 m collision box + 0.15 m
MIN_SLAB = 0.3            # [m] thinnest deck slab (decks.py thins the 1 m slab down to this where room is short)
STEP = 0.5                # [m] largest height difference across an open (drivable) deck edge (decks.py)
CLEARANCE = ROOM + MIN_SLAB + 0.1   # [m] least deck height over a road for a car below (+ decks.SAG) (above the vehicle's 1 m
                              # ground ray); decks.py walls lower decks off down to the ground
JOIN_TOLERANCE = 1.5      # [m] a measured road joins a road at grade only where their heights agree this well
DRIVABLE_GRADE = 0.30    # a junction descent steeper than this is not drivable: a CHECK
MEASURED_BLEND = 10.0     # [m] least distance over which a measured road meets the terrain at its joints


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
    junction_z: float = 0.0                           # bridge: height of the road it comes down to
    junction_slope: float = 0.0                       # bridge: grade of the descent to it
    points: Optional[np.ndarray] = None               # measured: its surface vertices
    blend: float = MEASURED_BLEND                     # measured, bridge: distance over which it meets the terrain
    level: Optional[shapely.Geometry] = None          # bridge: roads it overlaps at their level (junctions)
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
                    lv.points = m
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
        self.unplaced: set = set()                        # their indices (on the terrain, not drivable data)
        self.steep = 0                                    # ramps steeper than `grade` to clear a road below
        self.junctions = 0                                # decks too low over a road: brought down to it
        self.reduced = 0                                  # decks over a road with less than crossing_clearance
        self.blended = 0                                  # measured roads blended into the roads they join
        self.steep_junction = 0.0                         # steepest descent to a junction (when above max_grade)
        self.rejected_joints = 0                          # measured end-on joints too far apart in height
        self.joined = 0                                   # bridges meeting a lower road at their end: abutments
        self._joined: List[Tuple[shapely.Geometry, shapely.Geometry]] = []   # (contact, joined footprint), last call
        self._surfaces: Dict[int, object] = {}            # measured surface interpolators (by id of the ring)
        self._fp = list(footprints)
        self._tree = STRtree(self._fp)
        for i, lv in enumerate(self.levels):
            if lv.kind == OVERPASS:
                lv.contacts = self._contacts(self._fp[i], {i}, end_on=True)
                self._overpass_clearance(i, lv)
        for group in self._bridge_groups():
            self._make_bridge(group)
        for i, lv in enumerate(self.levels):
            if lv.kind == MEASURED:
                self._measured_joints(i, lv)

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
            self._joined.append((contact, h))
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
            if x.area < 1.0 or x.buffer(-0.75).is_empty:   # at least a car wide: not a sliver where edges meet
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
        reach = min(self.p.overpass_height, self.p.max_grade * d)       # the most a max_grade ramp reaches
        if reach < CLEARANCE:                             # too low over the road: it is one of its ends
            lv.contacts = shapely.union_all([lv.contacts, cross])
            lv.junction = cross                           # (its barriers are trimmed there, like a bridge's)
            self.junctions += 1
            return
        if reach < self.p.crossing_clearance:
            self.reduced += 1
        slope = min(self.p.crossing_clearance, reach) / d
        if slope > lv.slope:
            lv.slope = slope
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
        self._joined = []
        contacts = self._contacts(g, members, end_on=False)
        if contacts is None:                              # no road at grade at its ends: nothing to span
            for i in group:
                self.levels[i].kind = GROUND
                self.unplaced.add(i)
            self.unsupported += len(group)
            return
        abut = []                                         # the joined road's height next to each contact point
        for contact, h in self._joined:
            for x, y in shapely.get_coordinates(shapely.segmentize(contact, 2.0)):
                q = shapely.ops.nearest_points(h, shapely.Point(x, y))[0]
                abut.append((float(x), float(y), float(self.t.sample(q.x, q.y))))
        b = RoadLevel(BRIDGE, contacts=contacts, slope=self.p.grade, abutments=abut)
        level: list = []
        cross = self._crossed(g, members, lambda xy: _idw(b, xy), level)
        if level:                                         # roads it meets at their level: it takes their height
            b.level = shapely.union_all(level)
            q = _outline(b.level)
            diff = float(np.max(np.abs(_idw(b, q) - self.t.sample(q[:, 0], q[:, 1]))))
            b.blend = max(MEASURED_BLEND, diff / self.p.max_grade)
        if cross is not None:
            q = _outline(cross)
            ground, deck = self.t.sample(q[:, 0], q[:, 1]), _idw(b, q)
            need = float(np.max(ground + self.p.crossing_clearance - deck))
            b.anchors = shapely.union_all([contacts] + level)     # the lift is zero at the ends and at level junctions
            d = float(shapely.distance(cross, b.anchors))
            lift = min(max(need, 0.0), self.p.max_grade * d)      # no ramp steeper than max_grade
            if float(np.min(deck - ground)) + lift < CLEARANCE:   # a car cannot pass below: a junction
                b.junction, b.junction_z = cross, float(np.median(ground))
                self.junctions += len(group)
                # from the abutments down to the road: max_grade, steeper if they are too close (reported)
                a = np.asarray(b.abutments)
                d_cj = shapely.distance(shapely.points(a[:, :2]), cross)
                drop = a[:, 2] - b.junction_z
                b.junction_slope = self.p.max_grade
                if np.any(drop > STEP):
                    if float(np.min(d_cj[drop > STEP])) < 0.5:   # the road meets it at its end: a level junction
                        q2 = _outline(cross)
                        diff = float(np.max(np.abs(_idw(b, q2) - self.t.sample(q2[:, 0], q2[:, 1]))))
                        b.level = cross if b.level is None else shapely.union_all([b.level, cross])
                        b.blend = max(b.blend, diff / self.p.max_grade)
                        b.junction = None
                        self.junctions -= len(group)
                        self.joined += len(group)
                    else:
                        need = float(np.max(drop[drop > STEP] / np.maximum(d_cj[drop > STEP], 0.5)))
                        if need > self.p.max_grade:
                            b.junction_slope = need
                            self.steep_junction = max(self.steep_junction, need)
            elif lift > 0.0:
                b.crossing, b.lift, b.slope = cross, lift, max(self.p.grade, lift / d)
                self.steep += len(group) if b.slope > self.p.grade else 0
                self.reduced += len(group) if lift < need else 0
            elif need > 0.0:
                self.reduced += len(group)
        for i in group:                                   # the members share the bridge's shape
            lv = self.levels[i]
            lv.contacts, lv.abutments, lv.crossing, lv.lift, lv.slope, lv.junction, lv.junction_z, lv.anchors = (
                b.contacts, b.abutments, b.crossing, b.lift, b.slope, b.junction, b.junction_z, b.anchors)
            lv.junction_slope = b.junction_slope
            lv.level, lv.blend = b.level, b.blend

    def _measured_joints(self, i: int, lv: RoadLevel) -> None:
        """Where a measured road joins a road at grade end-on (shorter than ``end_contact``)
        and their heights already agree within JOIN_TOLERANCE (different surveys), its
        heights are blended into the terrain there, at no more than ``max_grade``. Never
        along a road beside it at another level (the lower street beside an upper deck):
        the measured heights stay what the data says (changes are self-checked)."""
        self._joined = []
        self._contacts(self._fp[i], {i}, end_on=True)
        kept, worst = [], 0.0
        for contact, _ in self._joined:
            pts = shapely.get_coordinates(shapely.segmentize(contact, 2.0))
            diff = float(np.max(np.abs(self._measured(lv, pts) - self.t.sample(pts[:, 0], pts[:, 1]))))
            if diff <= JOIN_TOLERANCE:
                kept.append(contact)
                worst = max(worst, diff)
            else:
                self.rejected_joints += 1                 # a real drop between levels: walled, not blended
        if not kept:
            return
        lv.contacts = shapely.union_all(kept)
        lv.blend = max(MEASURED_BLEND, worst / self.p.max_grade)
        self.blended += 1

    def surface_z(self, i: int, ring: Optional[np.ndarray], xy: np.ndarray) -> np.ndarray:
        """Heights of a road surface of road ``i``: a measured road's surface ``ring``
        (n, 3) by its own vertices (a road's surfaces lie at different levels: one
        interpolant over all would mix them), blended into the terrain at its joints;
        any other road as :meth:`z`."""
        lv = self.levels[i]
        if lv.kind != MEASURED or ring is None or len(ring) < 3:
            return self.z(i, xy)
        xy = np.asarray(xy, float).reshape(-1, 2)
        key = id(ring)
        if key not in self._surfaces:
            near = NearestNDInterpolator(ring[:, :2], ring[:, 2])
            try:
                lin = LinearNDInterpolator(ring[:, :2], ring[:, 2])
            except Exception:                             # collinear vertices: nearest only
                lin = None
            self._surfaces[key] = (lin, near, ring)       # keep the ring alive: its id stays unique
        lin, near, _ = self._surfaces[key]
        z = lin(xy) if lin is not None else np.full(len(xy), np.nan)
        bad = np.isnan(z)
        if bad.any():
            z[bad] = near(xy[bad])
        return self._blend(lv, xy, z)

    def _blend(self, lv: RoadLevel, xy: np.ndarray, z: np.ndarray) -> np.ndarray:
        if lv.contacts is None:
            return z
        ground = self.t.sample(xy[:, 0], xy[:, 1])
        w = np.clip(shapely.distance(shapely.points(xy), lv.contacts) / lv.blend, 0.0, 1.0)
        return w * z + (1.0 - w) * ground

    def floor(self, i: int) -> Optional[float]:
        """Lowest height a bridge deck may reach: its lowest abutment, level road or
        crossed road it comes down to, less STEP (below that it sags into the river bed)."""
        lv = self.levels[i]
        if lv.kind != BRIDGE or not lv.abutments:
            return None
        lows = [float(np.min(np.asarray(lv.abutments)[:, 2]))]
        if lv.junction is not None:
            lows.append(lv.junction_z)
        if lv.level is not None:
            q = _outline(lv.level)
            lows.append(float(np.min(self.t.sample(q[:, 0], q[:, 1]))))
        return min(lows) - STEP

    def joints(self, i: int) -> Optional[shapely.Geometry]:
        """Where road ``i`` is meant to meet roads at grade at their height (its ends, level
        junctions, a junction it comes down to): no barrier belongs there."""
        lv = self.levels[i]
        parts = [g for g in (lv.contacts, lv.level, lv.junction) if g is not None]
        return shapely.union_all(parts) if parts else None

    @staticmethod
    def _measured(lv: RoadLevel, xy: np.ndarray) -> np.ndarray:
        z = lv.surface(xy) if lv.surface is not None else np.full(len(xy), np.nan)
        bad = np.isnan(z)
        if bad.any():
            z[bad] = lv.nearest(xy[bad])
        return z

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
        if lv.kind == MEASURED:                           # into the terrain at the joints with roads at grade
            return self._blend(lv, xy, self._measured(lv, xy))
        if lv.kind == BRIDGE:
            z = _idw(lv, xy)
            if lv.crossing is not None:                   # up from the abutments, the full lift over the crossing
                d_cross = shapely.distance(shapely.points(xy), lv.crossing)
                d_abut = shapely.distance(shapely.points(xy), lv.anchors)
                z = z + np.clip(np.minimum(lv.lift - self.p.grade * d_cross, lv.slope * d_abut), 0.0, None)
            if lv.level is not None:                      # the height of the roads it meets at their level
                pts = shapely.points(xy)                  # (the terrain of that road, not under the deck)
                near = shapely.get_coordinates(shapely.shortest_line(lv.level, pts)).reshape(-1, 2, 2)[:, 0]
                target = self.t.sample(near[:, 0], near[:, 1])
                w = np.clip(shapely.distance(pts, lv.level) / lv.blend, 0.0, 1.0)
                z = w * z + (1.0 - w) * target
            if lv.junction is not None:                   # down to the crossed road's height (junction_slope:
                d_j = shapely.distance(shapely.points(xy), lv.junction)   # max_grade or what the abutments need)
                z = np.minimum(z, lv.junction_z + lv.junction_slope * d_j)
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
