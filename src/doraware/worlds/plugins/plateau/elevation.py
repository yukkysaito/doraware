"""Heights of road surfaces: terrain, bridges, and *estimated* elevated roads.

PLATEAU road surfaces are 2D by specification (heights 0, 3D都市モデル整備のため
の測量マニュアル), so their heights have to be placed:

* roads whose data has **measured** heights (LOD3 of some cities, e.g. Shinjuku)
  keep them, as a whole (all their surfaces), if somewhere they rise more than
  ``measured_deck`` above the DEM (decided by the caller before it conditions the
  terrain, ``decks``; decks, ramps); the others are at grade;
* ordinary roads lie on the terrain (the DEM height field);
* **bridges** (``sectionType`` 3, 橋梁) span rivers, canals and roads whose
  DEM is below the road: the deck takes the height of the roads it connects to
  at its abutments (inverse-distance weighted), not the river bed. Where a
  bridge crosses over a road at grade (overlap in plan, deck more than
  ``crossing_step`` above it) it is raised to ``crossing_clearance`` above that
  road (the 4.5 m clearance of 道路構造令 第12条 plus the deck), with ramps
  planned at ``bridge_ramp`` (max_grade / sqrt 2) towards the abutments: the DEM
  smooths the embankments, so the interpolated deck would be too low. The deck
  is then grade-limited to ``max_grade`` on a grid (``_limit_grade``);
* **elevated roads** are not in the data as heights, only as attributes. Roads
  whose function is an urban expressway (``function`` 5, 都市高速道路, e.g. the
  Shuto Expressway, which is elevated in the built-in areas) are placed
  ``expressway_height`` above the terrain smoothed over EXPRESSWAY_SMOOTHING
  (its lie, not each bank) over their whole length; roads with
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
DRIVABLE_GRADE = 0.30    # steeper is not drivable: a junction this steep is met at its height; a deck left
                         # this steep by the grade limit is a CHECK
DECK_GRID = 1.0           # [m] grid of a bridge deck's grade limit
JOINT_SLACK = 0.1         # [m] a deck may leave a joined road's height by this much (a joint, not a step; < STEP)
EXPRESSWAY_SMOOTHING = 40.0   # [m] an expressway follows the terrain smoothed over this (Gaussian sigma)
MEASURED_BLEND = 10.0     # [m] least distance over which a measured road meets the terrain at its joints


@dataclass
class ElevationParams:
    expressway_functions: Tuple[str, ...] = ("5",)   # Road_function: 都市高速道路 (Shinjuku 2023 codelist;
                                                     # Ota 2023 uses the code but its codelist omits it)
    viaduct_sections: Tuple[str, ...] = ("2",)       # RoadStructureAttribute_sectionType: 高架橋
    bridge_sections: Tuple[str, ...] = ("3",)        # 橋梁
    passage_sections: Tuple[str, ...] = ("5", "6")   # アンダーパス, トンネル: carved through the terrain
    expressway_height: float = 12.0                  # [m] above the terrain (estimate)
    overpass_height: float = 7.0                     # [m] above the terrain (estimate)
    grade: float = 0.06                              # ramp grade at the ends of overpasses
    max_grade: float = 0.12                          # steepest ramp to clear a road; steeper: a junction instead
    end_contact: float = 20.0                        # [m] a shared boundary shorter than this joins end-on
    measured_deck: float = 1.0                       # [m] a measured road rising this far above the terrain is a deck
    crossing_step: float = 0.5                       # [m] a bridge this far above a road it overlaps crosses it
    crossing_clearance: float = 5.5                  # [m] bridge surface above a road it crosses (4.5 + deck)

    @property
    def bridge_ramp(self) -> float:
        """The grade bridge lifts and junction descents are planned at: what the deck grade
        limit allows in every direction (max_grade / sqrt 2; RoadHeights._limit_grade)."""
        return self.max_grade / float(np.sqrt(2.0))

    @staticmethod
    def parse(d: Optional[dict]) -> "ElevationParams":
        d = dict(d or {})
        known = set(ElevationParams.__dataclass_fields__)
        if set(d) - known:
            raise ValueError(f"plateau elevation: unknown parameters {sorted(set(d) - known)}")
        for k in ("expressway_functions", "viaduct_sections", "bridge_sections", "passage_sections"):
            if k in d:
                d[k] = tuple(str(v) for v in d[k])
        for k in ("expressway_height", "overpass_height", "grade", "max_grade", "end_contact", "measured_deck",
                  "crossing_step",
                  "crossing_clearance"):
            if k in d:
                d[k] = float(d[k])
        out = ElevationParams(**d)
        sets = {k: set(getattr(out, k)) for k in ("viaduct_sections", "bridge_sections", "passage_sections")}
        for a, b in (("viaduct_sections", "bridge_sections"), ("viaduct_sections", "passage_sections"),
                     ("bridge_sections", "passage_sections")):
            if sets[a] & sets[b]:
                raise ValueError(f"plateau elevation: {a} and {b} share {sorted(sets[a] & sets[b])}")
        return out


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
    deck: Optional[HeightField] = None                # bridge: its heights on a grid, grade-limited
    joined: Optional[shapely.Geometry] = None         # the roads at grade it is meant to meet at their height
    deck_area: Optional[shapely.Geometry] = None      # bridge: where ``deck`` applies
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
                 measured: Optional[Sequence[Optional[np.ndarray]]] = None,
                 decks: Optional[Sequence[bool]] = None):
        self.t, self.p = terrain, params
        self.ids = list(ids)                              # gml:id per road (names of barriers)
        self.levels: List[RoadLevel] = []
        measured = list(measured) if measured is not None else [None] * len(functions)
        decks = list(decks) if decks is not None else [None] * len(functions)
        for fn, sec, m, deck in zip(functions, sections, measured, decks):
            if m is not None:
                lv = RoadLevel(GROUND)
                if deck is None:                          # (the caller may decide it on the DEM it conditions)
                    deck = float((m[:, 2] - terrain.sample(m[:, 0], m[:, 1])).max()) > params.measured_deck
                if len(m) >= 3 and deck:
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
        self.steep_bridge = 0.0                           # steepest grade left on a bridge deck (constraints)
        self.steep_junction = 0.0                         # steepest descent to a junction (when above max_grade)
        self.rejected_joints = 0                          # measured end-on joints too far apart in height
        self.joined = 0                                   # bridges meeting a lower road at their end: abutments
        self._joined: List[Tuple[shapely.Geometry, shapely.Geometry]] = []   # (contact, joined footprint), last call
        self._surfaces: Dict[int, object] = {}            # measured surface interpolators (by id of the ring)
        self._smooth: Optional[HeightField] = None
        self._fp = list(footprints)
        self._tree = STRtree(self._fp)
        for i, lv in enumerate(self.levels):
            if lv.kind == OVERPASS:
                self._joined = []
                lv.contacts = self._contacts(self._fp[i], {i}, end_on=True)
                lv.joined = shapely.union_all([h for _, h in self._joined]) if self._joined else None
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

    def _crossed(self, g: shapely.Geometry, members: set, deck, level: Optional[list] = None,
                 roads: Optional[Dict[str, list]] = None) -> Optional[shapely.Geometry]:
        """The parts of the roads at grade that ``g`` overlaps in plan while the deck
        (``deck(xy)``: heights) is more than ``crossing_step`` above them there (a
        junction at the same level is not a crossing; those overlaps go to ``level``).
        ``roads``: collects the footprints of those roads ("cross", "level")."""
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
                if roads is not None:
                    roads["cross"].append(self._fp[j])
            elif level is not None:
                level.append(x)
                if roads is not None:
                    roads["level"].append(self._fp[j])
        return shapely.union_all(out) if out else None

    def _overpass_clearance(self, i: int, lv: RoadLevel) -> None:
        """A viaduct is ``crossing_clearance`` above the roads it crosses: its ramp
        from a near end is made steeper than ``grade`` if needed."""
        lv.slope = self.p.grade
        if lv.contacts is None:
            return
        roads: Dict[str, list] = {"cross": [], "level": []}
        cross = self._crossed(self._fp[i], {i}, lambda xy: self.z(i, xy), roads=roads)
        if cross is None:
            return
        d = float(shapely.distance(cross, lv.contacts))
        reach = min(self.p.overpass_height, self.p.max_grade * d)       # the most a max_grade ramp reaches
        if reach < CLEARANCE:                             # too low over the road: it is one of its ends
            lv.contacts = shapely.union_all([lv.contacts, cross])
            lv.junction = cross                           # (its barriers are trimmed there, like a bridge's)
            met = shapely.union_all(roads["cross"])      # the whole roads: the joint is where they leave the deck
            lv.joined = met if lv.joined is None else shapely.union_all([lv.joined, met])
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
        self._joined = []                                 # its ends, and roads alongside at its height (merging
        self._contacts(g, members, end_on=False)          # lanes), not a road alongside at another height (on an
        par = np.cos(np.radians(30))                      # embankment): a long contact parallel to the bridge
        axis = long_axis(g)                               # and to the road it joins (an end meets a road
        along = [c.length >= self.p.end_contact           # across it), more than JOIN_TOLERANCE from the height
                 and abs(float(np.dot(_direction(c), axis))) >= par   # its ends give it there
                 and abs(float(np.dot(_direction(c), long_axis(h)))) >= par
                 for c, h in self._joined]
        samples = []                                      # there (interpolated between them)
        for c, h in self._joined:
            pts = shapely.get_coordinates(shapely.segmentize(c, 2.0))
            q = inside_road(h, pts)
            samples.append(np.column_stack([pts, self.t.sample(q[:, 0], q[:, 1])]))
        ends = [p for p, a in zip(samples, along) if not a]
        box = shapely.get_coordinates(g.minimum_rotated_rectangle)
        narrow = float(min(np.hypot(*(box[1] - box[0])), np.hypot(*(box[2] - box[1]))))   # its width (a wide,
        short = sum(c.length for (c, _), a in zip(self._joined, along) if not a) < narrow   # short bridge: its
        if ends and not short:                            # ends lie along its long axis; its other joints are
                                                          # then shorter than its narrow side: nothing is dropped)
            ref = RoadLevel(BRIDGE, abutments=[tuple(r) for r in np.concatenate(ends)])
            self._joined = [(c, h) for (c, h), a, p in zip(self._joined, along, samples)
                            if not a or float(np.median(np.abs(p[:, 2] - _idw(ref, p[:, :2])))) <= JOIN_TOLERANCE]
        contacts = shapely.union_all([c for c, _ in self._joined]) if self._joined else None
        joined = [h for _, h in self._joined]
        if contacts is None:                              # no road at grade at its ends: nothing to span
            for i in group:
                self.levels[i].kind = GROUND
                self.unplaced.add(i)
            self.unsupported += len(group)
            return
        abut = []                                         # the joined road's height next to each contact point
        for contact, h in self._joined:                   # (the deck meets it along the whole joint), taken
            pts = shapely.get_coordinates(shapely.segmentize(contact, 2.0))   # just inside it (inside_road)
            q = inside_road(h, pts)
            abut += [(float(x), float(y), float(z)) for (x, y), z in zip(pts, self.t.sample(q[:, 0], q[:, 1]))]
        b = RoadLevel(BRIDGE, contacts=contacts, slope=self.p.grade, abutments=abut)
        level: list = []
        roads: Dict[str, list] = {"cross": [], "level": []}
        cross = self._crossed(g, members, lambda xy: _idw(b, xy), level, roads)
        if level:                                         # roads it meets at their level: it takes their height
            b.level = shapely.union_all(level)
            q = _outline(b.level)
            diff = float(np.max(np.abs(_idw(b, q) - self.t.sample(q[:, 0], q[:, 1]))))
            b.blend = max(MEASURED_BLEND, diff / self.p.max_grade)
        met_cross = reduced = False                       # crossed roads met at their height; less clearance
        if cross is not None:
            q = _outline(cross)
            ground, deck = self.t.sample(q[:, 0], q[:, 1]), _idw(b, q)
            need = float(np.max(ground + self.p.crossing_clearance - deck))
            b.anchors = shapely.union_all([contacts] + level)     # the lift is zero at the ends and at level junctions
            d = float(shapely.distance(cross, b.anchors))
            ramp = self.p.bridge_ramp                     # what the grade limit allows in every direction,
            lift = min(max(need, 0.0), ramp * d)          # so the planned lift is kept
            if float(np.min(deck - ground)) + lift < CLEARANCE:   # a car cannot pass below: a junction
                b.junction, b.junction_z = cross, float(np.median(ground))
                self.junctions += len(group)
                met_cross = True
                # from the abutments down to the road: at `ramp`, steeper if they are too close (reported)
                a = np.asarray(b.abutments)
                d_cj = shapely.distance(shapely.points(a[:, :2]), cross)
                drop = a[:, 2] - b.junction_z
                b.junction_slope = ramp
                if np.any(drop > STEP):
                    steepest = float(np.max(drop[drop > STEP] / np.maximum(d_cj[drop > STEP], 1e-6)))
                    if steepest > DRIVABLE_GRADE:          # too steep to come down to it: met at its height
                        # (a level junction; so a junction descent is never steeper than DRIVABLE_GRADE)
                        q2 = _outline(cross)
                        diff = float(np.max(np.abs(_idw(b, q2) - self.t.sample(q2[:, 0], q2[:, 1]))))
                        b.level = cross if b.level is None else shapely.union_all([b.level, cross])
                        b.blend = max(b.blend, diff / self.p.max_grade)
                        b.junction = None
                        self.junctions -= len(group)
                        self.joined += len(group)
                    else:
                        need = float(np.max(drop[drop > STEP] / np.maximum(d_cj[drop > STEP], 0.5)))
                        if need > ramp:
                            b.junction_slope = need
                            self.steep_junction = max(self.steep_junction, need)
            elif lift > 0.0:
                b.crossing, b.lift, b.slope = cross, lift, max(self.p.grade, lift / d)
                self.steep += len(group) if b.slope > self.p.grade else 0
                reduced = lift < need
                self.reduced += len(group) if reduced else 0
            elif need > 0.0:
                reduced = True
                self.reduced += len(group)
        for i in group:                                   # the members share the bridge's shape
            lv = self.levels[i]
            lv.contacts, lv.abutments, lv.crossing, lv.lift, lv.slope, lv.junction, lv.junction_z, lv.anchors = (
                b.contacts, b.abutments, b.crossing, b.lift, b.slope, b.junction, b.junction_z, b.anchors)
            lv.junction_slope = b.junction_slope
            lv.level, lv.blend = b.level, b.blend
            lv.joined = shapely.union_all(joined + roads["level"] + (roads["cross"] if met_cross else []))
        if self._limit_grade(g, group) and not reduced:   # the grade limit cut the lift: less clearance
            self.reduced += len(group)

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
        lv.joined = shapely.union_all([h for c, h in self._joined if any(c is k for k in kept)])
        lv.blend = max(MEASURED_BLEND, worst / self.p.max_grade)
        self.blended += 1

    def surface_z(self, i: int, ring: Optional[np.ndarray], xy: np.ndarray, blend: bool = True) -> np.ndarray:
        """Heights of a road surface of road ``i``: a measured road's surface ``ring``
        (n, 3) by its own vertices (a road's surfaces lie at different levels: one
        interpolant over all would mix them), blended into the terrain at its joints
        (``blend``: False = the data's own heights);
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
        return self._blend(lv, xy, z) if blend else z

    def _blend(self, lv: RoadLevel, xy: np.ndarray, z: np.ndarray) -> np.ndarray:
        if lv.contacts is None:
            return z
        pts = shapely.points(xy)                          # towards the joined road's height at the joint,
        near = shapely.get_coordinates(shapely.shortest_line(lv.contacts, pts)).reshape(-1, 2, 2)[:, 0]
        target = self.t.sample(near[:, 0], near[:, 1])     # not the terrain under each point
        w = np.clip(shapely.distance(pts, lv.contacts) / lv.blend, 0.0, 1.0)
        return w * z + (1.0 - w) * target

    def _smooth_ground(self, xy: np.ndarray) -> np.ndarray:
        """The terrain smoothed over EXPRESSWAY_SMOOTHING: an expressway's grade follows the
        lie of the land, not the canals and embankments below it."""
        if self._smooth is None:
            from scipy.ndimage import gaussian_filter
            self._smooth = HeightField(self.t.x0, self.t.y0, self.t.res,
                                       gaussian_filter(self.t.z, EXPRESSWAY_SMOOTHING / self.t.res, mode="nearest"))
        return self._smooth.sample(xy[:, 0], xy[:, 1])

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

    def joined_roads(self, i: int) -> Optional[shapely.Geometry]:
        """The roads at grade road ``i`` is meant to meet at their height (see :meth:`joints`)."""
        return self.levels[i].joined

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
        if lv.kind == EXPRESSWAY:                         # above the terrain's lie, not its every bump
            return self._smooth_ground(xy) + self.p.expressway_height
        if lv.kind == OVERPASS:
            if lv.contacts is None:
                return ground + self.p.overpass_height
            d = shapely.distance(shapely.points(xy), lv.contacts)
            return ground + np.minimum(self.p.overpass_height, lv.slope * d)
        if lv.kind == MEASURED:                           # into the terrain at the joints with roads at grade
            return self._blend(lv, xy, self._measured(lv, xy))
        if lv.kind == BRIDGE and lv.deck is not None:    # the grade-limited deck of its bridge
            z = lv.deck.sample(xy[:, 0], xy[:, 1])
            out = ~shapely.contains_xy(lv.deck_area, xy[:, 0], xy[:, 1])
            if out.any():
                z[out] = self._bridge_raw(lv, xy[out])
            return z
        if lv.kind == BRIDGE:
            return self._bridge_raw(lv, xy)
        return ground

    def _bridge_raw(self, lv: RoadLevel, xy: np.ndarray) -> np.ndarray:
        """A bridge's heights before the grade limit: interpolated abutments, a lift over
        crossed roads, level junctions and junctions it comes down to."""
        z = _idw(lv, xy)
        pts = shapely.points(xy)
        if lv.crossing is not None:                       # up from the abutments, the full lift over the crossing
            d_cross = shapely.distance(pts, lv.crossing)
            d_abut = shapely.distance(pts, lv.anchors)
            z = z + np.clip(np.minimum(lv.lift - self.p.grade * d_cross, lv.slope * d_abut), 0.0, None)
        if lv.level is not None:                          # the height of the roads it meets at their level
            near = shapely.get_coordinates(shapely.shortest_line(lv.level, pts)).reshape(-1, 2, 2)[:, 0]
            target = self.t.sample(near[:, 0], near[:, 1])   # (the terrain of that road, not under the deck)
            w = np.clip(shapely.distance(pts, lv.level) / lv.blend, 0.0, 1.0)
            z = w * z + (1.0 - w) * target
        if lv.junction is not None:                       # down to the crossed road's height (junction_slope:
            d_j = shapely.distance(pts, lv.junction)      # bridge_ramp or what the abutments need)
            z = np.minimum(z, lv.junction_z + lv.junction_slope * d_j)
        return z

    def _limit_grade(self, footprint: shapely.Geometry, group: List[int]) -> bool:
        """Make a bridge's deck no steeper than ``max_grade``: its heights on a DECK_GRID
        grid are limited between their 4 axis neighbours (|dz| <= max_grade x cos phi per
        metre along x, x sin phi along y: the deck is interpolated on two triangles per cell
        with legs along the axes, so no point is steeper than max_grade). phi is 45 degrees
        (8.5 % along each axis, 12 % on a diagonal); where that leaves the bounds in conflict
        it is tilted towards the bridge's long axis (a straight bridge along a grid axis can
        then rise at up to 11.8 %), with the heights where it meets
        roads kept within JOINT_SLACK of those roads' own heights at the abutments and exactly at
        them on roads it overlaps at their level (level junctions, junctions; at the grid
        nodes) and its lift over crossed roads as a lower bound, lowered where a ramp
        from the joints cannot reach it (counted as less clearance). Where
        those cannot all hold, the steepest cell grade left is reported (``steep_bridge``).
        Returns whether the lift was lowered (less clearance than planned)."""
        lv = self.levels[group[0]]
        if lv.kind != BRIDGE or not lv.abutments:
            return False
        area = footprint.buffer(DECK_GRID * 1.5)          # the grade-limited cells
        x0, y0, x1, y1 = area.bounds
        gx, gy = np.meshgrid(np.arange(np.floor(x0), x1 + DECK_GRID, DECK_GRID),
                             np.arange(np.floor(y0), y1 + DECK_GRID, DECK_GRID))
        pts = np.stack([gx.ravel(), gy.ravel()], 1)
        inside = shapely.contains_xy(area, pts[:, 0], pts[:, 1]).reshape(gx.shape)
        z = self._bridge_raw(lv, pts).reshape(gx.shape)
        fixed = (shapely.distance(shapely.points(pts), lv.contacts) <= DECK_GRID).reshape(gx.shape)
        joint = np.where(fixed, _idw(lv, pts).reshape(gx.shape), np.nan)   # the joined roads' own heights,
        slack = np.where(fixed, JOINT_SLACK, 0.0)         # (abutments: within the slack; on a road it overlaps:
                                                          # exactly its height)
        if lv.level is not None:                          # not the blended raw ones (a level junction near an
            near = lv.level.buffer(DECK_GRID / 2.0)       # abutment must not pull that joint off its road);
            m = shapely.contains_xy(near, pts[:, 0], pts[:, 1]).reshape(gx.shape)   # its edge points included
            joint[m] = self.t.sample(gx[m], gy[m])
            slack[m] = 0.0
            fixed |= m
        if lv.junction is not None:
            m = shapely.contains_xy(lv.junction.buffer(DECK_GRID / 2.0), pts[:, 0], pts[:, 1]).reshape(gx.shape)
            joint[m] = self.t.sample(gx[m], gy[m])        # that road's own height (it may slope)
            slack[m] = 0.0
            fixed |= m
        floor = np.full(gx.shape, -np.inf)
        if lv.crossing is not None:
            over = shapely.contains_xy(lv.crossing, pts[:, 0], pts[:, 1]).reshape(gx.shape)
            floor[over] = z[over]
        free = inside.copy()                              # abutment cells may move by JOINT_SLACK (< STEP: open)
        lo_bound = np.where(fixed, joint - slack, -np.inf)
        hi_bound = np.where(fixed, joint + slack, np.inf)
        z = np.where(fixed, np.clip(z, lo_bound, hi_bound), z)
        z0 = z

        def solve(phi: float):
            """The deck with steps of max_grade x (cos phi, sin phi) per metre along x and y (so
            every triangle within max_grade); returns (z, bounds conflict, lift cut, grade left)."""
            sx, sy = self.p.max_grade * np.cos(phi) * DECK_GRID, self.p.max_grade * np.sin(phi) * DECK_GRID
            steps = [(0, -1, sx), (0, 1, sx), (-1, 0, sy), (1, 0, sy)]
            reach = _below(np.where(fixed & inside, hi_bound, np.inf), inside, steps)   # the highest a ramp
            cut = bool(np.any(floor > reach + 0.01))      # from the joints gets: a lift above it is lowered
            fl = np.minimum(floor, reach)                 # (less clearance)
            raw = np.maximum(z0, fl)                      # start from a grade-limited shape near the raw one: the
            z = np.where(inside, (_below(raw, inside, steps)                  # mean of the largest one below it
                                  - _below(-raw, inside, steps)) / 2.0, z0)   # and the smallest one above it
            low = np.where(inside, np.maximum(fl, lo_bound), -np.inf)   # the envelopes of all grade-limited
            low = -_below(-low, inside, steps)            # decks within the bounds: clipped between them it
            ok = low <= reach + 1e-9                      # stays grade-limited (exact, no iteration)
            z = np.where(inside & ok, np.clip(z, low, reach), z)
            conflict = bool(np.any(inside & ~ok))        # bounds no such deck meets: relaxed, reported
            best, since = np.inf, 0
            for _ in range(5000 if conflict else 0):
                lo = np.full(z.shape, -np.inf)
                hi = np.full(z.shape, np.inf)
                for dy, dx, d in steps:
                    n = np.roll(np.roll(z, dy, 0), dx, 1)
                    nok = np.roll(np.roll(inside, dy, 0), dx, 1)
                    lo = np.where(nok, np.maximum(lo, n - d), lo)
                    hi = np.where(nok, np.minimum(hi, n + d), hi)
                both = lo > hi                            # between too-far neighbours: midway
                mid = (np.where(both, lo, 0.0) + np.where(both, hi, 0.0)) / 2.0
                squeezed = np.where(both, mid, np.clip(z, lo, hi))
                new = np.clip(np.maximum(squeezed, fl), lo_bound, hi_bound)
                new = np.where(free, new, z)
                change = float(np.max(np.abs(new - z)[free])) if free.any() else 0.0
                z = new
                if change < 1e-4:
                    break
                if change < 0.99 * best:                  # conflicting bounds never settle: stop once the
                    best, since = change, 0               # change has not dropped for 200 iterations
                else:
                    since += 1
                    if since >= 200:
                        break
            cell = inside[1:, 1:] & inside[1:, :-1] & inside[:-1, 1:] & inside[:-1, :-1]
            lower = np.hypot(z[:-1, 1:] - z[:-1, :-1], z[1:, :-1] - z[:-1, :-1]) / DECK_GRID   # the two
            upper = np.hypot(z[1:, 1:] - z[1:, :-1], z[1:, 1:] - z[:-1, 1:]) / DECK_GRID       # triangles
            left = float(np.maximum(lower, upper)[cell].max(initial=0.0))    # of each cell (HeightField.sample)
            return z, conflict, cut, left

        z, conflict, cut, left = solve(np.pi / 4.0)       # 8.5 % along each axis (12 % on a diagonal)
        if conflict:                                      # more along the bridge's long axis (up to 11.8 % along
            ax = long_axis(footprint)                    # a grid axis, less across it): any split keeps every
            phi = float(np.clip(np.arctan2(abs(ax[1]), abs(ax[0])), np.radians(10.0), np.radians(80.0)))
            other = solve(phi)                            # triangle within max_grade
            if not other[1] or other[3] < left:
                z, conflict, cut, left = other
        if left > self.p.max_grade + 1e-3:
            self.steep_bridge = max(self.steep_bridge, left)
        from scipy.ndimage import distance_transform_edt
        near = distance_transform_edt(~inside, return_distances=False, return_indices=True)
        z = np.where(inside, z, z[near[0], near[1]])      # beyond them: the nearest grade-limited height,
        deck = HeightField(float(gx[0, 0]), float(gy[0, 0]), DECK_GRID, z)   # never the raw one
        for i in group:
            self.levels[i].deck, self.levels[i].deck_area = deck, footprint.buffer(DECK_GRID * 1.5)
        return cut

    def crossings(self) -> int:
        """Bridges raised over the roads they cross."""
        return sum(lv.crossing is not None for lv in self.levels)

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for lv in self.levels:
            out[lv.kind] = out.get(lv.kind, 0) + 1
        return out


def _below(v: np.ndarray, inside: np.ndarray, steps) -> np.ndarray:
    """The largest field <= ``v`` whose steps between neighbours inside ``inside`` are at
    most ``steps`` [(dy, dx, dz), ...] (min-plus propagation; ``v`` may hold +inf)."""
    out = v.copy()
    for _ in range(sum(out.shape) * 4):
        new = out.copy()
        for dy, dx, step in steps:
            n = np.roll(np.roll(out, dy, 0), dx, 1)
            ok = np.roll(np.roll(inside, dy, 0), dx, 1)
            new = np.where(inside & ok, np.minimum(new, n + step), new)
        if np.array_equal(new, out):
            break
        out = new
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


def inside_road(road: shapely.Geometry, pts: np.ndarray, depth: float = 1.5) -> np.ndarray:
    """Points ``depth`` inside ``road`` next to each of ``pts`` (joint points, up to 1 m
    off the road): on the road, not on a bank at its edge. Where the road is too narrow
    for that here, the nearest point of the road itself (the nearest inner part may be
    far along the road, at another height)."""
    inner = road.buffer(-depth)
    reach = (depth + 1.0) * np.sqrt(2.0)                  # (a joint point at a corner of the road)
    out = np.empty((len(pts), 2))
    for k, (x, y) in enumerate(pts):
        p = shapely.Point(x, y)
        q = None if inner.is_empty else shapely.ops.nearest_points(inner, p)[0]
        if q is None or np.hypot(q.x - x, q.y - y) > reach:
            q = shapely.ops.nearest_points(road, p)[0]
        out[k] = (q.x, q.y)
    return out


def long_axis(g: shapely.Geometry) -> np.ndarray:
    """Unit direction of the longer side of the minimum rotated rectangle of ``g``."""
    c = np.asarray(shapely.minimum_rotated_rectangle(g).exterior.coords)[:4]
    e = [c[1] - c[0], c[2] - c[1]]
    v = max(e, key=lambda d: float(np.hypot(*d)))
    return v / max(float(np.hypot(*v)), 1e-9)


def _direction(g: shapely.Geometry) -> np.ndarray:
    """Unit principal direction of a contact's points."""
    p = shapely.get_coordinates(shapely.segmentize(g, 1.0))
    if len(p) < 2:
        return np.array([1.0, 0.0])
    p = p - p.mean(axis=0)
    w, v = np.linalg.eigh(p.T @ p)
    return v[:, -1]
