"""The manifest notes of a ``plateau`` world about its roads, decks, buildings and the data:
what is measured, what is estimated (``ESTIMATED``) and the converter's self-checks
(``CHECK``, kept at zero: tests/integration/test_prepared_worlds.py)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import shapely

from doraware.worlds.plugins.plateau.decks import REST
from doraware.worlds.plugins.plateau.elevation import (BRIDGE, CLEARANCE, DRIVABLE_GRADE, EXPRESSWAY,
                                                       EXPRESSWAY_SMOOTHING, MEASURED, OVERPASS, RoadHeights)
from doraware.worlds.plugins.plateau.params import PlateauParams
from doraware.worlds.plugins.plateau.terrain import HeightField


def world_notes(p: PlateauParams, heights: RoadHeights, decks, stats, base_offsets: List[float], steep,
                level_ground: bool) -> List[str]:
    """The notes after the terrain's (those come first, from the terrain steps)."""
    n = heights.summary()
    e = p.elevation
    notes = [
        f"Buildings LOD <= {p.building_lod}" + (" with textures" if p.textures else "")
        + f", roads LOD <= {p.road_lod}; mesh codes {', '.join(p.mesh_codes)}.",
        "Heights are relative to the DEM height at the origin (origin_height, T.P.; before the terrain is "
        "conditioned under roads). Buildings stand at "
        "their surveyed heights.",
        "Road surfaces without measured heights (PLATEAU LOD1/2 roads are 2D) lie on the terrain; "
        f"{n.get(BRIDGE, 0)} bridge roads (sectionType 3) span between the heights of the roads at their ends "
        "(ESTIMATED: interpolated between those heights).",
    ]
    ramp = e.bridge_ramp                              # bridges' planned ramps
    if heights.crossings():
        notes.append(f"ESTIMATED: {heights.crossings()} bridge roads cross over roads at grade and are lifted "
                     f"towards {e.crossing_clearance} m above them (4.5 m road clearance + deck), with ramps of "
                     f"{e.grade:.0%} to {ramp:.1%} (what the deck grade limit allows in every direction).")
    if n.get(MEASURED, 0):
        notes.append(f"{n[MEASURED]} roads keep their measured (LOD3) heights, all their surfaces: somewhere they "
                     f"rise more than {e.measured_deck} m above the DEM (the other measured roads are at grade).")
    if heights.unsupported:
        notes.append(f"{heights.unsupported} bridge roads (sectionType 3) reach no road at grade at their ends: "
                     "drawn on the terrain, level 'unplaced' in surfaces.json (no spawn surfaces).")
    if heights.steep:
        notes.append(f"ESTIMATED: {heights.steep} ramps are steeper than {e.grade:.0%} to clear the road they "
                     "cross.")
    if heights.junctions:
        notes.append(f"ESTIMATED: {heights.junctions} bridge / viaduct roads are less than {CLEARANCE} m above a road "
                     f"they overlap even with a {ramp:.1%} (bridge) / {e.max_grade:.0%} (viaduct) ramp: they come "
                     "down to its height there (a "
                     "junction, not a crossing).")
    if heights.reduced:
        notes.append(f"ESTIMATED: {heights.reduced} bridge / viaduct roads clear a road below by less than "
                     f"{e.crossing_clearance} m (ramps of at most {ramp:.1%} on bridges, {e.max_grade:.0%} on "
                     "viaducts).")
    if heights.blended:
        notes.append(f"ESTIMATED: {heights.blended} measured roads are blended into the terrain where they join "
                     f"roads at grade end-on (heights within 1.5 m; at most {e.max_grade:.0%}; the measured "
                     "heights and the DEM differ).")
    if decks.closed_joints:
        notes.append(f"CHECK: {decks.closed_joints:.0f} m of barriers close joints between decks and roads at grade.")
    if n.get(EXPRESSWAY, 0) or n.get(OVERPASS, 0):
        notes.append(f"ESTIMATED heights (not in the data): {n.get(EXPRESSWAY, 0)} urban expressway roads "
                     f"(function 5) at {e.expressway_height} m above the terrain smoothed over "
                     f"{EXPRESSWAY_SMOOTHING:g} m (its lie, not each bank), {n.get(OVERPASS, 0)} viaduct "
                     f"roads (sectionType 2) at up to {e.overpass_height} m with {e.grade:.0%} ramps to their "
                     "ends; their piers are drawn at assumed positions.")
    if decks.vanished:
        notes.append(f"CHECK: {decks.vanished} bridge / viaduct / expressway surfaces lie wholly below the terrain "
                     "(their estimated heights went wrong).")
    if decks.buried_area:
        notes.append(f"{decks.buried_area:.0f} m2 of deck surface lie more than 0.5 m below the terrain "
                     "(measured underpasses and tunnels, decks beside embankments the DEM does not show): left out.")
    if decks.resting:
        notes.append(f"The terrain is cut away under {sum(part.area for part, _ in decks.resting):.0f} m2 of deck surface "
                     f"resting on it (at most {REST} m above it, or below it): the deck's surface is shown and "
                     "driven on (the terrain on its 4 m grid would cross it: flicker, z-fighting).")
    if decks.steep_area:
        notes.append(f"{decks.steep_area:.0f} m2 of deck surface are steeper than {e.max_grade:.0%}"
                     + (f", {decks.steep_data:.0f} m2 of them as steep in the measured data" if decks.steep_data else "")
                     + ".")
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
    if heights.steep_bridge:
        notes.append(f"{'CHECK' if heights.steep_bridge > DRIVABLE_GRADE else 'ESTIMATED'}: a bridge deck keeps a "
                     f"grade of up to {heights.steep_bridge:.0%} (its joints, its clearance or a road it meets at its "
                     f"level steeper than {e.max_grade:.0%} leave no room for less).")
    if heights.joined:
        notes.append(f"ESTIMATED: {heights.joined} bridge roads would come down to a road they cross at more than "
                     f"{DRIVABLE_GRADE:.0%} (it is that close to their end): it is met at its height (a level "
                     "junction).")
    if heights.steep_junction:                        # (at most DRIVABLE_GRADE: steeper is a level junction)
        notes.append("ESTIMATED: a junction deck "
                     f"comes down at up to {heights.steep_junction:.0%} (its abutment is that close to the road it "
                     "meets).")
    notes.append(f"Roads at grade over terrain steeper than 12 % / 25 % / 50 %: {steep[0]:.0f} / {steep[1]:.0f} / "
                 f"{steep[2]:.0f} m2 ("
                 + ("after the conditioning above)." if not level_ground and p.road_smoothing > 0.0
                    else "the terrain not smoothed under roads)."))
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
    if stats["measured_faces"]:
        notes.append(f"{stats['measured_faces']} measured road polygons steeper than 45 degrees (kerb and wall "
                     "faces of LOD3 data, not surfaces) are left out.")
    if stats["duplicate_surfaces"]:
        notes.append(f"{stats['duplicate_surfaces']} road surfaces listed twice in the data were read once.")
    if stats["skipped_polygons"]:
        notes.append(f"{stats['skipped_polygons']} degenerate polygons were skipped.")
    return notes


def steep_ground(terrain: HeightField, polys: List[shapely.Polygon]) -> Tuple[float, float, float]:
    """Area [m2] (2 m lattice) of the given surfaces over terrain steeper than 12 / 25 / 50 %."""
    counts = np.zeros(3)
    for poly in polys:
        x0, y0, x1, y1 = poly.bounds
        gx, gy = np.meshgrid(np.arange(np.floor(x0) + 1.0, x1, 2.0), np.arange(np.floor(y0) + 1.0, y1, 2.0))
        pt = np.stack([gx.ravel(), gy.ravel()], axis=1)
        pt = pt[shapely.contains_xy(poly, pt[:, 0], pt[:, 1])]
        if not len(pt):
            continue
        dx = terrain.sample(pt[:, 0] + 0.5, pt[:, 1]) - terrain.sample(pt[:, 0] - 0.5, pt[:, 1])
        dy = terrain.sample(pt[:, 0], pt[:, 1] + 0.5) - terrain.sample(pt[:, 0], pt[:, 1] - 0.5)
        grade = np.hypot(dx, dy)
        counts += [np.sum(grade > 0.12), np.sum(grade > 0.25), np.sum(grade > 0.50)]
    return tuple(float(c) * 4.0 for c in counts)
