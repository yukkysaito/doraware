"""Terrain height field, draping, painting, road heights and decks of the PLATEAU source
(synthetic inputs, no PLATEAU data)."""
import numpy as np
import pytest
import shapely

from doraware.worlds.plugins.plateau.decks import CLEARANCE, PARAPET, SAG, THICKNESS, build_decks
from doraware.worlds.plugins.plateau.elevation import DRIVABLE_GRADE, MIN_SLAB, ROOM
from doraware.worlds.plugins.plateau.elevation import (BRIDGE, EXPRESSWAY, GROUND, MEASURED, OVERPASS,
                                                       ElevationParams, RoadHeights)
from doraware.worlds.plugins.plateau.ground import drape, paint
from doraware.worlds.plugins.plateau.terrain import HeightField, dem_file, flat_field


def _field(fn, bounds=(-50.0, 50.0, -50.0, 50.0), res=4.0):
    g = flat_field(bounds, res, margin=0.0)
    ny, nx = g.z.shape
    gx, gy = np.meshgrid(g.x0 + np.arange(nx) * res, g.y0 + np.arange(ny) * res)
    g.z = fn(gx, gy)
    return g


def test_dem_file_is_the_second_order_mesh():
    assert dem_file("53392577") == "udx/dem/533925_dem_6697_op.gml"


def test_height_field_interpolates_scattered_points_and_is_grid_aligned():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-30, 30, (400, 2))
    h = 1.0 + 0.1 * xy[:, 0] - 0.05 * xy[:, 1]                  # a plane: linear interpolation is exact
    f = HeightField.from_points(xy, h, (-21.0, 21.0, -19.0, 19.0), 2.0)
    assert f.x0 % 2.0 == 0.0 and f.y0 % 2.0 == 0.0
    assert np.allclose(f.sample([0.0, 10.5], [0.0, -3.3]), [1.0, 1.0 + 1.05 + 0.165], atol=1e-9)


def test_sampling_lies_on_the_mesh_triangles():
    f = _field(lambda x, y: np.sin(x / 7.0) * np.cos(y / 5.0) * 3.0)
    verts, tris = f.mesh(*f.cells(-20, 20, -20, 20))
    rng = np.random.default_rng(1)
    for t in tris[rng.choice(len(tris), 50, replace=False)]:
        a, b, c = verts[t]
        w = rng.dirichlet([1, 1, 1])
        p = w[0] * a + w[1] * b + w[2] * c                          # a point on the triangle
        assert f.sample(p[0], p[1]) == pytest.approx(p[2], abs=1e-9)
        n = np.cross(b - a, c - a)
        assert n[2] > 0                                              # counter-clockwise: faces up


def test_drape_follows_the_terrain_and_keeps_the_area():
    f = _field(lambda x, y: 0.2 * x + np.sin(y / 3.0))
    poly = shapely.Polygon([(-9.3, -7.1), (12.2, -6.0), (10.0, 9.7), (-8.0, 8.2)], [[(0, 0), (3, 0), (3, 2)]])
    v, t = drape(poly, f, offset=0.15)
    assert np.allclose(v[:, 2], f.sample(v[:, 0], v[:, 1]) + 0.15)
    tri = v[t]
    e1, e2 = tri[:, 1, :2] - tri[:, 0, :2], tri[:, 2, :2] - tri[:, 0, :2]
    area2 = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    assert np.all(area2 > 0) and area2.sum() / 2.0 == pytest.approx(poly.area, rel=1e-9)
    # every piece is inside one terrain triangle: its centroid lies on the plane of its corners
    c = tri.mean(axis=1)
    assert np.allclose(c[:, 2], f.sample(c[:, 0], c[:, 1]) + 0.15, atol=1e-9)


def test_paint_draws_classes_in_order():
    road = shapely.box(0, 0, 10, 4)
    walk = shapely.box(0, 3, 10, 5)
    img = np.asarray(paint([((0.2, 0.2, 0.2), [road]), ((0.8, 0.8, 0.8), [walk])], (0.5, 0.4, 0.3),
                           (0.0, 10.0, 0.0, 10.0), 0.5, grain=0.0))
    assert img.shape == (20, 20, 3)
    px = lambda x, y: img[int((10.0 - y) / 0.5), int(x / 0.5)]      # noqa: E731 (row 0 = north)
    assert np.allclose(px(5, 1), 51, atol=1) and np.allclose(px(5, 4.2), 204, atol=1)   # walk over road
    assert np.allclose(px(5, 8), [128, 102, 77], atol=1)


def _roads(kinds_polys):
    funcs = [fn for fn, _, _ in kinds_polys]
    secs = [sec for _, sec, _ in kinds_polys]
    return funcs, secs, [p for _, _, p in kinds_polys]


def test_overpass_ramps_down_to_the_roads_it_joins_end_on():
    flat = _field(lambda x, y: np.zeros_like(x), (-200.0, 200.0, -50.0, 50.0))
    funcs, secs, polys = _roads([
        ("3", "2", shapely.box(-100, -5, 100, 5)),            # viaduct
        ("3", "1", shapely.box(-150, -5, -100, 5)),           # joins its west end
        ("3", "1", shapely.box(20, -40, 30, 40)),             # crosses under it, 120 m from the joint
        ("3", "1", shapely.box(-100, 5, 100, 12))])           # runs alongside: not an end
    h = RoadHeights(funcs, secs, polys, flat, ElevationParams())
    assert h.kinds() == [OVERPASS, GROUND, GROUND, GROUND] and h.steep == 0
    z = h.z(0, np.array([[-99.0, 0.0], [-50.0, 0.0], [0.0, 0.0], [99.0, 0.0]]))
    # 6 % from the joint (the contact reaches 1 m along the sides: a 1 m tolerance for gaps in the data)
    assert z[0] == pytest.approx(0.06, abs=0.01) and 0.06 * 49.0 <= z[1] <= 0.06 * 50.0
    assert 0.06 * 99.0 <= z[2] <= 0.06 * 100.0 and z[3] == pytest.approx(7.0)   # east end: no road, stays up


def test_expressway_and_measured_heights():
    slope = _field(lambda x, y: 0.01 * x, (-400.0, 400.0, -400.0, 400.0))   # edges far beyond the 40 m smoothing
    funcs, secs, polys = _roads([("5", "1", shapely.box(-40, -5, 40, 5)), ("9020", "1", shapely.box(-5, -40, 5, 40)),
                                 ("3", "1", shapely.box(-40, 10, 40, 20))])
    deck = np.array([[x, y, 6.0 + 0.1 * x] for x in (-40.0, 40.0) for y in (10.0, 20.0)])
    h = RoadHeights(funcs, secs, polys, slope, ElevationParams(), measured=[None, None, deck])
    assert h.kinds() == [EXPRESSWAY, GROUND, MEASURED]
    assert h.z(0, np.array([[20.0, 0.0]]))[0] == pytest.approx(12.2)   # 12 m above the plane (smoothed: itself)
    assert h.z(2, np.array([[20.0, 15.0]]))[0] == pytest.approx(8.0)
    # measured roads at the terrain stay at grade
    low = np.array([[x, y, 0.01 * x + 0.2] for x in (-40.0, 40.0) for y in (10.0, 20.0)])
    assert RoadHeights(funcs, secs, polys, slope, ElevationParams(), measured=[None, None, low]).kinds()[2] == GROUND


def _canal(x, y):
    return 0.02 * x - 6.0 * np.exp(-((x - 50.0) / 4.0) ** 2)


def test_bridge_spans_between_its_abutments_and_clears_a_road_it_crosses():
    t = _field(_canal, (-20.0, 120.0, -40.0, 40.0))
    funcs, secs, polys = _roads([("3", "3", shapely.box(40, -4, 60, 4)), ("3", "1", shapely.box(20, -4, 40, 4)),
                                 ("3", "1", shapely.box(60, -4, 80, 4))])
    h = RoadHeights(funcs, secs, polys, t, ElevationParams())
    assert h.kinds() == [BRIDGE, GROUND, GROUND] and h.crossings() == 0
    assert h.z(0, np.array([[50.0, 0.0]]))[0] == pytest.approx(1.0, abs=0.05)      # not the canal bed (-5)
    # a road along the canal bank right below its end (overlapping in plan): the deck stays high enough for a
    # car (a 12 % ramp cannot reach the full clearance this close to the abutment: reduced, counted)
    funcs.append("3")
    secs.append("1")
    polys.append(shapely.box(46, -30, 48, 30))                       # down the bank, 6 m from the abutment
    h = RoadHeights(funcs, secs, polys, t, ElevationParams())
    assert h.junctions == 0 and h.reduced == 1
    z, g = h.z(0, np.array([[46.0, 0.0]]))[0], float(t.sample(46.0, 0.0))
    assert z - g >= CLEARANCE and z <= 1.0 + 0.12 * 6.0 + 0.05       # no steeper than max_grade from the bank


def test_a_short_bridge_over_a_cutting_keeps_room_for_a_car():
    t = _field(lambda x, y: np.where(np.abs(x - 60.0) < 6.0, -3.0, 0.0), (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4),
             shapely.box(57, -40, 63, 40)]
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.junctions == 0 and h.reduced == 1
    x = np.linspace(40.0, 80.0, 161)
    z = h.z(0, np.stack([x, np.zeros_like(x)], 1))
    assert np.max(np.abs(np.diff(z)) / np.diff(x)) <= 0.12 + 1e-6    # no steps, no ramp above max_grade
    assert z.min() >= -0.05 and h.z(0, np.array([[60.0, 0.0]]))[0] - (-3.0) >= CLEARANCE


def test_decks_have_barriers_except_where_they_continue_into_a_road():
    t = _field(_canal, (-20.0, 120.0, -40.0, 40.0))
    polys = [shapely.box(40, -4, 60, 4), shapely.box(20, -4, 40, 4), shapely.box(60, -4, 80, 4)]
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams(), ids=["b", "w", "e"])
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    assert d.count == 1 and len(d.barriers) == 2                    # both sides of the bridge, not its ends
    for b in d.barriers:
        p, bottom, top = np.asarray(b["points"]), np.asarray(b["bottom"]), np.asarray(b["top"])
        assert np.allclose(np.abs(p[:, 1]), 4.0) and p[:, 0].min() == pytest.approx(40) and p[:, 0].max() == 60
        z = h.z(0, p)
        assert np.allclose(top, z + PARAPET, atol=1e-3)
        g = t.sample(p[:, 0], p[:, 1])
        low = z - g < CLEARANCE                                    # near the banks: down to the terrain
        slab = np.clip(z - g - ROOM - SAG, MIN_SLAB, THICKNESS)
        assert np.all(bottom[low] <= g[low]) and np.allclose(bottom[~low], z[~low] - slab[~low], atol=1e-3)
        assert np.all(bottom[~low] - g[~low] >= ROOM - 1e-6)            # a car fits below where it is open
    (top,) = d.tops["carriageway"]
    assert np.allclose(top[0][:, 2], h.z(0, top[0][:, :2]))


def test_piers_only_under_estimated_decks_and_never_on_a_road():
    from doraware.worlds.plugins.plateau.decks import PIER_SIZE
    t = _field(lambda x, y: np.zeros_like(x), (-120.0, 120.0, -60.0, 60.0))
    polys = [shapely.box(-100, -8, 100, 8), shapely.box(-10, -50, 10, 50), shapely.box(-100, 20, 100, 30)]
    h = RoadHeights(["5", "3", "3"], ["1", "1", "3"], polys, t, ElevationParams())
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)

    def piers(parts):
        return [v for v, _ in parts if len(v) == 8 and np.ptp(v[:, 0]) == pytest.approx(PIER_SIZE)]
    found = piers(d.concrete)
    assert found                                                      # under the expressway
    for v in found:
        foot = shapely.box(*v[:, :2].min(0), *v[:, :2].max(0))
        assert polys[0].contains(foot) and not foot.intersects(polys[1])   # not on the road below
        assert v[:, 2].max() == pytest.approx(12.0 - THICKNESS)
    assert not any(polys[2].intersects(shapely.Point(*v[0, :2])) for v in found)   # none under the bridge



def test_viaduct_ramp_is_steepened_to_clear_a_road_near_its_end():
    flat = _field(lambda x, y: np.zeros_like(x), (-200.0, 200.0, -50.0, 50.0))
    p = ElevationParams()
    h = RoadHeights(["3"] * 3, ["2", "1", "1"], [shapely.box(-100, -5, 100, 5), shapely.box(-150, -5, -100, 5),
                                              shapely.box(-40, -40, -30, 40)], flat, p)
    assert h.steep == 1 and h.junctions == 0
    assert h.z(0, np.array([[-40.0, 0.0]]))[0] >= p.crossing_clearance - 1e-6     # 60 m from the joint (9 %)
    assert h.z(0, np.array([[-99.0, 0.0]]))[0] < 0.2                               # still down at the joint


def test_a_bridge_split_into_several_roads_is_one_bridge():
    t = _field(lambda x, y: np.where(x < 50.0, 2.0, 1.0) - 6.0 * np.exp(-((x - 50.0) / 6.0) ** 2),
               (-20.0, 120.0, -40.0, 40.0))
    polys = [shapely.box(30, -4, 45, 4), shapely.box(45, -4, 55, 4), shapely.box(55, -4, 70, 4),
             shapely.box(10, -4, 30, 4), shapely.box(70, -4, 90, 4)]
    h = RoadHeights(["3"] * 5, ["3", "3", "3", "1", "1"], polys, t, ElevationParams())
    assert h.kinds()[:3] == [BRIDGE] * 3 and h.unsupported == 0
    xy = np.array([[44.9, 0.0], [45.1, 0.0], [54.9, 0.0], [55.1, 0.0]])
    za = np.concatenate([h.z(0, xy[:1]), h.z(1, xy[1:3]), h.z(2, xy[3:])])
    assert abs(za[1] - za[0]) < 0.05 and abs(za[3] - za[2]) < 0.05    # no steps at the joints of the parts
    assert h.z(1, np.array([[50.0, 0.0]]))[0] > 1.0                 # not the river bed
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    for b in d.barriers:                                            # only along the sides
        assert np.allclose(np.abs(np.asarray(b["points"])[:, 1]), 4.0)
    # a bridge part that reaches no road at grade is not a bridge: counted, on the terrain
    lone = RoadHeights(["3"], ["3"], [shapely.box(45, -4, 55, 4)], t, ElevationParams())
    assert lone.kinds() == [GROUND] and lone.unsupported == 1


def test_a_lifted_bridge_meets_its_approach_roads_at_their_height():
    t = _field(lambda x, y: np.where(np.abs(x - 60.0) < 6.0, -1.0, 0.0), (-20.0, 160.0, -40.0, 40.0))
    polys = [shapely.box(0, -4, 120, 4), shapely.box(-20, -4, 0, 4), shapely.box(120, -4, 140, 4),
             shapely.box(57, -40, 63, 40)]                             # a road in a 1 m cutting below it
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.crossings() == 1
    assert h.z(0, np.array([[60.0, 0.0]]))[0] >= -1.0 + ElevationParams().crossing_clearance - 1e-6
    assert np.allclose(h.z(0, np.array([[0.0, 0.0], [120.0, 0.0]])), 0.0, atol=0.05)   # at the approaches
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    for b in d.barriers:                                            # nothing across the approaches
        p = np.asarray(b["points"])
        assert not np.any((np.abs(p[:, 0] - 0.0) < 0.1) & (np.abs(p[:, 1]) < 3.9))
        assert not np.any((np.abs(p[:, 0] - 120.0) < 0.1) & (np.abs(p[:, 1]) < 3.9))


def test_a_bridge_over_a_road_right_at_its_end_comes_down_to_it():
    t = _field(lambda x, y: np.where(x <= 32.0, 3.0, 2.5), (-20.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(30, -4, 90, 4), shapely.box(10, -4, 30, 4),     # joins the west road at x = 30 (3 m)
             shapely.box(40, -30, 46, 30)]                                # a road 0.5 m below, 10 m from its end
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    assert h.kinds()[0] == BRIDGE and h.junctions == 1 and h.crossings() == 0
    assert h.z(0, np.array([[43.0, 0.0]]))[0] == pytest.approx(2.5, abs=1e-6)        # at the road's height
    assert h.z(0, np.array([[30.0, 0.0]]))[0] == pytest.approx(3.0, abs=0.05)        # and at its approach
    x = np.linspace(40.0, 80.0, 161)
    z = h.z(0, np.stack([x, np.zeros_like(x)], 1))
    assert np.max(np.abs(np.diff(z)) / np.diff(x)) <= 0.12 + 1e-6                    # up again at max_grade
    assert z[-1] == pytest.approx(3.0, abs=0.05)


def _off_road(h, t, road, bridge):
    """Largest |deck - road| over the grid nodes (DECK_GRID) of a road the bridge overlaps."""
    x0, y0, x1, y1 = road.intersection(bridge).bounds
    gx, gy = np.meshgrid(np.arange(np.ceil(x0), np.floor(x1) + 1e-9), np.arange(np.ceil(y0), np.floor(y1) + 1e-9))
    p = np.stack([gx.ravel(), gy.ravel()], 1)
    return float(np.max(np.abs(h.z(0, p) - t.sample(p[:, 0], p[:, 1]))))


def test_a_lift_is_zero_at_a_road_the_bridge_meets_at_its_level():
    t = _field(lambda x, y: np.where(np.abs(x - 60.0) < 6.0, -1.0, 0.0), (-20.0, 160.0, -40.0, 40.0))
    polys = [shapely.box(0, -4, 120, 4), shapely.box(-20, -4, 0, 4), shapely.box(120, -4, 140, 4),
             shapely.box(57, -40, 63, 40),                              # crossed (in a cutting)
             shapely.box(110, -40, 114, 40)]                            # met at its level (overlaps, same height)
    h = RoadHeights(["3"] * 5, ["3", "1", "1", "1", "1"], polys, t, ElevationParams())
    assert h.crossings() == 1
    assert _off_road(h, t, polys[4], polys[0]) == pytest.approx(0.0, abs=1e-6)   # on that road: its height
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    assert d.closed_joints == 0.0


def test_deck_parts_under_the_terrain_are_left_out():
    t = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -40.0, 40.0))
    deck = np.array([[x, y, z] for x, z in ((-40.0, 3.0), (0.0, 3.0), (40.0, -5.0)) for y in (-4.0, 4.0)])
    h = RoadHeights(["3"], ["1"], [shapely.box(-40, -4, 40, 4)], t, ElevationParams(), measured=[deck])
    assert h.kinds() == [MEASURED]
    d = build_decks([(0, "carriageway", shapely.box(-40, -4, 40, 4))], h, t)
    assert d.buried_area > 100.0                                     # the part below -0.5 m
    for v, tri in d.tops["carriageway"]:
        assert np.all(v[tri].max(axis=1)[:, 2] >= -0.5 - 1e-6)
    for b in d.barriers:
        assert np.all(np.asarray(b["top"]) - 1.1 >= -0.5 - 1e-3)        # no barrier under the ground



def test_a_measured_road_meets_the_roads_at_grade_it_joins():
    t = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -40.0, 40.0))
    deck = np.array([[x, y, z] for x, z in ((-40.0, 1.0), (40.0, 6.0)) for y in (-4.0, 4.0)])   # 1 m off at -40
    polys = [shapely.box(-40, -4, 40, 4), shapely.box(-60, -4, -40, 4)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[deck, None])
    assert h.kinds() == [MEASURED, GROUND] and h.blended == 1
    x = np.linspace(-40.0, 40.0, 321)
    z = h.z(0, np.stack([x, np.zeros_like(x)], 1))
    assert z[0] == pytest.approx(0.0, abs=1e-6) and z[-1] == pytest.approx(6.0, abs=1e-6)
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    assert d.closed_joints == 0.0
    for b in d.barriers:                                             # nothing along the joint at x = -40
        q = np.asarray(b["points"])
        assert not np.any((np.abs(q[:-1, 0] + 40.0) < 0.1) & (np.abs(q[1:, 0] + 40.0) < 0.1))


def test_a_junction_descends_at_a_drivable_grade_or_is_met_at_its_level():
    # a road 1 m below the deck, 5 m from the abutment: even a 12 % lift leaves no room for a car
    # (1 + 0.6 m), so it is a junction, and the deck descends at about 20 % (noted). 1 m from the
    # abutment the descent would be 50 %, more than drivable: the road is met at its level instead
    def ground(x, y):
        return np.where(x <= 41.0, 2.0, np.where(x <= 52.0, 1.0, np.where(x < 78.0, -4.0, 2.0)))
    t = _field(ground, (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4),
             shapely.box(46, -30, 48, 30)]
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.junctions == 1 and 0.12 < h.steep_junction <= 0.30
    z = h.z(0, np.array([[40.0, 0.0]]))                              # the abutment within 0.1 m, the road
    assert abs(z[0] - 2.0) <= 0.1 + 1e-6 and _off_road(h, t, polys[3], polys[0]) == pytest.approx(0.0, abs=1e-6)
    x = np.linspace(40.0, 80.0, 161)                                  # the 1 m drop in 5 m needs more than
    zz = h.z(0, np.stack([x, np.zeros_like(x)], 1))                   # 12 %: what is left is reported
    steepest = np.max(np.abs(np.diff(zz)) / np.diff(x))
    assert 0.12 < steepest <= h.steep_bridge + 1e-3 and h.steep_bridge <= DRIVABLE_GRADE
    polys[3] = shapely.box(42, -30, 44, 30)                           # 1 m from the abutment
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.junctions == 0 and h.joined == 1
    z = h.z(0, np.array([[40.0, 0.0]]))                              # the approach road within 0.1 m, the
    assert abs(z[0] - 2.0) <= 0.1 + 1e-6 and _off_road(h, t, polys[3], polys[0]) == pytest.approx(0.0, abs=1e-6)
    assert h.steep_bridge > DRIVABLE_GRADE                            # road met: 1 m in 2 m, reported (CHECK)
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    assert d.closed_joints == 0.0                                     # no step closes a joint


def test_decks_too_low_over_a_road_are_a_check_failure():
    t = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -40.0, 40.0))
    deck = np.array([[x, y, 1.2] for x in (-40.0, 40.0) for y in (-4.0, 4.0)])     # 1.2 m over a road below
    polys = [shapely.box(-40, -4, 40, 4), shapely.box(-5, -30, 5, 30)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[deck, None])
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t, [deck, None])
    assert d.low_area == pytest.approx(8.5 * 6.5, rel=0.15)          # the 10 m x 8 m overlap, 0.75 m inset
    high = deck + np.array([0.0, 0.0, 2.0])
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[high, None])
    assert build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t, [high, None]).low_area == 0.0


def test_measured_surfaces_use_their_own_heights():
    t = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -40.0, 40.0))
    upper = np.array([[x, y, 6.0] for x in (-20.0, 20.0) for y in (0.0, 8.0)])
    lower = np.array([[x, y, 1.5] for x in (-20.0, 20.0) for y in (-8.0, 0.0)])
    h = RoadHeights(["3"], ["1"], [shapely.box(-20, -8, 20, 8)], t, ElevationParams(),
                    measured=[np.concatenate([upper, lower])])
    assert h.surface_z(0, upper, np.array([[0.0, 4.0]]))[0] == pytest.approx(6.0)
    assert h.surface_z(0, lower, np.array([[0.0, -4.0]]))[0] == pytest.approx(1.5)


def test_low_barriers_never_reach_into_a_road_at_grade():
    # a 4 m road at grade crossing a 10 m bridge, its edges off the 2 m segment grid: lifted over it
    # (18 m from the abutments: an 8.5 % ramp clears a car) or a junction (6 m from one)
    def ground(x, y):
        return np.where(x <= 41.0, 2.0, np.where(x < 78.0, 1.0, 2.0))
    t = _field(ground, (0.0, 120.0, -40.0, 40.0), res=1.0)
    for x0, kind in ((58.3, "crossing"), (46.3, "junction")):
        road = shapely.box(x0, -30, x0 + 4.0, 30)
        polys = [shapely.box(40, -5, 80, 5), shapely.box(20, -5, 40, 5), shapely.box(80, -5, 100, 5), road]
        h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
        assert (h.crossings(), h.junctions) == ((1, 0) if kind == "crossing" else (0, 1))
        d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
        inside = road.buffer(-0.05)
        for b in d.barriers:
            p, bottom = np.asarray(b["points"]), np.asarray(b["bottom"])
            low = bottom < t.sample(p[:, 0], p[:, 1]) + ROOM
            assert not np.any(low & shapely.contains_xy(inside, p[:, 0], p[:, 1])), (kind, b["id"])


def test_a_measured_surface_too_low_over_another_is_a_check_failure():
    t = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -40.0, 40.0))
    lower = np.array([[x, y, 3.0] for x in (-5.0, 5.0) for y in (-30.0, 30.0)])      # a measured street, 3 m up
    upper = np.array([[x, y, 4.5] for x in (-40.0, 40.0) for y in (-4.0, 4.0)])      # 1.5 m above it
    polys = [shapely.box(-40, -4, 40, 4), shapely.box(-5, -30, 5, 30)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[upper, lower])
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t, [upper, lower])
    assert d.low_area > 40.0


def test_a_measured_deck_beside_a_lower_street_keeps_its_measured_heights():
    # the two-level streets of Nishi-Shinjuku: an upper deck alongside a lower street (5 m below)
    t = _field(lambda x, y: np.where(y < 8.0, -5.0, 0.0), (-80.0, 80.0, -40.0, 40.0), res=1.0)   # DEM: the lower level
    upper = np.array([[x, y, 0.8] for x in (-60.0, 60.0) for y in (0.0, 8.0)])
    polys = [shapely.box(-60, 0, 60, 8), shapely.box(-60, -10, 60, 0)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[upper, None])
    assert h.kinds()[0] == MEASURED and h.blended == 0
    assert np.allclose(h.surface_z(0, upper, np.array([[0.0, 0.5], [50.0, 4.0]])), 0.8)
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t, [upper, None])
    assert d.measured_changed == 0
    side = sum(shapely.LineString(b["points"]).intersection(shapely.box(-60, -0.1, 60, 0.1)).length
               for b in d.barriers)
    assert side > 110.0                                               # walled along the drop to the street


def test_a_sliver_overlap_neither_flattens_a_viaduct_nor_removes_its_barrier():
    flat = _field(lambda x, y: np.zeros_like(x), (-150.0, 150.0, -40.0, 40.0))
    polys = [shapely.box(-100, -5, 100, 5), shapely.box(-150, -5, -100, 5),
             shapely.box(-100, 4.9, 100, 12)]                         # a frontage road overlapping by 0.1 m
    h = RoadHeights(["3"] * 3, ["2", "1", "1"], polys, flat, ElevationParams())
    assert h.junctions == 0 and h.z(0, np.array([[50.0, 0.0]]))[0] == pytest.approx(7.0)
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, flat)
    side = sum(shapely.LineString(b["points"]).intersection(shapely.box(-90, 4.5, 100, 5.5)).length
               for b in d.barriers)
    assert side > 180.0                                              # the side along the frontage road


def test_a_bridge_corner_overlap_does_not_sag_the_deck():
    t = _field(lambda x, y: np.where((x > 45.0) & (x < 55.0), -4.0, np.where(y > 6.0, -1.0, 2.0)),
               (0.0, 100.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 60, 4), shapely.box(20, -4, 40, 4), shapely.box(60, -4, 80, 4),
             shapely.box(58.5, 2.5, 70, 30)]                          # a cross street clipping a corner
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    assert d.sagging == 0
    assert h.z(0, np.array([[57.0, 0.0]]))[0] > 1.5


def test_a_viaduct_coming_down_to_a_road_keeps_its_barriers_out_of_that_road():
    flat = _field(lambda x, y: np.zeros_like(x), (-150.0, 150.0, -40.0, 40.0))
    road = shapely.box(-90.3, -30, -85.3, 30)                        # crossed 9.7 m from its end: a junction
    polys = [shapely.box(-100, -5, 100, 5), shapely.box(-150, -5, -100, 5), road]
    h = RoadHeights(["3"] * 3, ["2", "1", "1"], polys, flat, ElevationParams())
    assert h.junctions == 1 and h.levels[0].junction is not None
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, flat)
    inside = road.buffer(-0.05)
    for b in d.barriers:
        p, bottom = np.asarray(b["points"]), np.asarray(b["bottom"])
        low = bottom < flat.sample(p[:, 0], p[:, 1]) + ROOM
        assert not np.any(low & shapely.contains_xy(inside, p[:, 0], p[:, 1])), b["id"]


def test_smoothing_within_a_mask_removes_steps_and_leaves_the_rest():
    f = _field(lambda x, y: np.where(x < 0.0, 0.0, 2.0), (-40.0, 40.0, -20.0, 20.0), res=4.0)   # a 2 m wall
    gx, gy = f.points()
    road = np.abs(gy) <= 8.0                                           # a road crossing the wall's line
    before = f.z.copy()
    moved = f.smooth_within(road, 8.0)
    assert moved > 0.0 and np.array_equal(f.z[~road], before[~road])
    row = f.z[np.argmin(np.abs(gy[:, 0])), :]
    assert np.max(np.abs(np.diff(row))) / f.res < 0.25                 # was a 50 % step over one cell


def test_an_expressway_follows_the_lie_of_the_land_not_a_canal_below_it():
    t = _field(_canal, (-20.0, 120.0, -40.0, 40.0))
    h = RoadHeights(["5"], ["1"], [shapely.box(0, -5, 100, 5)], t, ElevationParams())
    x = np.linspace(0.0, 100.0, 101)
    z = h.z(0, np.stack([x, np.zeros_like(x)], 1))
    assert np.max(np.abs(np.diff(z))) / 1.0 <= 0.12                   # the 6 m canal dip is not followed
    assert np.all(z - t.sample(x, np.zeros_like(x)) >= 12.0 - 1.5)



def test_measured_faces_are_told_from_surfaces():
    from doraware.worlds.plugins.plateau.source import FACE_GRADE, _plane_grade
    ramp = np.array([[0, 0, 0], [10, 0, 1], [10, 4, 1], [0, 4, 0]], float)          # a 10 % ramp
    kerb = np.array([[0, 0, 0], [10, 0, 0], [10, 0.05, 0.15], [0, 0.05, 0.15]], float)   # a kerb face
    assert _plane_grade(ramp) == pytest.approx(0.1) and _plane_grade(kerb) > FACE_GRADE


def test_smoothing_averages_only_the_source_points():
    f = _field(lambda x, y: np.where(np.abs(y) > 8.0, 5.0, 0.0), (-40.0, 40.0, -20.0, 20.0), res=4.0)  # banks
    gx, gy = f.points()
    road = np.abs(gy) <= 8.0
    f.smooth_within(np.abs(gy) <= 12.0, 12.0, source=road)            # the road and the cells beside it
    assert np.allclose(f.z[road], 0.0)                                # the banks do not pull the road up
    assert np.allclose(f.z[(np.abs(gy) > 8.0) & (np.abs(gy) <= 12.0)], 0.0)   # its edge cells take its height


def _source(tmp_path, monkeypatch):
    import plateau_fixture as fx
    from doraware.worlds.plugins.plateau.source import PlateauSource
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    d = fx.definition(fx.make_archive(tmp_path))
    return PlateauSource(d["plateau"], d)


def test_tunnel_roads_are_carved_and_measured_surfaces_at_grade_set_the_terrain(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, 0.0), (-60.0, 60.0, -20.0, 20.0), res=1.0)  # an embankment
    owners = [SimpleNamespace(section="6", function="3"), SimpleNamespace(section="1", function="3"),
              SimpleNamespace(section="1", function="3")]
    roads = [_Road(0, "carriageway", shapely.box(-15, -3, 15, 3), "tunnel"),
             _Road(1, "carriageway", shapely.box(-40, -3, -15, 3), "west"),
             _Road(2, "carriageway", shapely.box(15, -3, 40, 3), "east")]
    notes = []
    src._carve_passages(t, roads, owners, notes)
    assert float(t.sample(0.0, 0.0)) == pytest.approx(0.0, abs=0.05)   # through the embankment, not over it
    assert any(n.startswith("ESTIMATED") and "carved" in n for n in notes)
    # ends at 0 and 2 m: the cut is linear between them; a road at grade across it on top is kept
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, np.where(x > 0, 2.0, 0.0)), (-60.0, 60.0, -30.0, 30.0),
               res=1.0)
    owners.append(SimpleNamespace(section="1", function="3"))
    roads.append(_Road(3, "carriageway", shapely.box(5, -30, 9, 30), "over"))
    notes = []
    src._carve_passages(t, roads, owners, notes)
    assert float(t.sample(-5.0, 0.0)) == pytest.approx(5.0 / 6.0, abs=0.15)   # 1/3 of the way at a third (-15..15)
    assert float(t.sample(7.0, 0.0)) == pytest.approx(5.0)                    # the road on top: not trenched
    assert any("pass under a road at grade" in n for n in notes)
    # a tunnel split into two roads (PLATEAU splits roads) is one passage: one cut between its ends
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, np.where(x > 0, 2.0, 0.0)), (-60.0, 60.0, -30.0, 30.0),
               res=1.0)
    split = [_Road(0, "carriageway", shapely.box(-15, -3, 0, 3), "tunnel a"),
             _Road(4, "carriageway", shapely.box(0, -3, 15, 3), "tunnel b"),
             _Road(1, "carriageway", shapely.box(-40, -3, -15, 3), "west"),
             _Road(2, "carriageway", shapely.box(15, -3, 40, 3), "east")]
    owners5 = owners[:4] + [SimpleNamespace(section="6", function="3")]
    notes = []
    src._carve_passages(t, split, owners5, notes)
    zs = t.sample(np.array([-10.0, -5.0, 0.0, 5.0, 10.0]), np.zeros(5))
    assert np.all(np.diff(zs) > 0.0) and np.max(np.diff(zs)) < 1.0     # rising steadily, no step at the split
    # a passage piece wholly under the crossing road (PLATEAU splits roads): nothing to cut, no error
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, 0.0), (-60.0, 60.0, -50.0, 50.0), res=1.0)
    short = [_Road(0, "carriageway", shapely.box(-5, -3, 5, 3), "piece"),
             _Road(1, "carriageway", shapely.box(-40, -3, -5, 3), "west"),
             _Road(2, "carriageway", shapely.box(5, -3, 40, 3), "east"),
             _Road(3, "carriageway", shapely.box(-5.1, -40, 5.1, 40), "over")]
    notes = []
    src._carve_passages(t, short, owners, notes)
    assert float(t.sample(0.0, 0.0)) == pytest.approx(5.0) and any("pass under" in n for n in notes)
    flat = _field(lambda x, y: np.zeros_like(x), (-30.0, 30.0, -20.0, 20.0), res=1.0)
    ring = np.array([[-20.0, -3.0, 0.6], [20.0, -3.0, 0.6], [20.0, 3.0, 0.6], [-20.0, 3.0, 0.6]])   # measured, 0.6 m up
    src.datum = 0.0
    foot = np.array([[-20.0, 3.0, 0.9], [20.0, 3.0, 0.9], [20.0, 7.0, 0.9], [-20.0, 7.0, 0.9]])   # a footway beside
    src._smooth_roads(flat, [_Road(0, "carriageway", shapely.box(-20, -3, 20, 3), "m", ring),
                             _Road(0, "footway", shapely.box(-20, 3, 20, 7), "f", foot)],
                      [SimpleNamespace(section="1", function="3")], set(), notes)
    assert float(flat.sample(0.0, 0.0)) == pytest.approx(0.6, abs=1e-6)   # the data, not smoothed away
    assert float(flat.sample(0.0, 5.0)) == pytest.approx(0.9, abs=1e-6)   # each surface its own heights
    assert any("measured (LOD3) heights" in n for n in notes)
    src.p.road_smoothing = 0.0                                            # no smoothing: the data still set
    flat = _field(lambda x, y: np.zeros_like(x), (-30.0, 30.0, -20.0, 20.0), res=1.0)
    notes = []
    src._smooth_roads(flat, [_Road(0, "carriageway", shapely.box(-20, -3, 20, 3), "m", ring)],
                      [SimpleNamespace(section="1", function="3")], set(), notes)
    assert float(flat.sample(0.0, 0.0)) == pytest.approx(0.6) and not any("smoothed" in n for n in notes)


def test_terrain_under_bridges_is_only_lowered_and_measured_decks_are_left_alone(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    src.datum = 0.0

    def dem(x, y):                                       # a 1 m bank under the bridge's west end, a river bed
        return np.where((x > -26.0) & (x < -16.0), 1.0, np.where(np.abs(x) < 10.0, -3.0, 0.0))
    t = _field(dem, (-80.0, 80.0, -30.0, 30.0), res=1.0)
    owners = [SimpleNamespace(section="1", function="3"), SimpleNamespace(section="3", function="3"),
              SimpleNamespace(section="1", function="3")]
    roads = [_Road(0, "carriageway", shapely.box(-60, -3, -30, 3), "west"),
             _Road(1, "carriageway", shapely.box(-30, -3, 30, 3), "bridge"),
             _Road(2, "carriageway", shapely.box(30, -3, 60, 3), "east")]
    notes = []
    src._smooth_roads(t, roads, owners, set(), notes)
    assert float(t.sample(-20.0, 0.0)) < 0.5             # the bank under its end: lowered towards the roads
    assert float(t.sample(0.0, 0.0)) == pytest.approx(-3.0)   # the river bed: never raised
    assert any(n.startswith("ESTIMATED") and "under bridges" in n for n in notes)

    flat = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -30.0, 30.0), res=1.0)
    up = np.array([[-20.0, -3.0, 3.0], [0.0, -3.0, 3.0], [0.0, 3.0, 3.0], [-20.0, 3.0, 3.0]])    # a measured deck
    down = np.array([[0.0, -3.0, -2.0], [20.0, -3.0, -2.0], [20.0, 3.0, -2.0], [0.0, 3.0, -2.0]])  # and its underpass
    flat.z[np.abs(flat.points()[1]) > 10.0] = 2.0        # roads around it at another height
    beside = _Road(1, "carriageway", shapely.box(-20, 12, 20, 18), "beside")
    src._smooth_roads(flat, [_Road(0, "carriageway", shapely.box(-20, -3, 0, 3), "up", up),
                             _Road(0, "carriageway", shapely.box(0, -3, 20, 3), "down", down), beside],
                      [SimpleNamespace(section="1", function="3")] * 2, {0}, [])
    assert float(flat.sample(10.0, 0.0)) == pytest.approx(0.0)   # the DEM under the deck: not pulled up


def test_joint_heights_are_taken_just_inside_the_road_next_to_the_joint():
    """A road narrower than twice the depth has its inner part only where it widens, far
    along it: the height next to a joint there is taken at the joint, not over there."""
    from doraware.worlds.plugins.plateau.elevation import inside_road
    road = shapely.union_all([shapely.box(0.0, 0.0, 100.0, 2.0), shapely.box(80.0, 0.0, 100.0, 10.0)])
    q = inside_road(road, np.array([[10.0, 0.0], [90.0, 0.0]]))
    assert np.allclose(q[0], (10.0, 0.0))                    # narrow: the joint point itself
    assert np.allclose(q[1], (90.0, 1.5))                    # wide: 1.5 m inside
    q = inside_road(road, np.array([[10.0, -0.8], [79.2, -0.8]]))   # joint points off the road, at its corner
    assert np.allclose(q[0], (10.0, 0.0))                    # onto the road, never off it
    assert road.boundary.distance(shapely.Point(*q[1])) == pytest.approx(1.5, abs=0.01)   # 1.5 m inside,
    assert 80.0 <= q[1][0] <= 82.0                           # next to it


def test_abutments_at_a_bank_are_taken_on_the_road_and_the_deck_does_not_dip():
    """A bridge as wide as its approach roads, a bank down to the canal at both ends:
    the joint's corner points take the road's height, not the bank's."""
    t = _field(lambda x, y: np.where(x >= 80.0, 3.0, np.where(x > 40.0, -10.0, 0.0)), (0.0, 120.0, -60.0, 60.0),
               res=4.0)
    polys = [shapely.box(40, -5, 80, 5), shapely.box(0, -5, 40, 5), shapely.box(80, -5, 120, 5)]
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    a = np.asarray(h.levels[0].abutments)
    assert np.allclose(a[a[:, 0] > 60.0, 2], 3.0) and np.allclose(a[a[:, 0] < 60.0, 2], 0.0)
    z = h.z(0, np.stack([np.arange(40.0, 81.0), np.zeros(41)], 1))
    assert z.min() >= -0.1 - 1e-6 and h.steep_bridge == 0.0


def test_a_planned_lift_is_kept_in_full_and_a_short_one_counts_as_reduced_clearance():
    """Lifts are planned at the grade the limit allows in every direction (max_grade / sqrt 2),
    so the limited deck keeps them; where that ramp cannot reach 5.5 m it is counted."""
    def case(length, x0):
        t = _field(lambda x, y: np.where((x > x0 - 1.0) & (x < x0 + 7.0), -1.5, 0.0),
                   (0.0, length + 80.0, -40.0, 40.0), res=1.0)
        polys = [shapely.box(40, -4, 40 + length, 4), shapely.box(20, -4, 40, 4),
                 shapely.box(40 + length, -4, 60 + length, 4), shapely.box(x0, -40, x0 + 6, 40)]
        h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
        xy = np.array([[x0 + 3.0, 0.0], [x0 + 3.0, 3.5]])
        return h, h.z(0, xy) - t.sample(xy[:, 0], xy[:, 1])
    h, clear = case(200.0, 137.0)                                  # 97 m from the ends: room for the full lift
    assert h.reduced == 0 and clear.min() >= ElevationParams().crossing_clearance - 0.05
    h, clear = case(80.0, 76.0)                                    # 36 m: an 8.5 % ramp reaches about 3 m
    lift = h.levels[0].lift
    assert h.reduced == 1 and lift < 7.0 and clear.min() >= 1.5 + lift - 0.05   # what was planned is kept


def test_a_bridge_left_steeper_than_drivable_is_reported():
    t = _field(lambda x, y: np.where(x >= 60.0, 9.0, 0.0), (0.0, 100.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 60, 4), shapely.box(20, -4, 40, 4), shapely.box(60, -4, 80, 4)]
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    assert h.steep_bridge > DRIVABLE_GRADE                         # 9 m in 20 m: a CHECK note in a world


def test_an_oblique_bridge_ramp_stays_within_max_grade():
    import shapely.affinity
    d = np.array([np.cos(np.radians(45.0)), np.sin(np.radians(45.0))])
    rot = lambda g: shapely.affinity.rotate(g, 45.0, origin=(0, 0))   # noqa: E731
    polys = [rot(shapely.box(-50, -8, 50, 8)), rot(shapely.box(-70, -8, -50, 8)), rot(shapely.box(50, -8, 70, 8))]
    t = _field(lambda x, y: np.where(x * d[0] + y * d[1] > 0, 10.0, 0.0), (-100.0, 100.0, -100.0, 100.0))
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    assert h.steep_bridge == 0.0                                   # 10 m over 100 m along a diagonal: feasible
    s = np.linspace(-48.0, 48.0, 97)
    z = h.z(0, np.outer(s, d))
    assert np.max(np.abs(np.diff(z)) / np.diff(s)) <= 0.12 + 1e-3


def test_a_long_contact_along_a_bridge_counts_only_at_its_height():
    """A road alongside a bridge on an embankment 3 m up is not one of its ends; a merging
    lane at its height is."""
    for side, joined in ((3.0, False), (0.2, True)):
        t = _field(lambda x, y: np.where(y > 4.0, side, 0.0), (0.0, 120.0, -40.0, 40.0), res=1.0)
        polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4),
                 shapely.box(42, 4, 78, 10)]                        # alongside, 36 m of contact
        h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
        assert h.joined_roads(0).intersects(polys[3].buffer(-0.5)) == joined


def test_closed_joints_are_found_where_a_level_road_leaves_the_deck():
    """The self-check counts a barrier on the deck edge where a road it meets at its
    level (a level junction) leaves it, not only at its ends."""
    from doraware.worlds.plugins.plateau.decks import _on_joints
    t = _field(lambda x, y: np.where(np.abs(x - 60.0) < 6.0, -1.0, 0.0), (-20.0, 160.0, -40.0, 40.0))
    polys = [shapely.box(0, -4, 120, 4), shapely.box(-20, -4, 0, 4), shapely.box(120, -4, 140, 4),
             shapely.box(57, -40, 63, 40), shapely.box(110, -40, 114, 40)]
    h = RoadHeights(["3"] * 5, ["3", "1", "1", "1", "1"], polys, t, ElevationParams())
    zones = (h.joints(0).buffer(0.3), h.joined_roads(0).buffer(0.05))
    assert _on_joints(np.array([[114.0, 4.0], [110.0, 4.0]]), zones) == pytest.approx(4.0)   # the level road
    assert _on_joints(np.array([[0.0, 4.0], [0.0, -4.0]]), zones) == pytest.approx(8.0)      # an end
    assert _on_joints(np.array([[30.0, 4.0], [20.0, 4.0]]), zones) == 0.0                    # its side


def test_the_caller_decides_which_measured_roads_are_decks():
    t = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -30.0, 30.0))
    m = np.array([[-10.0, -3.0, 0.5], [10.0, -3.0, 0.5], [10.0, 3.0, 0.5], [-10.0, 3.0, 0.5]])
    polys = [shapely.box(-10, -3, 10, 3)]
    assert RoadHeights(["3"], ["1"], polys, t, ElevationParams(), measured=[m]).kinds()[0] == GROUND
    assert RoadHeights(["3"], ["1"], polys, t, ElevationParams(), measured=[m], decks=[True]).kinds()[0] == MEASURED


def test_section_lists_must_not_overlap():
    with pytest.raises(ValueError, match="share"):
        ElevationParams.parse({"passage_sections": ["3"]})


def test_deck_steep_in_the_measured_data_itself_is_counted_as_such():
    t = _field(lambda x, y: np.zeros_like(x), (-60.0, 60.0, -40.0, 40.0))
    ramp = np.array([[x, y, z] for x, z in ((-20.0, 2.0), (-5.0, 2.0), (5.0, 5.0), (20.0, 5.0)) for y in (-4.0, 4.0)])
    poly = shapely.box(-20, -4, 20, 4)
    h = RoadHeights(["3"], ["1"], [poly], t, ElevationParams(), measured=[ramp])
    d = build_decks([(0, "carriageway", poly)], h, t, [ramp])
    assert d.steep_area > 0.0 and d.steep_data == pytest.approx(d.steep_area)   # 30 % in the data: not ours


def test_a_dead_end_tunnel_is_not_carved_even_with_its_end_road_split_into_lanes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, 0.0), (-60.0, 60.0, -30.0, 30.0), res=1.0)
    owners = [SimpleNamespace(section="6", function="3"), SimpleNamespace(section="1", function="3"),
              SimpleNamespace(section="1", function="3")]
    roads = [_Road(0, "carriageway", shapely.box(-15, -3, 5, 3), "tunnel"),          # ends inside the embankment
             _Road(1, "carriageway", shapely.box(-40, -3, -15, 0), "west lane a"),
             _Road(2, "carriageway", shapely.box(-40, 0, -15, 3), "west lane b")]
    notes = []
    src._carve_passages(t, roads, owners, notes)
    assert float(t.sample(0.0, 0.0)) == pytest.approx(5.0)                         # nothing cut
    assert any("one end only" in n for n in notes)
    assert not any(n.startswith("ESTIMATED") and "carved through" in n for n in notes)
    # carriageways side by side at that end (a 4 m median between them) are still one end
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, 0.0), (-60.0, 60.0, -30.0, 30.0), res=1.0)
    divided = [_Road(0, "carriageway", shapely.box(-15, -6, 5, 6), "tunnel"),
               _Road(1, "carriageway", shapely.box(-40, -6, -15, -2), "carriageway a"),
               _Road(2, "carriageway", shapely.box(-40, 2, -15, 6), "carriageway b")]
    notes = []
    src._carve_passages(t, divided, owners, notes)
    assert float(t.sample(0.0, 0.0)) == pytest.approx(5.0) and any("one end only" in n for n in notes)
    # one road object at both ends (PLATEAU: one road, two surfaces): a through passage, carved
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, 0.0), (-60.0, 60.0, -30.0, 30.0), res=1.0)
    through = [_Road(0, "carriageway", shapely.box(-10, -3, 10, 3), "tunnel"),
               _Road(1, "carriageway", shapely.box(-40, -3, -10, 3), "west part"),
               _Road(1, "carriageway", shapely.box(10, -3, 40, 3), "east part")]
    notes = []
    src._carve_passages(t, through, owners, notes)
    assert float(t.sample(0.0, 0.0)) == pytest.approx(0.0, abs=0.05)
    assert any(n.startswith("ESTIMATED") and "carved through" in n for n in notes)
    # a short underpass (4 m) through a narrow embankment has two ends: carved
    t = _field(lambda x, y: np.where(np.abs(x) < 2.0, 5.0, 0.0), (-60.0, 60.0, -30.0, 30.0), res=1.0)
    short = [_Road(0, "carriageway", shapely.box(-2, -3, 2, 3), "underpass"),
             _Road(1, "carriageway", shapely.box(-40, -3, -2, 3), "west"),
             _Road(2, "carriageway", shapely.box(2, -3, 40, 3), "east")]
    notes = []
    src._carve_passages(t, short, owners, notes)
    assert float(t.sample(0.0, 0.0)) == pytest.approx(0.0, abs=0.05)
    assert any(n.startswith("ESTIMATED") and "carved through" in n for n in notes)


def test_a_junction_on_a_sloping_road_takes_its_heights():
    t = _field(lambda x, y: 0.06 * np.clip(x - 100.0, 0.0, None), (-20.0, 160.0, -40.0, 40.0))
    polys = [shapely.box(0, -4, 120, 4), shapely.box(-20, -4, 0, 4), shapely.box(120, -4, 140, 4),
             shapely.box(110, -40, 114, 40)]                       # 6 % across the deck, too close to clear
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.junctions == 1 and _off_road(h, t, polys[3], polys[0]) == pytest.approx(0.0, abs=1e-6)


def test_without_a_dem_the_level_ground_is_not_conditioned(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    src.p.terrain = False                                                           # terrain.enabled: false
    notes = []
    flat = src._terrain(None, set(), (-30.0, 30.0, -20.0, 20.0), notes, lambda *a: None)
    assert src.level_ground and any("level" in n for n in notes)
    ring = np.array([[-20.0, -3.0, 0.6], [20.0, -3.0, 0.6], [20.0, 3.0, 0.6], [-20.0, 3.0, 0.6]])   # measured
    src._condition_terrain(flat, [_Road(0, "carriageway", shapely.box(-20, -3, 20, 3), "m", ring)],
                           [SimpleNamespace(section="1", function="3")], {0: [ring]}, notes)
    assert float(np.abs(flat.z).max()) == 0.0 and not src.terrain_estimated        # still level, z = 0


def test_a_bridge_along_a_grid_axis_rises_at_up_to_max_grade():
    """8.5 % per axis would not fit 10 m over 100 m; tilted towards the long axis it does."""
    t = _field(lambda x, y: np.where(x >= 150.0, 10.0, 0.0), (0.0, 200.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(50, -8, 150, 8), shapely.box(30, -8, 50, 8), shapely.box(150, -8, 170, 8)]
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    assert h.steep_bridge == 0.0
    x = np.linspace(52.0, 148.0, 97)
    z = h.z(0, np.stack([x, np.zeros_like(x)], 1))
    assert np.max(np.abs(np.diff(z)) / np.diff(x)) <= 0.12 + 1e-3 and z[-1] - z[0] > 8.0


def test_a_steep_road_met_at_its_level_is_followed_and_its_grade_reported():
    """A 15 % street the deck meets at its level: the deck lies on it, and the grade the deck
    keeps there is reported (the note names a steep road met at its level as a cause)."""
    t = _field(lambda x, y: np.where((x > 56) & (x < 64), 0.15 * (x - 60), 0.0), (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(20, -4, 100, 4), shapely.box(0, -4, 20, 4), shapely.box(100, -4, 120, 4),
             shapely.box(57, -40, 63, 40)]
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.levels[0].level is not None and _off_road(h, t, polys[3], polys[0]) == pytest.approx(0.0, abs=1e-6)
    assert h.steep_bridge == pytest.approx(0.15, abs=0.01)


def test_a_merging_lane_along_a_bridge_with_ends_at_different_heights_is_joined():
    """The lane is compared with the height the bridge's ends give it there (interpolated),
    not with the median of its ends: here they differ by 4 m."""
    t = _field(lambda x, y: np.where(x >= 100, 4.0, np.where((x > 40) & (x < 100) & (y < 4), -3.0, 0.0)),
               (0.0, 140.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 100, 4), shapely.box(20, -4, 40, 4), shapely.box(100, -4, 120, 4),
             shapely.box(40, 4, 62, 8)]                              # alongside the low end, at its height
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.joined_roads(0).intersects(polys[3].buffer(-0.5))
    assert build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t).closed_joints == 0.0


def test_tunnels_end_only_at_roads_at_grade_and_expressway_tunnels_are_not_carved(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)

    def dem(x, y):                                                   # an embankment, a canal east of it
        return np.where(np.abs(x) < 10.0, 5.0, np.where(x > 15.5, -4.0, 0.0))   # (the bed from the bridge on)
    t = _field(dem, (-60.0, 60.0, -30.0, 30.0), res=1.0)
    owners = [SimpleNamespace(section="6", function="3"), SimpleNamespace(section="1", function="3"),
              SimpleNamespace(section="3", function="3")]
    roads = [_Road(0, "carriageway", shapely.box(-15, -3, 15, 3), "tunnel"),
             _Road(1, "carriageway", shapely.box(-40, -3, -15, 3), "west"),
             _Road(2, "carriageway", shapely.box(15, -3, 50, 3), "bridge over the canal")]
    notes = []
    src._carve_passages(t, roads, owners, notes)
    assert float(t.sample(10.0, 0.0)) >= 0.0                         # not cut down towards the canal bed
    assert any("one end only" in n for n in notes)
    t = _field(dem, (-60.0, 60.0, -30.0, 30.0), res=1.0)
    owners = [SimpleNamespace(section="6", function="5"), SimpleNamespace(section="1", function="3"),
              SimpleNamespace(section="1", function="3")]                # an expressway section in a tunnel
    roads[2] = _Road(2, "carriageway", shapely.box(15, -3, 50, 3), "east")
    notes = []
    src._carve_passages(t, roads, owners, notes)
    assert float(t.sample(0.0, 0.0)) == pytest.approx(5.0) and any("expressway sections" in n for n in notes)


def test_measured_faces_are_left_out_of_the_road_surfaces(tmp_path, monkeypatch):
    import collections
    import dataclasses
    import plateau_fixture as fx
    from doraware.worlds.plugins.plateau.citygml import CityObject, Polygon
    src = _source(tmp_path, monkeypatch)
    src.p = dataclasses.replace(src.p, road_lod=3)

    def ring(pts):
        return np.array([[*fx._ll(x, y), z] for x, y, z in pts])
    flat = ring([(0, 0, 1.0), (10, 0, 1.0), (10, 6, 1.0), (0, 6, 1.0)])          # a surface
    wall = ring([(0, 6, 1.0), (10, 6, 1.0), (10, 6.1, 3.0), (0, 6.1, 3.0)])      # a 95 % kerb face
    obj = CityObject("r", "road", section="1", function="3",
                     lods={3: [Polygon([flat], ["a"], "traffic"), Polygon([wall], ["b"], "traffic")]})
    stats = collections.Counter()
    roads, owners, raw = src._road_polygons([obj], stats)
    assert len(roads) == 1 and stats["measured_faces"] == 1 and len(raw[0]) == 1


def test_measured_decks_are_decided_on_the_dem_before_it_is_conditioned(tmp_path, monkeypatch):
    """A measured surface up to 2.9 m above the DEM is a deck, even where the smoothing of a road
    on a bank beside it raises the terrain under it to about 3 m (decided after, it would not be)."""
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    src.datum = 0.0
    t = _field(lambda x, y: np.where(y >= 2.0, 3.0, 0.0), (-40.0, 40.0, -20.0, 20.0), res=1.0)
    deck = np.array([[-20.0, 1.2, 3.5], [20.0, 1.2, 3.5], [20.0, 1.8, 3.5], [-20.0, 1.8, 3.5]])
    roads = [_Road(0, "carriageway", shapely.box(-20, 1.2, 20, 1.8), "measured", deck),
             _Road(1, "carriageway", shapely.box(-20, 1.9, 20, 6), "on the bank")]
    owners = [SimpleNamespace(section="1", function="3")] * 2
    assert src._condition_terrain(t, roads, owners, {0: [deck]}, []) == {0}
    assert float(t.sample(0.0, 1.2)) > 2.5                            # (the terrain under it was raised)


def test_the_smoothing_averages_the_roads_not_the_banks_beside_them(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    t = _field(lambda x, y: np.where(np.abs(y) >= 3.0, 5.0, 0.0), (-40.0, 40.0, -20.0, 20.0), res=1.0)
    src._smooth_roads(t, [_Road(0, "carriageway", shapely.box(-20, -2.5, 20, 2.5), "road")],
                      [SimpleNamespace(section="1", function="3")], set(), [])
    assert float(t.sample(0.0, 0.0)) == pytest.approx(0.0, abs=1e-6)   # a 5 m bank within a grid step: no pull


def test_a_viaduct_junction_is_checked_against_the_whole_road_it_meets():
    from doraware.worlds.plugins.plateau.decks import _on_joints
    t = _field(lambda x, y: np.zeros_like(x), (-40.0, 140.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(0, -4, 100, 4), shapely.box(-20, -4, 0, 4), shapely.box(100, -4, 120, 4),
             shapely.box(5, -30, 9, 30)]                             # crossed 5 m from its end: a junction
    h = RoadHeights(["3"] * 4, ["2", "1", "1", "1"], polys, t, ElevationParams())
    assert h.levels[0].junction is not None and h.joined_roads(0).contains(shapely.Point(7.0, 20.0))
    zones = (h.joints(0).buffer(0.3), h.joined_roads(0).buffer(0.05))
    assert _on_joints(np.array([[9.0, 4.0], [5.0, 4.0]]), zones) == pytest.approx(4.0)   # where it leaves


def test_a_measured_road_is_blended_towards_the_height_at_its_joint():
    """Not towards the terrain under each point: on a slope those differ."""
    t = _field(lambda x, y: 0.01 * x, (-40.0, 80.0, -40.0, 40.0), res=1.0)
    m = np.array([[x, y, z] for x, z in ((0.0, 0.5), (40.0, 2.0)) for y in (-4.0, 4.0)])
    polys = [shapely.box(0, -4, 40, 4), shapely.box(-20, -4, 0, 4)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[m, None])
    assert h.kinds()[0] == MEASURED and h.blended == 1
    measured = 0.5 + 1.5 * 5.0 / 40.0                                 # the data at x = 5
    assert h.z(0, np.array([[5.0, 0.0]]))[0] == pytest.approx(0.5 * measured + 0.5 * float(t.sample(0.0, 0.0)))


def test_heights_just_beyond_a_bridge_outline_are_the_grade_limited_decks():
    """Barrier probes reach past a deck's edge (data gaps): there too the heights are the
    grade-limited deck's, not the raw interpolation."""
    t = _field(lambda x, y: np.where(x >= 80.0, 9.0, 0.0), (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4)]
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    lv = h.levels[0]
    raw = float(h._bridge_raw(lv, np.array([[60.0, 5.0]]))[0])     # 1 m beyond its side: the deck's,
    assert abs(float(h.z(0, np.array([[60.0, 5.0]]))[0]) - raw) > 0.05   # not the raw height
    for x in (45.0, 60.0, 75.0):                                     # 1.0 -> 1.4 m beyond (grid cells past
        z = h.z(0, np.array([[x, 5.0], [x, 5.4]]))                  # the grade-limited ones): no jump
        assert abs(z[1] - z[0]) <= 0.12 * 0.4 + 1e-6


def test_the_closed_joint_self_check_fires_through_build_decks():
    """A deck that does not meet its end road (here shifted 1 m up on purpose) leaves a
    barrier on the joint, and build_decks counts it (the CHECK note)."""
    from doraware.worlds.plugins.plateau.terrain import HeightField
    t = _field(lambda x, y: np.zeros_like(x), (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4)]
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    roads = [(i, "carriageway", p) for i, p in enumerate(polys)]
    assert build_decks(roads, h, t).closed_joints == 0.0
    d = h.levels[0].deck
    h.levels[0].deck = HeightField(d.x0, d.y0, d.res, d.z + 1.0)
    assert build_decks(roads, h, t).closed_joints > 0.0


def test_a_measured_roads_blended_joint_is_checked_against_the_road_it_joins():
    t = _field(lambda x, y: np.zeros_like(x), (-40.0, 80.0, -40.0, 40.0), res=1.0)
    m = np.array([[x, y, z] for x, z in ((0.0, 0.5), (40.0, 3.0)) for y in (-4.0, 4.0)])
    polys = [shapely.box(0, -4, 40, 4), shapely.box(-20, -4, 0, 4)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[m, None])
    assert h.blended == 1 and h.joined_roads(0) is not None and h.joined_roads(0).contains(shapely.Point(-10, 0))


def test_steep_deck_from_the_blend_is_not_counted_as_steep_in_the_data():
    """Data rising at 10 % from 1.4 m above the road it joins: blended down to that road over
    about 12 m, the deck gets steeper than 12 %; the data itself is not."""
    t = _field(lambda x, y: np.zeros_like(x), (-40.0, 80.0, -40.0, 40.0), res=1.0)
    m = np.array([[x, y, 1.4 + 0.1 * x] for x in (0.0, 40.0) for y in (-4.0, 4.0)])
    poly = shapely.box(0, -4, 40, 4)
    polys = [poly, shapely.box(-20, -4, 0, 4)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[m, None])
    d = build_decks([(0, "carriageway", poly), (1, "carriageway", polys[1])], h, t, [m, None])
    assert d.steep_area > 1.0 and d.steep_data == pytest.approx(0.0)


def test_smoothing_alone_marks_the_terrain_as_estimated(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    t = _field(lambda x, y: np.where(np.abs(y) < 1.0, 1.0, 0.0), (-40.0, 40.0, -20.0, 20.0), res=1.0)
    assert not src.terrain_estimated
    src._smooth_roads(t, [_Road(0, "carriageway", shapely.box(-20, -3, 20, 3), "road")],
                      [SimpleNamespace(section="1", function="3")], set(), [])
    assert src.terrain_estimated


def test_a_carved_passage_is_not_refilled_by_the_smoothing_and_never_raised(tmp_path, monkeypatch):
    """With no road over it, the smoothing (road points only) leaves the cut through a 5 m bank
    at the ends' height; the carving only lowers: a dip below the ends' heights stays. (Under
    a road crossing over it the cut is ramped up to that road: documented.)"""
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    src.datum = 0.0
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, np.where(np.abs(x) < 14.0, -1.0, 0.0)),
               (-60.0, 60.0, -40.0, 40.0), res=4.0)
    owners = [SimpleNamespace(section="6", function="3")] + [SimpleNamespace(section="1", function="3")] * 2
    roads = [_Road(0, "carriageway", shapely.box(-20, -3, 20, 3), "tunnel"),
             _Road(1, "carriageway", shapely.box(-50, -3, -20, 3), "west"),
             _Road(2, "carriageway", shapely.box(20, -3, 50, 3), "east")]
    src._condition_terrain(t, roads, owners, {}, [])
    assert float(t.sample(0.0, 0.0)) < 0.5                           # the cut stays (not refilled to the bank)
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, np.where(np.abs(x) < 14.0, -1.0, 0.0)),
               (-60.0, 60.0, -40.0, 40.0), res=4.0)
    src._carve_passages(t, roads, owners, [])
    assert float(t.sample(-12.0, 0.0)) == pytest.approx(-1.0)        # the dip: not raised to the ends' 0 m


def test_a_wide_short_bridge_keeps_its_ends_and_a_side_road_conflict_is_reported():
    """20 m span, 40 m wide: its 40 m end joints run across its long axis. A side road at
    another height must not replace them as its ends (the deck would sink to that road)."""
    t = _field(lambda x, y: np.where(y > 20, 1.0, np.where((x > 40) & (x < 60), -4.0, 3.0)), (0.0, 100.0, -60.0, 60.0),
               res=1.0)
    polys = [shapely.box(40, -20, 60, 20), shapely.box(0, -20, 40, 20), shapely.box(60, -20, 100, 20),
             shapely.box(30, 20, 44, 26)]                             # a side road 2 m lower at one corner
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert float(h.z(0, np.array([[50.0, 0.0]]))[0]) > 2.5           # spans between its 3 m ends
    d = build_decks([(i, "carriageway", p) for i, p in enumerate(polys)], h, t)
    assert d.closed_joints > 0.0 or h.steep_bridge > DRIVABLE_GRADE  # the conflict is a CHECK, not hidden


def test_an_estimated_deck_wholly_below_the_terrain_is_a_check():
    from doraware.worlds.plugins.plateau.terrain import HeightField
    t = _field(lambda x, y: np.zeros_like(x), (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4)]
    h = RoadHeights(["3"] * 3, ["3", "1", "1"], polys, t, ElevationParams())
    roads = [(i, "carriageway", p) for i, p in enumerate(polys)]
    assert build_decks(roads, h, t).vanished == 0
    d = h.levels[0].deck
    h.levels[0].deck = HeightField(d.x0, d.y0, d.res, d.z - 10.0)   # heights gone wrong: 10 m under
    assert build_decks(roads, h, t).vanished == 1


def test_a_lift_beyond_what_the_grade_limit_allows_is_lowered_not_forced():
    """A road crossed 30 m from the low end of a bridge rising 12 m: the deck is not forced up
    to the planned lift where no ramp from the joints reaches it (that leaves it at 17 %); the
    clearance stays below 5.5 m and the bridge is counted as reduced (here already when the lift
    is planned; the count when only the grade limit cuts a full lift is a rarer case)."""
    t = _field(lambda x, y: np.where(x >= 140.0, 12.0, 0.0), (0.0, 180.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 140, 4), shapely.box(20, -4, 40, 4), shapely.box(140, -4, 160, 4),
             shapely.box(70, -40, 76, 40)]
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.reduced == 1 and h.steep_bridge < 0.15
    assert float(h.z(0, np.array([[73.0, 0.0]]))[0]) < ElevationParams().crossing_clearance


def test_a_junction_met_at_its_level_is_checked_where_that_road_leaves_the_deck():
    from doraware.worlds.plugins.plateau.decks import _on_joints
    def ground(x, y):
        return np.where(x <= 41.0, 2.0, np.where(x <= 52.0, 1.0, np.where(x < 78.0, -4.0, 2.0)))
    t = _field(ground, (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4),
             shapely.box(42, -30, 44, 30)]                            # 1 m from the abutment: met at its level
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.joined == 1 and h.joined_roads(0).contains(shapely.Point(43.0, 20.0))
    zones = (h.joints(0).buffer(0.3), h.joined_roads(0).buffer(0.05))
    assert _on_joints(np.array([[44.0, 4.0], [42.0, 4.0]]), zones) == pytest.approx(2.0)   # where it leaves


def test_carving_alone_marks_the_terrain_as_estimated_and_a_bridge_over_it_does_not_stop_it(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from doraware.worlds.plugins.plateau.source import _Road
    src = _source(tmp_path, monkeypatch)
    t = _field(lambda x, y: np.where(np.abs(x) < 10.0, 5.0, 0.0), (-60.0, 60.0, -40.0, 40.0), res=1.0)
    owners = [SimpleNamespace(section="6", function="3"), SimpleNamespace(section="1", function="3"),
              SimpleNamespace(section="1", function="3"), SimpleNamespace(section="3", function="3")]
    roads = [_Road(0, "carriageway", shapely.box(-15, -3, 15, 3), "tunnel"),
             _Road(1, "carriageway", shapely.box(-40, -3, -15, 3), "west"),
             _Road(2, "carriageway", shapely.box(15, -3, 40, 3), "east"),
             _Road(3, "carriageway", shapely.box(-3, -40, 3, 40), "a bridge over it")]
    assert not src.terrain_estimated
    src._carve_passages(t, roads, owners, [])
    assert src.terrain_estimated and float(t.sample(0.0, 0.0)) == pytest.approx(0.0, abs=0.05)


def test_measured_decks_are_decided_on_the_datum_of_the_world(tmp_path, monkeypatch):
    """Measured heights are T.P. (Shinjuku: about 40 m); the terrain is relative to the datum."""
    src = _source(tmp_path, monkeypatch)
    src.datum = 40.0
    t = _field(lambda x, y: np.zeros_like(x), (-40.0, 40.0, -20.0, 20.0), res=1.0)
    ring = lambda z: np.array([[-10.0, -3.0, z], [10.0, -3.0, z], [10.0, 3.0, z], [-10.0, 3.0, z]])   # noqa: E731
    assert src._measured_decks(t, {0: [ring(41.5)], 1: [ring(40.5)]}) == {0}   # 1.5 m / 0.5 m above the DEM


def test_a_narrow_bridge_does_not_join_a_road_alongside_on_an_embankment():
    """A one-lane canal bridge (5 m wide): its two end joints total less than 20 m, yet a road
    alongside it 3 m up is not one of its ends."""
    t = _field(lambda x, y: np.where(y > 2.5, 3.0, 0.0), (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -2.5, 80, 2.5), shapely.box(20, -2.5, 40, 2.5), shapely.box(80, -2.5, 100, 2.5),
             shapely.box(42, 2.5, 78, 8.5)]
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert not h.joined_roads(0).intersects(polys[3].buffer(-0.5))
    assert float(h.z(0, np.array([[60.0, 0.0]]))[0]) == pytest.approx(0.0, abs=0.1)


def test_a_wide_short_bridges_ends_are_told_from_side_roads_by_the_roads_direction():
    """20 m span, 40 m wide, side roads 2 m lower along both sides (their joints longer than
    the bridge's span): the approach roads run across its long axis, so they are its ends."""
    t = _field(lambda x, y: np.where(np.abs(y) > 20, 1.0, np.where((x > 40) & (x < 60), -4.0, 3.0)),
               (-40.0, 140.0, -60.0, 60.0), res=1.0)
    polys = [shapely.box(40, -20, 60, 20), shapely.box(-20, -20, 40, 20), shapely.box(60, -20, 120, 20),
             shapely.box(38, 20, 62, 26), shapely.box(38, -26, 62, -20)]
    h = RoadHeights(["3"] * 5, ["3", "1", "1", "1", "1"], polys, t, ElevationParams())
    assert float(h.z(0, np.array([[50.0, 0.0]]))[0]) > 2.5


def test_a_lift_only_the_grade_limit_cuts_is_counted_as_reduced_clearance(monkeypatch):
    """Planned with a steeper ramp than the grade limit allows (forced here: in the built-in
    worlds the plan always fits), the full lift is planned, the grade limit cuts it, and only
    that cut counts the bridge as reduced clearance."""
    monkeypatch.setattr(ElevationParams, "bridge_ramp", property(lambda self: 0.5))
    t = _field(lambda x, y: np.where((x > 49.0) & (x < 57.0), -1.5, 0.0), (0.0, 160.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 120, 4), shapely.box(20, -4, 40, 4), shapely.box(120, -4, 140, 4),
             shapely.box(50, -40, 56, 40)]                            # in a cutting, 10 m from an end
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    lv = h.levels[0]
    assert lv.crossing is not None and lv.lift == pytest.approx(4.0, abs=0.05)   # 5.5 m over -1.5: in full
    assert h.reduced == 1                                             # counted because the limit cut it
    assert float(h.z(0, np.array([[53.0, 0.0]]))[0]) < 0.12 * 14.0   # the deck stays within the limit


def test_a_deck_steep_only_in_the_raw_data_is_not_counted_where_the_blend_flattens_it(monkeypatch):
    """Data rising 40 % over its first 2 m from 0.3 m above the road it joins: blended into
    that road over 40 m (forced here), the deck is gentle there; neither area counts it."""
    import doraware.worlds.plugins.plateau.elevation as elev
    monkeypatch.setattr(elev, "MEASURED_BLEND", 40.0)
    t = _field(lambda x, y: np.zeros_like(x), (-40.0, 80.0, -40.0, 40.0), res=1.0)
    m = np.array([[x, y, z] for x, z in ((0.0, 0.3), (2.0, 1.1), (40.0, 1.1)) for y in (-4.0, 4.0)])
    poly = shapely.box(0, -4, 40, 4)
    polys = [poly, shapely.box(-20, -4, 0, 4)]
    h = RoadHeights(["3", "3"], ["1", "1"], polys, t, ElevationParams(), measured=[m, None])
    assert h.blended == 1
    d = build_decks([(0, "carriageway", poly), (1, "carriageway", polys[1])], h, t, [m, None])
    assert d.steep_area == pytest.approx(0.0) and d.steep_data == pytest.approx(0.0)
