"""Terrain height field, draping, painting, road heights and decks of the PLATEAU source
(synthetic inputs, no PLATEAU data)."""
import numpy as np
import pytest
import shapely

from doraware.worlds.plugins.plateau.decks import CLEARANCE, PARAPET, SAG, THICKNESS, build_decks
from doraware.worlds.plugins.plateau.elevation import MIN_SLAB, ROOM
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
    slope = _field(lambda x, y: 0.01 * x)
    funcs, secs, polys = _roads([("5", "1", shapely.box(-40, -5, 40, 5)), ("9020", "1", shapely.box(-5, -40, 5, 40)),
                                 ("3", "1", shapely.box(-40, 10, 40, 20))])
    deck = np.array([[x, y, 6.0 + 0.1 * x] for x in (-40.0, 40.0) for y in (10.0, 20.0)])
    h = RoadHeights(funcs, secs, polys, slope, ElevationParams(), measured=[None, None, deck])
    assert h.kinds() == [EXPRESSWAY, GROUND, MEASURED]
    assert h.z(0, np.array([[20.0, 0.0]]))[0] == pytest.approx(12.2)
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


def test_a_lift_is_zero_at_a_road_the_bridge_meets_at_its_level():
    t = _field(lambda x, y: np.where(np.abs(x - 60.0) < 6.0, -1.0, 0.0), (-20.0, 160.0, -40.0, 40.0))
    polys = [shapely.box(0, -4, 120, 4), shapely.box(-20, -4, 0, 4), shapely.box(120, -4, 140, 4),
             shapely.box(57, -40, 63, 40),                              # crossed (in a cutting)
             shapely.box(110, -40, 114, 40)]                            # met at its level (overlaps, same height)
    h = RoadHeights(["3"] * 5, ["3", "1", "1", "1", "1"], polys, t, ElevationParams())
    assert h.crossings() == 1
    assert h.z(0, np.array([[112.0, 0.0]]))[0] == pytest.approx(0.0, abs=0.15)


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


def test_a_junction_close_to_its_abutment_descends_steeper_and_one_at_the_abutment_is_an_abutment():
    # a road 1.5 m below the deck, 3 m from its abutment: a car does not fit under the deck even with a
    # 12 % lift (1.5 + 0.36 m), and a 12 % descent cannot reach the road: it descends at 50 % (reported)
    def ground(x, y):
        return np.where(x <= 41.0, 2.0, np.where(x <= 47.0, 0.5, np.where(x < 78.0, -4.0, 2.0)))
    t = _field(ground, (0.0, 120.0, -40.0, 40.0), res=1.0)
    polys = [shapely.box(40, -4, 80, 4), shapely.box(20, -4, 40, 4), shapely.box(80, -4, 100, 4),
             shapely.box(43, -30, 45, 30)]
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())
    assert h.junctions == 1 and 0.5 <= h.steep_junction <= 0.75       # 1.5 m over 2-3 m
    z = h.z(0, np.array([[40.0, 0.0], [43.0, 0.0]]))
    assert z[0] == pytest.approx(2.0, abs=0.1) and z[1] == pytest.approx(0.5, abs=1e-6)
    polys[3] = shapely.box(40.2, -30, 42, 30)                         # touching the abutment: no ramp fits,
    h = RoadHeights(["3"] * 4, ["3", "1", "1", "1"], polys, t, ElevationParams())    # it is an abutment
    assert h.junctions == 0 and h.joined == 1
    assert h.z(0, np.array([[41.5, 0.0]]))[0] == pytest.approx(float(t.sample(41.5, 0.0)), abs=1e-6)   # its height
    assert h.z(0, np.array([[40.0, 0.0]]))[0] == pytest.approx(2.0, abs=0.3)    # and the approach road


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
    # (15 m from the abutment) or a junction (4 m from it)
    def ground(x, y):
        return np.where(x <= 41.0, 2.0, np.where(x < 78.0, 0.5, 2.0))
    t = _field(ground, (0.0, 120.0, -40.0, 40.0), res=1.0)
    for x0, kind in ((55.3, "crossing"), (44.3, "junction")):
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
