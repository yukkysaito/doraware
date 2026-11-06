"""The terrain is cut away under deck parts resting on it (decks.REST), with skirts where it
stands above them: no two surfaces at (nearly) the same height, no gap at the cut."""
import numpy as np
import shapely

from doraware.worlds.plugins.plateau.decks import REST, _clip_below, resting_parts
from doraware.worlds.plugins.plateau.ground import cut, drape, skirts
from doraware.worlds.plugins.plateau.terrain import flat_field


def _field(fn, bounds=(0.0, 20.0, 0.0, 20.0), res=4.0):
    g = flat_field(bounds, res, margin=0.0)
    ny, nx = g.z.shape
    x, y = np.meshgrid(g.x0 + np.arange(nx) * res, g.y0 + np.arange(ny) * res)
    g.z = fn(x, y).astype(float)
    return g


def _area(v, t):
    e1, e2 = v[t[:, 1], :2] - v[t[:, 0], :2], v[t[:, 2], :2] - v[t[:, 0], :2]
    return float(np.sum(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])) / 2.0)


def test_clip_below_keeps_the_part_under_the_limit():
    tri = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    assert np.isclose(shapely.Polygon(_clip_below(tri, np.array([0.0, 2.0, 0.0]), 1.0)).area, 1.5)
    assert len(_clip_below(tri, np.array([2.0, 2.0, 2.0]), 1.0)) == 0
    assert np.allclose(_clip_below(tri, np.zeros(3), 1.0), tri)


def test_resting_parts_are_the_deck_within_rest_of_the_terrain():
    terrain = _field(lambda x, y: 0.3 * x / 20.0)                 # a gentle slope (planar: exact)
    box = shapely.box(2.0, 2.0, 18.0, 18.0)
    # a deck rising from 1 m below to 1 m above the terrain along y (a tunnel portal ramp):
    # it rests where it is within REST of it, i.e. for |y - 10| <= 8 * REST; deeper it stays
    # under the terrain (no trench), higher the terrain stays under it
    def z(xy):
        return terrain.sample(xy[:, 0], xy[:, 1]) - 1.0 + 2.0 * (xy[:, 1] - 2.0) / 16.0
    v, t = drape(box, terrain, z=z)
    parts = resting_parts(v, t, terrain)
    rest = shapely.union_all([p for p, _ in parts])
    assert abs(rest.area - 16.0 * 16.0 * REST) < 1e-6
    assert abs(rest.bounds[1] - (10.0 - 8.0 * REST)) < 1e-9 and abs(rest.bounds[3] - (10.0 + 8.0 * REST)) < 1e-9
    for p, (a, b, c) in parts:                                     # each with its triangle's plane
        x, y = np.asarray(p.exterior.coords).T
        assert np.allclose(a * x + b * y + c, z(np.column_stack([x, y])))
    # well above or well below the terrain: nothing rests
    for dz in (REST + 0.01, -REST - 0.01):
        v, t = drape(box, terrain, z=lambda xy: terrain.sample(xy[:, 0], xy[:, 1]) + dz)
        assert resting_parts(v, t, terrain) == []


def test_cut_removes_the_hole_and_keeps_the_rest_on_the_terrain():
    terrain = _field(lambda x, y: 0.1 * x + 0.05 * y)
    ny, nx = terrain.z.shape
    iy, ix = slice(0, ny - 1), slice(0, nx - 1)
    full_v, full_t = terrain.mesh(iy, ix)
    hole = shapely.box(5.0, 5.0, 11.0, 9.5)
    v, t, n = cut(terrain, iy, ix, hole)
    assert abs(_area(v, t) - (_area(full_v, full_t) - hole.area)) < 1e-6
    centroids = shapely.points(v[t][:, :, :2].mean(axis=1))
    assert not shapely.within(centroids, hole).any()
    assert np.allclose(v[:, 2], 0.1 * v[:, 0] + 0.05 * v[:, 1])       # on the terrain's plane
    e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
    assert (np.cross(e1, e2)[:, 2] > 0).all()                         # upward
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0) and len(n) == len(v)
    # no hole: the mesh unchanged
    v0, t0, _ = cut(terrain, iy, ix, None)
    assert np.array_equal(v0, full_v) and np.array_equal(t0, full_t)


def test_skirts_close_the_step_where_the_terrain_stands_above_the_deck():
    terrain = _field(lambda x, y: np.zeros_like(x))
    hole = shapely.box(4.0, 4.0, 10.0, 8.0)
    # a deck 0.3 m below the terrain: faces 0.3 m high all around, both sides
    sk = skirts(hole, terrain, lambda xy: np.full(len(xy), -0.3))
    v, t = sk
    e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
    assert abs(np.linalg.norm(np.cross(e1, e2), axis=1).sum() / 2.0 - 2 * hole.length * 0.3) < 1e-6
    assert np.isclose(v[:, 2].min(), -0.3) and np.isclose(v[:, 2].max(), 0.0)
    # a deck above the terrain (its slab closes the step) or no deck there: none
    assert skirts(hole, terrain, lambda xy: np.full(len(xy), 0.1)) is None
    assert skirts(hole, terrain, lambda xy: np.full(len(xy), np.nan)) is None
