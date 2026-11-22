"""The camera's glass and gain (simulation/sensor_optics.py): dirt, rain drops and flare,
seeded and off by default."""
import io

import numpy as np
from PIL import Image

from doraware.interfaces import CameraImage
from doraware.simulation.sensor_optics import LensSurface, drop_centres, low_light_gain

W, H = 320, 180


def _frame(px):
    out = io.BytesIO()
    Image.fromarray(px).save(out, format="JPEG", quality=95)
    return CameraImage(width=px.shape[1], height=px.shape[0], data=np.frombuffer(out.getvalue(), np.uint8).copy())


def _pixels(im):
    return np.asarray(Image.open(io.BytesIO(im.data.tobytes())).convert("RGB"), float)


def _scene():
    """Sky above, a dark road below, a vertical pole: detail a smudge or a drop changes."""
    px = np.zeros((H, W, 3), np.uint8)
    px[: H // 2] = (150, 180, 220)
    px[H // 2:] = (60, 60, 60)
    px[:, 70:74] = (20, 20, 20)
    return px


def test_nothing_configured_keeps_the_frame():
    im = _frame(_scene())
    assert LensSurface({}, 0, "rain", "night").apply(im, 1.0, 0.95) is im
    assert LensSurface({"rain_drops": 10}, 0, "clear").apply(im, 1.0, 0.95) is im   # drops only in rain


def test_low_light_gain_by_time_of_day():
    assert low_light_gain("day", 4.0) == 1.0 and low_light_gain("night", 4.0) == 4.0
    assert low_light_gain("evening", 4.0) == 2.5


def test_dirt_is_fixed_on_the_glass_and_seeded():
    a, b, c = (LensSurface({"dirt": 0.6}, s) for s in (1, 1, 2))
    assert np.array_equal(a.dirt_mask(H, W), b.dirt_mask(H, W))
    assert not np.array_equal(a.dirt_mask(H, W), c.dirt_mask(H, W))
    m = a.dirt_mask(H, W)
    assert 0.0 <= m.min() and m.max() <= 0.95 and (m > 0.1).mean() > 0.05
    im = _frame(_scene())
    f1, f2 = a.apply(im, 0.0, 0.95), a.apply(im, 5.0, 0.95)
    assert np.array_equal(f1.data, f2.data)                              # does not move
    d = np.abs(_pixels(f1) - _pixels(im)).mean(axis=2)
    assert d[m > 0.4].mean() > 3.0 * max(d[m < 0.02].mean(), 0.5)       # changed under the smudges only


def test_rain_drops_arrive_run_down_and_dry_deterministically():
    cfg = {"rain_drops": 12}
    a, b = LensSurface(cfg, 4, "rain"), LensSurface(cfg, 4, "rain")
    ts = np.arange(0.0, 20.0, 0.1)
    na = [len(a.drops(t)) for t in ts]
    assert na == [len(b.drops(t)) for t in ts]                           # seeded
    assert 6 <= np.mean(na) <= 18                                        # about that many at a time
    c = LensSurface(cfg, 4, "rain")
    for t in ts[::7]:                                                    # the same drops at fewer queries
        assert np.array_equal(drop_centres(c, t, (W, H)), drop_centres(LensSurface(cfg, 4, "rain"), t, (W, H)))
    s = LensSurface(cfg, 4, "rain")
    first = s.drops(0.0)[0]
    p0 = drop_centres(s, 0.0, (W, H))[0]
    later = [d for d in s.drops(0.5) if d is first]
    if later:                                                            # still there: lower, smaller
        p1 = drop_centres(s, 0.5, (W, H))[[d is first for d in s.drops(0.5)].index(True)]
        assert p1[1] >= p0[1] and p1[2] < p0[2]
    assert not any(d is first for d in s.drops(first.born + first.life + 0.01))   # gone


def test_a_drop_shows_the_scene_inverted_and_blurred():
    """Over the horizon a drop shows the sky below and the road above (it is a small lens)."""
    s = LensSurface({"rain_drops": 1}, 0, "rain")
    from doraware.simulation.sensor_optics import Drop
    s._drops = [Drop(born=0.0, life=100.0, u=0.25, v=0.5, radius=0.1, slide=0.0)]
    s._drop_clock = 1e9
    out = _pixels(s.apply(_frame(_scene()), 0.0, 0.95))
    cx, cy, r = 0.25 * W, 0.5 * H, 0.1 * W
    above, below = out[int(cy - 0.5 * r), int(cx)], out[int(cy + 0.5 * r), int(cx)]
    assert above.mean() < 110 < below.mean()                             # road above, sky below
    assert np.abs(out[5, 140] - _scene()[5, 140]).max() < 6              # nothing outside it


def test_flare_streak_and_ghost_of_a_saturated_source():
    px = _scene()
    px[20:26, 40:46] = 255                                               # a lamp, top left
    s = LensSurface({"flare": 1.0}, 0)
    im = _frame(px)
    out, before = _pixels(s.apply(im, 0.0, 0.95)), _pixels(im)
    d = (out - before).mean(axis=2)
    assert d[23, 80] > 10.0 and abs(d[60, 43]) < 2.0                     # the horizontal streak, not below
    gy, gx = int(H / 2 + (23 - H / 2) * -0.45), int(W / 2 + (43 - W / 2) * -0.45)
    assert d[gy - 3:gy + 4, gx - 3:gx + 4].max() > 10.0                  # a ghost through the centre
    plain = _frame(_scene())                                             # no source: no flare
    assert np.abs(_pixels(s.apply(plain, 0.0, 0.95)) - _pixels(plain)).max() < 6


def test_a_large_clipped_patch_lights_no_flare():
    """A wet road's reflection or a white wall clips over a large area: not a light source."""
    px = _scene()
    px[110:150, 60:180] = 255
    im = _frame(px)
    assert LensSurface({"flare": 1.0}, 0).apply(im, 0.0, 0.95) is im
