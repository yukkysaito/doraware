"""The event camera (simulation/sensor_dvs.py) and its message through the codec."""
import io
import math

import numpy as np
from PIL import Image

from doraware.interfaces import CameraImage, Header
from doraware.interfaces.codec import decode, encode
from doraware.interfaces.sensing import DvsEvents
from doraware.simulation.sensor_dvs import Dvs


def test_a_change_of_n_thresholds_fires_n_events_and_moves_the_reference():
    d = Dvs(0.3)
    d.ref = np.zeros((2, 3))
    log = np.array([[0.0, 0.31, 0.95], [-0.65, 0.29, 0.0]])
    ev = d.update(log, Header())
    got = sorted(zip(ev.y.tolist(), ev.x.tolist(), ev.polarity.tolist()))
    assert got == [(0, 1, 1), (0, 2, 1), (0, 2, 1), (0, 2, 1), (1, 0, -1), (1, 0, -1)]   # 1, 3 and -2 thresholds
    assert np.allclose(d.ref, [[0.0, 0.3, 0.9], [-0.6, 0.0, 0.0]])
    assert len(d.update(log, Header()).x) == 0                                            # unchanged: no events


def _jpeg(px):
    out = io.BytesIO()
    Image.fromarray(px).save(out, format="JPEG", quality=95)
    return CameraImage(width=px.shape[1], height=px.shape[0], data=np.frombuffer(out.getvalue(), np.uint8).copy())


def test_a_square_brightening_fires_positive_events_on_it_only():
    d = Dvs(0.3)
    dark = np.full((32, 32, 3), 60, np.uint8)
    lit = dark.copy()
    lit[8:24, 8:24] = 200                                  # log(200/60) = 1.2: 4 thresholds
    assert d.events(_jpeg(dark), Header()) is None          # the first frame sets the references
    ev = d.events(_jpeg(lit), Header())
    assert (ev.width, ev.height) == (32, 32) and (ev.polarity == 1).all()
    assert ev.x.min() >= 6 and ev.x.max() <= 25 and ev.y.min() >= 6 and ev.y.max() <= 25   # (JPEG edges)
    inside = (ev.x >= 10) & (ev.x < 22) & (ev.y >= 10) & (ev.y < 22)
    assert inside.sum() == 12 * 12 * math.floor(math.log((200 / 255 + 1 / 255) / (60 / 255 + 1 / 255)) / 0.3)


def test_dvs_events_round_trip_through_the_codec():
    ev = DvsEvents(width=4, height=2, x=np.array([0, 3], np.uint16), y=np.array([1, 0], np.uint16),
                   polarity=np.array([1, -1], np.int8))
    back = decode(encode(ev), DvsEvents)
    assert back.x.dtype == np.uint16 and back.x.tolist() == [0, 3] and back.polarity.tolist() == [1, -1]
