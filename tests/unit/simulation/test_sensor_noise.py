"""Camera noise of the sim bridge (simulation/sensor_noise.py): seeded, of the given size."""
import io

import numpy as np
from PIL import Image

from doraware.interfaces import CameraImage
from doraware.simulation.sensor_noise import noisy_camera_image


def _frame(level=128):
    out = io.BytesIO()
    Image.fromarray(np.full((60, 80, 3), level, np.uint8)).save(out, format="JPEG", quality=95)
    return CameraImage(width=80, height=60, data=np.frombuffer(out.getvalue(), np.uint8).copy())


def _pixels(im):
    return np.asarray(Image.open(io.BytesIO(im.data.tobytes())).convert("RGB"), float)


def test_no_noise_keeps_the_frame():
    im = _frame()
    assert noisy_camera_image(im, 0.0, np.random.default_rng(0), 0.95) is im


def test_camera_noise_is_seeded_and_of_the_given_size():
    im = _frame()
    a = noisy_camera_image(im, 8.0, np.random.default_rng(1), 0.95)
    b = noisy_camera_image(im, 8.0, np.random.default_rng(1), 0.95)
    c = noisy_camera_image(im, 8.0, np.random.default_rng(2), 0.95)
    assert np.array_equal(a.data, b.data) and not np.array_equal(a.data, c.data)
    assert (a.width, a.height, a.encoding) == (80, 60, "jpeg")
    d = _pixels(a) - _pixels(im)
    assert abs(d.mean()) < 1.0 and 5.0 < d.std() < 9.0       # JPEG smooths a little of the 8 levels


def test_shot_noise_grows_with_the_signal_and_the_gain():
    """Shot noise: the variance grows with the level (sqrt(shot * level) at 1 sigma); the sensor's
    gain at night multiplies it."""
    def std(level, gain=1.0):
        im = _frame(level)
        return float((_pixels(noisy_camera_image(im, 0.0, np.random.default_rng(3), 0.95, shot=0.5, gain=gain))
                      - _pixels(im)).std())
    dark, bright = std(30), std(200)
    assert dark < bright and 0.7 * np.sqrt(0.5 * 200) < bright < 1.1 * np.sqrt(0.5 * 200)
    assert 2.5 * dark < std(30, gain=4.0) < 4.5 * dark
