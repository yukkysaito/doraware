"""The camera's lens (simulation/sensor_lens.py): the Brown-Conrady model, the pinhole render
it needs, and frames and depth images remapped through it."""
import io
import math
import zlib

import numpy as np
import pytest
from PIL import Image

from doraware.interfaces import CameraImage
from doraware.interfaces.sensing import DEPTH_ENCODING, depth_m
from doraware.simulation.sensor_lens import distort, lens_camera_image, lens_depth_image, render_size, undistort

BARREL = [-0.25, 0.05, 0.0005, -0.0003, 0.0]
W, H, FOV = 160, 90, math.radians(90.0)


def test_undistort_inverts_the_model():
    x, y = np.meshgrid(np.linspace(-1.0, 1.0, 21), np.linspace(-0.6, 0.6, 13))
    xd, yd = distort(x, y, BARREL)
    xu, yu = undistort(xd, yd, BARREL)
    assert np.abs(xu - x).max() < 1e-6 and np.abs(yu - y).max() < 1e-6


def test_barrel_distortion_needs_a_wider_render_with_the_same_focal_length():
    assert render_size(W, H, FOV, [0.0] * 5) == (W, H, FOV)
    w, h, fov = render_size(W, H, FOV, BARREL)
    assert w > W and h > H and fov > FOV
    assert w / 2 / math.tan(fov / 2) == pytest.approx(W / 2 / math.tan(FOV / 2))   # the same focal length


def _jpeg(px):
    out = io.BytesIO()
    Image.fromarray(px).save(out, format="JPEG", quality=95)
    return np.frombuffer(out.getvalue(), np.uint8).copy()


def test_a_line_in_the_pinhole_render_lands_where_the_model_puts_it():
    """A bright column at the ray x = 0.6 (normalised) in the render appears in the frame at
    the distorted x of that ray on the centre row; the frame has the configured size and lens."""
    w, h, fov = render_size(W, H, FOV, BARREL)
    f = w / 2 / math.tan(fov / 2)
    px = np.full((h, w, 3), 100, np.uint8)                      # the scene: grey everywhere
    col = int(round(0.6 * f + w / 2 - 0.5))
    px[:, col - 1:col + 2] = 255
    im = lens_camera_image(CameraImage(width=w, height=h, fov=fov, data=_jpeg(px)), W, H, FOV, BARREL, 0.95)
    assert (im.width, im.height, im.fov) == (W, H, FOV) and im.distortion.tolist() == pytest.approx(BARREL)
    out = np.asarray(Image.open(io.BytesIO(im.data.tobytes())).convert("L"), float)
    xd, _ = distort(np.array([(col + 0.5 - w / 2) / f]), np.array([0.0]), BARREL)
    expect = xd[0] * f + W / 2 - 0.5
    row = out[H // 2]
    assert abs(float(np.argmax(row)) - expect) <= 1.0
    assert out.min() > 90                                        # every pixel sees the scene: no black border
    assert lens_camera_image(im, W, H, FOV, [0.0] * 5, 0.95) is im   # no distortion: as rendered


def test_a_segmentation_image_is_remapped_without_blending_classes():
    from doraware.interfaces.sensing import LABEL_ENCODING, labels
    w, h, fov = render_size(W, H, FOV, BARREL)
    ids = np.where(np.arange(w)[None, :] < w // 2, 1, 13).repeat(h, 0).astype(np.uint8)
    img = CameraImage(width=w, height=h, fov=fov, encoding=LABEL_ENCODING,
                      data=np.frombuffer(zlib.compress(ids.tobytes()), np.uint8).copy())
    out = labels(lens_depth_image(img, W, H, FOV, BARREL))
    assert out.shape == (H, W) and set(np.unique(out).tolist()) == {1, 13}


def test_a_depth_image_is_remapped_without_blending_depths():
    w, h, fov = render_size(W, H, FOV, BARREL)
    cm = np.where(np.arange(w)[None, :] < w // 2, 500, 2000).repeat(h, 0).astype("<u2")
    img = CameraImage(width=w, height=h, fov=fov, encoding=DEPTH_ENCODING,
                      data=np.frombuffer(zlib.compress(cm.tobytes()), np.uint8).copy())
    out = lens_depth_image(img, W, H, FOV, BARREL)
    d = depth_m(out)
    assert d.shape == (H, W) and set(np.unique(d).tolist()) == {5.0, 20.0}
