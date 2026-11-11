"""The camera's optical flow (simulation/sensor_flow.py): from depth, instances and motion."""
import math

import numpy as np
import pytest

from doraware.interfaces.sensing import INSTANCE_EGO
from doraware.simulation.sensor_flow import backward_flow, object_motion

W, H, FOV = 64, 36, math.radians(90.0)
F = W / 2 / math.tan(FOV / 2)
NO_LENS = [0.0] * 5


def _u():
    return np.arange(W) + 0.5 - W / 2


def test_driving_at_a_wall_the_scene_flows_out_from_the_centre():
    """The camera 1 m nearer a wall 10 m ahead than in the previous frame: a pixel's point was
    seen 10/11 as far from the centre then."""
    depth = np.full((H, W), 10.0)
    fl = backward_flow(depth, np.zeros((H, W), np.int64), (1.0, 0, 1.5, 0.0), (0.0, 0, 1.5, 0.0), FOV, NO_LENS, {}, 0.1)
    assert fl[H // 2, :, 0] == pytest.approx(_u() * (10 / 11 - 1), abs=1e-3)


def test_turning_the_sky_moves_by_the_turn():
    """The camera turned left by 0.05 rad since the previous frame: the sky (at infinity) straight
    ahead now was 0.05 rad to the left then."""
    depth = np.full((H, W), np.nan)
    fl = backward_flow(depth, np.zeros((H, W), np.int64), (5.0, 2.0, 1.5, 0.05), (4.0, 2.0, 1.5, 0.0), FOV, NO_LENS,
                       {}, 0.1)
    c = W // 2
    expect = math.tan(math.atan(-_u()[c] / F) + 0.05)            # its ray's angle then, + left
    assert fl[H // 2, c, 0] == pytest.approx(-expect * F - _u()[c], abs=1e-3)


def test_an_object_flows_by_its_own_motion_and_the_ego_not_at_all():
    """A static camera; an object 10 m ahead moving left at 1 m/s: 0.1 s before, its points were
    0.1 m to the right (0.01 f px); the ego's pixels have no flow."""
    depth = np.full((H, W), 10.0)
    inst = np.zeros((H, W), np.int64)
    inst[:, 20:40] = 7
    inst[H - 3:, :] = INSTANCE_EGO
    fl = backward_flow(depth, inst, (0.0, 0, 1.5, 0.0), (0.0, 0, 1.5, 0.0), FOV, NO_LENS,
                       {7: (10.0, 0.0, 0.0, 1.0, 0.0)}, 0.1)
    assert fl[H // 2, 30, 0] == pytest.approx(0.01 * F, abs=1e-3) and fl[H // 2, 30, 1] == pytest.approx(0.0, abs=1e-6)
    assert np.abs(fl[H // 2, :20]).max() < 1e-6                    # the static scene beside it
    assert (fl[H - 3:] == 0.0).all()


def test_instances_map_to_the_ground_truth_objects():
    from doraware.interfaces import PerceivedObjects
    o = PerceivedObjects(object_id=np.array([3, 1_000_004, 2_000_009]), x=np.array([1.0, 2.0, 3.0]),
                         y=np.zeros(3), velocity_x=np.array([0.0, 1.0, 2.0]), velocity_y=np.zeros(3),
                         yaw_rate=np.zeros(3))
    m = object_motion(o)
    assert set(m) == {50004, 10} and m[10][2] == 2.0                # an actor, traffic object 9; not obstacle 3


def test_motion_blur_smears_along_the_flow_over_the_shutter():
    """A white line on black with a flow of 20 px to the right over the frame interval; a shutter
    of half the interval smears it over 10 px (the pixels whose point passed it), no shutter not at all."""
    import io
    from PIL import Image
    from doraware.interfaces import CameraImage
    from doraware.simulation.sensor_flow import motion_blurred
    px = np.zeros((20, 64, 3), np.uint8)
    px[:, 40:42] = 255
    buf = io.BytesIO()
    Image.fromarray(px).save(buf, format="JPEG", quality=98)
    im = CameraImage(width=64, height=20, data=np.frombuffer(buf.getvalue(), np.uint8).copy())
    flow = np.zeros((20, 64, 2), np.float32)
    flow[..., 0] = 20.0
    assert motion_blurred(im, flow, 0.0, 0.98) is im
    row = np.asarray(Image.open(io.BytesIO(motion_blurred(im, flow, 0.5, 0.98).data.tobytes())).convert("L"),
                     float)[10]
    lit = np.nonzero(row > 20)[0]
    assert lit.min() >= 28 and lit.min() <= 32 and lit.max() <= 43           # smeared about 10 px back along it
    assert row[30:41].max() < 200                                            # dimmer: spread over the shutter
