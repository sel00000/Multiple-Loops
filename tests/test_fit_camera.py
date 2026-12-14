"""The initial layout must be recoverable from the same RGB pixels used in training."""

import mujoco as mj
import numpy as np
import pytest

from assembly import fit_camera as camera
from assembly.fit_env import COLORS, HEIGHT, OUTER, InsertionBench

TOLERANCE = 0.00045  # Euclidean centre error in metres


@pytest.fixture(scope="module", autouse=True)
def release_camera():
    yield
    camera.close()


def _check(rgb, expected):
    assert rgb.dtype == np.uint8 and rgb.shape == (192, 256, 3)
    pred = camera.detect(rgb)
    assert pred.shape == (4, 2)
    errors = np.linalg.norm(pred - expected, axis=1)
    assert errors.max() < TOLERANCE, errors * 1000


def test_named_camera_matches_the_rendered_perspective():
    b = InsertionBench(121)
    view = b.model.camera("head_rgb")
    assert b.model.body(b.model.cam_bodyid[view.id]).name == "rig"
    np.testing.assert_allclose(b.data.cam_xpos[view.id], camera.HEAD, atol=1e-7)
    axes = b.data.cam_xmat[view.id].reshape(3, 3)
    expected = np.column_stack((camera.RIGHT, camera.UP, -camera.FORWARD))
    np.testing.assert_allclose(axes, expected, atol=1e-7)
    assert b.model.cam_fovy[view.id] == pytest.approx(camera.FOVY)
    assert camera.FORWARD[0] > 0 and camera.FORWARD[2] < 0
    assert COLORS == camera.SOCKET_RGBA
    assert OUTER == camera.OUTER and HEIGHT == camera.RAIL_HEIGHT


def test_first_frame_across_96_randomized_layouts():
    for seed in range(41000, 41096):
        b = InsertionBench(seed)
        rgb = camera.render(b)
        _check(rgb, b.layout)
        assert b.data.time == 0


def test_observation_is_independent_of_simulator_state_and_order():
    b = InsertionBench(41008)
    m, d = b.model, b.data
    before = {
        k: getattr(d, k).copy()
        for k in ("qpos", "qvel", "ctrl", "mocap_pos", "eq_active")
    }
    image = camera.render(b)
    for k, value in before.items():
        np.testing.assert_array_equal(getattr(d, k), value)
    # Exchange the two pieces and their sockets in the physical scene alone.
    # Colour, not a fixed side or the initial layout table, determines identity.
    swapped = b.layout[[1, 0, 3, 2]]
    for i, name in enumerate("RB"):
        d.joint("free_" + name).qpos[:2] = swapped[i]
        d.mocap_pos[m.body("socket_" + name).mocapid[0], :2] = swapped[2 + i]
    mj.mj_forward(m, d)
    second = camera.render(b)
    assert not np.shares_memory(image, second)
    camera.close()
    _check(image, b.layout)
    _check(second, swapped)
    # Reacquiring a context leaves calibration and pixel orientation unchanged.
    np.testing.assert_array_equal(camera.render(b), second)


@pytest.mark.parametrize("exposure", [0.7, 0.85, 1])
def test_uniform_exposure_range(exposure):
    b = InsertionBench(41006)
    _check(camera.render(b, exposure=exposure), b.layout)


def test_wrong_format_blank_duplicate_and_occluded_views_are_rejected():
    b = InsertionBench(41008)
    rgb = camera.render(b)
    for broken in (rgb.astype(float), rgb[:, 1:], np.zeros_like(rgb), rgb[:, :, ::-1]):
        with pytest.raises(ValueError):
            camera.detect(broken)
    red = np.array([220, 53, 69])
    rows, cols = np.where((rgb == red).all(axis=-1))
    assert rows.size > 50
    a, c = round(rows.mean()), round(cols.mean())
    occluded = rgb.copy()
    occluded[a - 2 : a + 2, c - 2 : c + 2] = 0
    with pytest.raises(ValueError, match="occluded"):
        camera.detect(occluded)
    duplicate = rgb.copy()
    duplicate[15:30, 20:35] = red
    with pytest.raises(ValueError, match="ambiguous"):
        camera.detect(duplicate)
    with pytest.raises(ValueError, match="exposure"):
        camera.render(b, exposure=np.nan)
