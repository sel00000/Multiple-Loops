from itertools import product

import numpy as np
import pytest

from assembly.fit_camera import close, render
from assembly.fit_env import InsertionBench
from assembly.fit_registration import register, shift


def test_different_layouts_and_light_do_not_move_the_table_borders():
    try:
        ref = render(InsertionBench(301))
        rgb = render(InsertionBench(152), exposure=0.8)
        for x, y in product(range(-2, 3), repeat=2):
            aligned, offset = register(ref, shift(rgb, x, y))
            assert offset == (x, y)
            np.testing.assert_array_equal(aligned[5:-5, 5:-5], rgb[5:-5, 5:-5])
        for broken in (
            np.zeros_like(rgb),
            shift(rgb, 4, 0),
            np.concatenate([rgb[:, :128], shift(rgb, -1, 2)[:, 128:]], axis=1),
        ):
            with pytest.raises(ValueError):
                register(ref, broken)
    finally:
        close()
