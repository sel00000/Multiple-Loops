"""Catch any frame difference, including those after the first policy observation."""

import numpy as np
import pytest

from assembly.fit_compare_data import FIELDS, verify_rows


def test_incomplete_and_changed_regenerated_data():
    ep = {k: np.zeros((3, 1)) for k in FIELDS} | {"seed": 41000}
    assert verify_rows([ep], [ep]) == (1, 3)
    for field in FIELDS:
        new = ep | {field: ep[field].copy()}
        new[field][-1] = 0.1
        with pytest.raises(ValueError, match=field):
            verify_rows([ep], [new])
    with pytest.raises(ValueError, match="provenance"):
        verify_rows([ep], [ep | {"seed": 41001}])
    with pytest.raises(ValueError):
        verify_rows([ep], [])
    with pytest.raises(ValueError, match="empty"):
        verify_rows([], [])
