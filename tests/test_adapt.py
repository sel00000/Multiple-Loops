import pytest

from assembly.adapt import BASE, VAL, adapt, approve, select
from assembly.mission import held_out
from assembly.unified_model import DEFAULT, Model


def row(split, i, gain, ok):
    return {
        "split": split,
        "index": VAL[i % 4][0],
        "handle_x": VAL[i % 4][1],
        "success": ok,
        "gain": gain,
    }


def test_reject_leak_and_regression():
    b = [row("val", i, 0, False) for i in range(4)]
    c = [row("val", i, 1, True) for i in range(4)]
    assert approve(b, c, 1.0)
    assert not approve(b, c[:-1], 1.0)
    assert not approve(b, c[:3] + [c[-2]], 1.0)
    assert not approve(b, c[:3] + [row("val", 3, 1, False)], 1.0)
    assert not approve(b, c[:3] + [row("test", 3, 1, True)], 1.0)
    with pytest.raises(ValueError):
        select(c)
    assert not approve(c, c, 1.0)
    assert not approve(b, c, 0.5)


def test_no_overwrite(tmp_path):
    old = tmp_path / "existing.npz"
    old.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        adapt(BASE, old, held_out()["sensor_insert"])
    assert old.read_bytes() == b"preserve"


def test_only_selected_parameter_changed():
    import numpy as np

    b, m = Model.load(BASE), Model.load(DEFAULT)
    assert m.metadata["parent"] == b.sha256
    assert set(b.a) == set(m.a)
    idx = m.table.index("sensor_insert")
    for k, v in b.a.items():
        if k == "gain":
            assert np.where(v != m.a[k])[0].tolist() == [idx]
        else:
            np.testing.assert_array_equal(v, m.a[k])
    assert m.metadata["revision"] == 1
