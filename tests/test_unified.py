import numpy as np
import pytest

from assembly.control import HOME
from assembly.mission import held_out, phrases
from assembly.scene import TASKS
from assembly.unified_model import DEFAULT, Model, anchors


def test_shared_trajectory_and_counterfactuals():
    model = Model.load(DEFAULT)
    sensor = {
        key: {
            "source": np.array([x, -0.15, TASKS[key].pinch_height]),
            "goal": np.array([x, 0.15, TASKS[key].pinch_height]),
            "done": False,
        }
        for key, x in [("panel_mount", 0.49), ("peg_in_hole", 0.71)]
    }
    motions = []
    for key in sensor:
        text = held_out()[key]
        result = model.command(text, sensor, HOME)
        assert result["key"] == key
        a = result["trajectory"]
        assert a.shape == (89, 4)
        np.testing.assert_allclose(a[21, :3], sensor[key]["source"], atol=0.0001)
        np.testing.assert_allclose(a[69, :3], sensor[key]["goal"], atol=0.0001)
        motions.append(a)
    assert np.linalg.norm(motions[0][21] - motions[1][21]) > 0.2
    sensor["peg_in_hole"]["goal"][0] -= 0.018
    changed = model.command(held_out()["peg_in_hole"], sensor, HOME)["trajectory"]
    assert changed[69, 0] == pytest.approx(motions[1][69, 0] - 0.018, abs=0.0001)
    del sensor["peg_in_hole"]
    with pytest.raises(ValueError):
        model.command(held_out()["peg_in_hole"], sensor, HOME)


def test_model_integrity(tmp_path):
    dst = tmp_path / "unified.npz"
    dst.with_suffix(".json").write_bytes(DEFAULT.with_suffix(".json").read_bytes())
    dst.write_bytes(DEFAULT.read_bytes()[:-3])
    with pytest.raises(ValueError, match="digest"):
        Model.load(dst)


def test_calibrated_anchor_inputs():
    with pytest.raises(ValueError):
        anchors([0, np.nan, 0], [1, 2, 3], HOME)
    with pytest.raises(ValueError):
        anchors([0, 1, 2], [1, 2], HOME)


def test_split_isolation():
    model = Model.load(DEFAULT)
    assert model.metadata["demonstrations"] == {"table": 48, "pair": 96}
    assert not set(model.metadata["training_prompts"]) & set(held_out().values())
    for k, phrases_for_key in phrases().items():
        for text in phrases_for_key:
            assert model.propose(text)[0] == k
