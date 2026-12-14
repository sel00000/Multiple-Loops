"""Two free parts must physically leave the table and settle in their own sockets."""

import mujoco as mj
import numpy as np
import pytest

from assembly import fit_eval
from assembly.fit_camera import HEAD
from assembly.fit_env import PERIOD, ROOT, STEPS, InsertionBench, expert
from assembly.fit_rollout import HOLD, assess, execute


def test_head_position_only_and_free_parts():
    bench = InsertionBench(1067)
    m = bench.model
    exported = mj.MjModel.from_xml_path(str(ROOT / "models/a0912_v.xml"))
    for model in (exported, m):
        c = model.camera("head_rgb")
        assert model.body(model.cam_bodyid[c.id]).name == "rig"
        np.testing.assert_allclose(c.pos, HEAD)
        assert model.nu == 14 and model.neq == 6
        assert not np.any(model.eq_type == mj.mjtEq.mjEQ_WELD)
        np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
    assert m.nbody == exported.nbody + 2
    assert m.nmocap == 2
    for k in "RB":
        assert m.joint("free_" + k).type[0] == mj.mjtJoint.mjJNT_FREE
        assert m.body("socket_" + k).mocapid[0] >= 0
        assert m.body("cube_" + k).mocapid[0] < 0
    assert (HOLD - 1) * PERIOD == 1.0


def test_grasp_disabled_and_rate_limit():
    bench = InsertionBench(1078)
    commands = expert(bench)
    commands[:, 6::7] = 0
    row, _ = execute(bench, commands)
    assert not row["success"] and row["reason"] == "no_paired_lift"
    commands[1, 0] += 1.0
    row, trace = execute(InsertionBench(1078), commands)
    assert row["reason"] == "rate_limit" and not trace


@pytest.mark.parametrize(
    "column,bad,reason",
    [
        (0, 0.00150001, "position"),
        (1, 1.001, "rotation"),
        (2, -1e-8, "rim_overlap"),
        (3, 0.01749, "not_seated"),
        (4, 0, "not_seated"),
        (5, 0, "motion"),
    ],
)
def test_any_bad_sample_on_either_side_fails_the_entire_fit(column, bad, reason):
    final = np.tile([0.0015, 1.0, 0.0, 0.0175, 1, 1], (HOLD, 2, 1))
    force = np.zeros((STEPS, 2, 2))
    force[138] = 1
    rise = np.zeros((STEPS, 2))
    rise[138] = 0.06
    off, clear = np.ones(HOLD, bool), np.ones(HOLD, bool)

    def result():
        return assess(final, force, rise, off, clear, True)

    assert result()["success"]
    force[138, 0, 0] = 0
    assert result()["reason"] == "no_paired_lift"
    force[138, 0, 0] = 1
    clear[0] = False
    assert result()["reason"] == "not_released"
    clear[0] = True
    final[0, 1, column] = bad
    assert result()["reason"] == reason


def test_vision_failure_counts_as_a_miss(monkeypatch):
    def reject(*args):
        raise ValueError("occluded cube or occupied socket")

    monkeypatch.setattr(fit_eval, "commands", reject)
    row = fit_eval.one(41000, "bc")
    assert row["reason"] == "vision"
    assert fit_eval.stats([row])["rate"] == 0
    assert fit_eval.interval(0, 50)[0] == 0 and fit_eval.interval(50, 50)[1] == 1
