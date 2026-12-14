import pytest

from assembly.mission import held_out
from scripts.assemble import execute


@pytest.mark.parametrize(
    "text",
    ["작업대 부품 세 개를 모두 조립하지 마", "패널을 장착하지 마", "양팔로 블록을 세 개 집어줘"],
)
def test_no_unsafe_fallback(text):
    r = execute(text)
    assert r["success"] is False and r["steps"] == 0


def test_training_seed_refused():
    r = execute(held_out()["pair"], index=41000)
    assert r["reason"] == "pair_training_seed" and not r["steps"]


def test_friction_mobile_bodies():
    import mujoco

    def observe(rig):
        assert not (rig.model.eq_type == mujoco.mjtEq.mjEQ_WELD).any()

    r = execute(held_out()["case:01"], index=3120, hook=observe)
    stat = r["scores"]["case:01"]
    assert r["success"] is True and stat["matched"] == 4 and stat["welds"] == 0
    assert stat["pressure_samples"] > 2000 and stat["min_force_n"] > 0


def test_external_reference_mismatch_prevents_motion():
    from assembly.scene import ROOT

    file = ROOT / "results/autonomy/novel/reference_0.npz"
    r = execute(held_out()["case:14"], reference=file)
    assert not r["steps"] and not r["success"]


def test_reject_malformed_world():
    for parts in [[], ["part_fit", "part_fit"], ["pin", 2]]:
        assert execute("커넥터를 끼워", parts=parts)["steps"] == 0
