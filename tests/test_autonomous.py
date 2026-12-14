import itertools

import pytest

from assembly.autonomous import evaluate_table, run
from assembly.mission import held_out
from assembly.workcell import Workcell

BODY = "위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘"
KIT = ("part_fit", "satellite_join", "panel_mount")


@pytest.mark.parametrize(
    "bad",
    [
        "핀을 끼우지 마",
        "태양광 패널을 장착하고 폭풍을 재워 줘",
        "핀을 끼우고 핀을 끼워",
        "핀을 뽑아",
        "B에서 A로 블록을 옮겨",
    ],
)
def test_entire_plan_veto(bad):
    r = run(bad)
    assert r["success"] is False and r["steps"] == 0 and r["reason"] != "success"


def test_missing_part_aborts_before_first_action():
    r = evaluate_table(BODY, KIT[:2], "val", 20)
    assert not r["success"] and r["steps"] == 0 and "visible" in r["reason"]


def test_persistent_and_fresh_observation(monkeypatch):
    clocks = []
    observe = Workcell.observe

    def check(self):
        clocks.append(self.arm.data.time)
        return observe(self)

    monkeypatch.setattr(Workcell, "observe", check)
    r = evaluate_table(BODY, KIT, "val", 30)
    assert r["success"], r
    assert r["plan"] == ["satellite_join", "panel_mount", "part_fit"]
    assert len(clocks) >= 4 and all(a < b for a, b in itertools.pairwise(clocks))
    assert r["scores"]["satellite_join"]["retained_ticks"] == 214


def test_retry_no_rewind(monkeypatch):
    original = Workcell.step

    def drop(self, action):
        if self.arm.data.time < 9:
            action = action.copy()
            action[-1] = 0
        original(self, action)

    monkeypatch.setattr(Workcell, "step", drop)
    r = evaluate_table(held_out()["peg_in_hole"], ("peg_in_hole",), "val", 21)
    assert r["success"] and r["steps"] >= 178
    assert sum(e["type"] == "retry" for e in r["events"]) == 1


def test_bounded_retry(monkeypatch):
    original = Workcell.step

    def jam(self, action):
        action = action.copy()
        action[-1] = 0
        original(self, action)

    monkeypatch.setattr(Workcell, "step", jam)
    r = evaluate_table(held_out()["pick_place"], ("pick_place",), "val", 22)
    assert r["success"] is False and 178 <= r["steps"] < 267
    assert r["scores"]["pick_place"]["reason"] == "no_grasp"
