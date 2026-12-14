import json

import numpy as np
import pytest

from assembly.unified_model import Model
from assembly.workcell import PARTS
from scripts.goal_assembly import choose, objective


def observation(key, x):
    height = PARTS[key].pinch_height
    return {"source": np.r_[x, -0.15, height], "goal": np.r_[x, 0.15, height], "done": False}


def test_order_responds_to_vision():
    m = Model.load()
    keys = ["peg_in_hole", "part_fit"]
    plan = choose(m, {k: observation(k, x) for k, x in zip(keys, (0.60, 0.81))})
    other = choose(m, {k: observation(k, x) for k, x in zip(keys, (0.81, 0.60))})
    assert plan == keys and other == keys[::-1]


def test_precedence():
    keys = ["part_fit", "panel_mount", "satellite_join"]
    assert (
        choose(Model.load(), {k: observation(k, x) for k, x in zip(keys, (0.60, 0.39, 0.81))})
        == keys[::-1]
    )


@pytest.mark.parametrize(
    "text",
    [
        "작업대의 부품 두 개를 전부 조립해 줘",
        "작업대 부품 세 개를 모두 조립하지 마",
        "작업대 부품 한 개를 조립할까?",
    ],
)
def test_no_partial(text):
    r = objective(text, ("pick_place", "part_fit", "peg_in_hole"), 81)
    assert not r["success"] and not r["steps"]
    json.dumps(r, allow_nan=False)


def test_high_level():
    r = objective(
        "작업대의 부품 세 개를 모두 조립해 줘", ("part_fit", "panel_mount", "satellite_join"), 82
    )
    assert r["success"] and r["plan"] == ["satellite_join", "panel_mount", "part_fit"]
    assert [len(e["remaining"]) for e in r["events"] if e["type"] == "replan"] == [3, 2, 1]
