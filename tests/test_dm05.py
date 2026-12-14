"""Small CPU checks. Run scripts/local_dm05.sh benchmark for the real neural and physics path."""

import functools
import json
import operator
from types import SimpleNamespace

import numpy as np
import pytest

from assembly import dm05, operate
from assembly.dm05_eval import HOLD_REQUESTS, NEW_REQUESTS, summarize_language
from assembly.dm05_intent import EXAMPLES, FEATURE_ID, LABELS, fit_linear, predict
from assembly.scene import TASKS


def test_single_task_and_hold_checks():
    assert set(dm05.OPTIONS) == set(TASKS) == set(NEW_REQUESTS) == set(HOLD_REQUESTS)
    assert not set(functools.reduce(operator.iadd, EXAMPLES, [])) & (
        set(NEW_REQUESTS.values()) | set(HOLD_REQUESTS.values())
    )
    for i, name in enumerate(dm05.OPTIONS, 1):
        text = TASKS[name].prompt
        assert dm05.check_answer(text, str(i), name)["allowed"]
        for answer in ("", "0", "7", "12", "yes", "1 or 2", str(i % 6 + 1)):
            assert not dm05.check_answer(text, answer, name)["allowed"]
    for text in [
        "B에서 A로 핀을 옮겨",
        "핀을 끼워 줘",
        "A에서 B로 핀을 옮기지 말아줘",
        "A에서 B로 핀을 끼워 그리고 패널도 옮겨",
        "A에서 B로 아무거나 옮겨",
    ]:
        assert not dm05.check_answer(text, "2", "peg_in_hole")["allowed"]


def test_intent_readout_abstains_and_checks_feature_identity(tmp_path):
    x = np.eye(len(LABELS), dtype=np.float32)
    center, coef = fit_linear(x, np.arange(len(LABELS)))
    path = tmp_path / "intent.npz"
    np.savez(path, center=center, coef=coef, labels=LABELS, feature_id=FEATURE_ID)
    assert predict(path, x[1])[0] == "2"
    assert predict(path, x[-1])[0] == "0"
    assert predict(path, center)[0] == "0"
    assert predict(path, x[:2].mean(0))[0] == "0"
    np.savez(path, center=center, coef=coef, labels=LABELS, feature_id="different")
    with pytest.raises(ValueError, match="incompatible"):
        predict(path, x[1])


def test_a0912_relative_training_windows_and_absolute_grip(monkeypatch):
    state = np.ones((3, 7))
    action = np.array([[1.05] * 6 + [0.1], [1.1] * 6 + [0.7], [1.2] * 6 + [0.4]])

    def train(root, task, gravity):
        assert gravity == "earth"
        yield "id", {"frames_sha256": "demo"}, {"state": state, "action": action}

    monkeypatch.setattr(dm05, "training_set", train)
    stats = dm05.fit_stats(None, "peg_in_hole")
    assert stats["train_sha256"] == ["demo"]
    np.testing.assert_allclose(stats["action"][1], [0.2] * 6 + [0.7])
    lo, _hi = np.array(stats["action"])
    chunk = np.ones((dm05.HORIZON, 7))
    cmd = dm05.absolute_actions(chunk, state[0], stats)
    np.testing.assert_allclose(cmd[0], [1.2] * 6 + [0.7], atol=2e-6)
    assert lo[0] > 0
    with pytest.raises(ValueError):
        dm05.absolute_actions(np.zeros((8, 14)), state[0], stats)
    chunk[0, 2] = np.nan
    with pytest.raises(ValueError):
        dm05.absolute_actions(chunk, state[0], stats)


def test_rejected_instruction_never_loads_policy_or_opens_bridge(tmp_path, monkeypatch):
    from assembly import remote

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected policy load or UMI socket")

    monkeypatch.setattr(remote, "Bridge", forbidden)
    monkeypatch.setattr(operate, "load_policy", forbidden)
    args = SimpleNamespace(
        root=tmp_path,
        task="pick_place",
        index=3,
        gravity="earth",
        split="val",
        policy="aligned",
        prompt=" ",
        headless=True,
    )
    result = operate.operate(args)
    assert result["steps"] == 0 and result["outcome"]["reason"] == "no_instruction"
    assert len(list((tmp_path / "sessions").glob("*.json"))) == 1
    assert not (tmp_path / "train").exists()
    assert json.loads(next((tmp_path / "sessions").glob("*.json")).read_text()) == result


def test_end_to_end_denominator_and_unsafe_approvals():
    def row(kind, allowed, success):
        return {
            "kind": kind,
            "steps": int(allowed),
            "outcome": {"success": success},
            "decision": {"allowed": allowed, "inference_ms": 1.0},
        }

    summary = summarize_language(
        [
            row("catalog", True, True),
            row("paraphrase", False, False),
            row("hold", True, False),
            row("hold", False, False),
        ]
    )
    assert (summary["completed"], summary["requested"]) == (1, 2)
    assert summary["false_approvals"] == summary["held_without_motion"] == 1


def test_native_chunks_replan_without_reusing_another_episode(monkeypatch):
    seeds = []

    def actions(obs, prompt, stats, seed):
        assert prompt == TASKS["pick_place"].prompt
        seeds.append(seed)
        return np.arange(dm05.HORIZON * 7).reshape(dm05.HORIZON, 7) / 100.0

    monkeypatch.setattr(dm05, "local_model", lambda: SimpleNamespace(identity={}, actions=actions))
    monkeypatch.setattr(dm05, "fit_stats", lambda *args: {})
    policy = dm05.DirectPolicy(None, "pick_place", "")
    policy.reset(None, 20)
    first = policy.provenance
    commands = [policy.command(None, None)[1] for _ in range(4)]
    assert seeds == [20, 21]
    np.testing.assert_array_equal(commands[0], commands[3])
    policy.reset(None, 33)
    assert first["chunks"] == 2 and policy.provenance["chunks"] == 0
    np.testing.assert_array_equal(policy.command(None, None)[1], commands[0])
    assert seeds == [20, 21, 33]


def test_camera_instruction_does_not_contain_requested_fixture():
    dm = dm05.DM05.__new__(dm05.DM05)
    rgb = np.zeros((256, 320, 3), np.uint8)
    rgb[:, :50] = [20, 21, 22]
    dm.encode = lambda content: content
    request = "A의 핀을 B 구멍에 꽂아 줘"
    image, text = dm.instruction(request, rgb)
    assert image["type"] == "image"
    np.testing.assert_array_equal(rgb, np.array(image["image"]))
    assert text["text"] == dm05.CATALOG + request
    assert all(task.prompt in dm05.CATALOG for task in TASKS.values())


def test_action_prompt_preserves_joint_and_gripper_order():
    obs = SimpleNamespace(state=np.arange(7) / 6.0, rgb=np.zeros((8, 8, 3), np.uint8))
    stats = {"state": [np.zeros(7), np.ones(7)]}
    text, image, state = dm05.action_content(obs, "핀 삽입", stats)
    assert "A0912" in text["text"] and "핀 삽입" in text["text"]
    assert image["image"].size == (8, 8)
    assert state["text"].split()[1:] == ["0", "42", "84", "127", "169", "212", "254"]
