"""Tests for the satellite campaign, including the control/data boundary."""

import json
import socket
import time
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from assembly import apriltag as tags
from assembly import experience as xp
from assembly.campaign_dual import catalog
from assembly.control import Arm
from assembly.episodes import digest
from assembly.grounded import GroundedPolicy, text_fit
from assembly.learning import human_segments
from assembly.remote import UMI, Authority, Bridge, choose
from assembly.scene import DT, TASKS, layout
from assembly.sensors import Projection
from assembly.transfer_cases import CASES


def test_catalogue_is_exact(tmp_path):
    assert len(CASES) == 26 and sum(int(c.scored) for c in CASES.values()) == 24
    for key in CASES:
        (tmp_path / f"{key}_assembly.mp4").touch()
    assert set(catalog(tmp_path)) == set(CASES)
    (tmp_path / "08_duplicate.mp4").touch()
    with pytest.raises(ValueError, match="mismatch"):
        catalog(tmp_path)


def test_reuse_on_validation_only():
    def example(n):
        return {
            "split": "val",
            "index": 1,
            "layout": [[1, 2]],
            "task": "part_fit",
            "outcome": {s: i < n for i, s in enumerate(xp.STAGES)},
        }

    reports = {name: {"trials": [example(4)]} for name in xp.CANDIDATES}
    assert xp.select(reports)["policy"] == "pocket"
    reports["guided"]["trials"] = [example(5)]
    assert xp.select(reports)["policy"] == "guided"
    reports["pocket"]["trials"][0]["split"] = "test"
    with pytest.raises(ValueError, match="validation"):
        xp.select(reports)
    reports["pocket"]["trials"] = [example(3) | {"index": 7}]
    with pytest.raises(ValueError, match="unpaired"):
        xp.select(reports)


def test_changed_weights_cannot_be_reused(tmp_path):
    k = "part_fit"
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "skills").mkdir()
    file = tmp_path / "checkpoints/grounded.npz"
    file.write_bytes(b"v1")
    (tmp_path / "checkpoints/pocket_part_fit.pt").write_bytes(b"p1")
    card = {
        "task": k,
        "policy": "guided",
        "split": "val",
        "mujoco": mj.__version__,
        "weights": xp.fingerprints(tmp_path, k),
    }
    (tmp_path / "skills/part_fit.json").write_text(json.dumps(card))
    assert xp.recall(tmp_path, k) == card
    file.write_bytes(b"v2")
    with pytest.raises(ValueError, match="stale"):
        xp.recall(tmp_path, k)


def test_second_language_stage_rejects_wrong_task(tmp_path):
    from assembly.dm05_intent import LABELS

    vocab, w = text_fit()
    path = tmp_path / "checkpoints/grounded.npz"
    path.parent.mkdir()
    np.savez(path, labels=LABELS, text=w, vocab=vocab, weights=np.zeros((6, 5, 89, 4)))
    path.with_suffix(".json").write_text(
        json.dumps({"sha256": digest(path), "dt": DT, "gravity": "earth"})
    )
    for k, t in TASKS.items():
        assert GroundedPolicy(tmp_path, k, t.prompt).info["steps"] == 89
    for prompt in (TASKS["part_fit"].prompt, "???"):
        with pytest.raises(ValueError, match="abstained"):
            GroundedPolicy(tmp_path, "panel_mount", prompt)


def test_learning_windows_do_not_cross_clutch():
    data = {
        "phase": np.array(["hold", "human", "human", "hold", "hold", "human", "human", "human"]),
        "time": np.arange(8) * DT,
        "action": np.arange(8),
    }
    filtered, windows = human_segments(data)
    assert filtered["action"].tolist() == [1, 2, 5, 6, 7]
    assert np.max(windows[:2]) == 1 and np.min(windows[2:]) == 2


def test_umi_loopback_interrupt_and_timeout():
    obs = SimpleNamespace(tcp=np.array([0.6, 0.0, 0.37]), rotation=np.eye(3))
    auth = Authority(object(), UMI({}), "automatic")
    with Bridge(0) as server, socket.create_connection(server.server_address, timeout=2) as client:
        for seq in (0, 1):
            packet = {
                "seq": seq,
                "stamp": time.time(),
                "enable": bool(seq),
                "tracked": True,
                "position_m": [0.0, 0.0, 0.0],
                "quaternion_xyzw": [0, 0, 0, 1],
                "width_m": 0.08,
            }
            client.sendall((json.dumps(packet) + "\n").encode())
            assert client.recv(32).endswith(b"\n")
            auth.drain(server.events, obs)
        assert auth.policy is None and auth.umi.active
        assert auth.umi.command(None, obs, time.time() + 1.0) is None
        assert auth.umi.reason == "tracking_timeout"
        auth.umi.accept(packet, obs, time.time())
        assert not auth.umi.active and auth.umi.reason == "stale_or_out_of_order"


def test_refusal_does_not_launch_policy(monkeypatch):
    from assembly import operate

    monkeypatch.setattr(operate, "decide", lambda *_: {"allowed": False, "reason": "ambiguous"})
    assert choose(SimpleNamespace(policy="guided"), SimpleNamespace(rgb=None), None) == (
        None,
        "ambiguous",
    )


@pytest.mark.parametrize("pair", [True, False])
def test_rendered_apriltag_pose_and_rejection(pair):
    from assembly.fit_env import InsertionBench

    if pair:
        rig = InsertionBench(62000)
        expected, ids = rig.layout, tags.PAIR
    else:
        rig = Arm("panel_mount")
        rig.reset("test", 3)
        expected, ids = layout("test", 3)[:, :2], tags.TABLE
    cam = "head_rgb" if pair else "overhead"
    q = rig.data.qpos.copy()
    rgb, depth, cal, truth = tags.render(rig, ids, cam)
    assert np.array_equal(rig.data.qpos, q)
    obs = tags.estimate(rgb, cal, ids, depth)
    assert np.max(np.abs(tags.check(obs, pair) - expected)) < 0.001
    mono = tags.estimate(rgb, cal, ids)
    for key, point in truth.items():
        d = np.linalg.norm(point - cal.origin)
        assert abs(obs[key]["range_m"] - d) < 0.001
        assert abs(mono[key]["range_m"] - d) < 0.03
        assert 0 < mono[key]["z_m"] < mono[key]["range_m"]
    with pytest.raises(ValueError, match="tag_ids"):
        tags.estimate(np.zeros_like(rgb), cal, ids, depth)
    with pytest.raises(ValueError, match="depth_disagreement"):
        tags.estimate(rgb, cal, ids, depth, size=tags.SIZE * 1.25)
    with pytest.raises(ValueError, match="depth_missing"):
        tags.estimate(rgb, cal, ids, np.zeros_like(depth))
    if not pair:
        # With the tag mode active, no fallback to coloured markers is allowed.
        p = Projection(
            {
                "resolution": [2, 2],
                "fovy": 36,
                "origin": [0, 0, 0],
                "rotation": np.eye(3),
                "apriltag": json.loads(json.dumps(obs)),
            }
        )
        np.testing.assert_allclose(p.anchors(None, None), expected, atol=0.001)
        p.tags = {}
        with pytest.raises(ValueError, match="tag_id"):
            p.anchors(np.zeros_like(rgb), depth)
