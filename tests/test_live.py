"""Live imitation contracts. No offline recordings or pretrained policy needed."""

import json
import time
from queue import SimpleQueue
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from assembly.control import DOWN, Arm
from assembly.episodes import Episode, experiment
from assembly.learning import FixtureFrame
from assembly.live import LiveAuthority, run
from assembly.live_learning import BLOCK, Learner
from assembly.live_model import (
    LEVELS,
    D,
    E,
    H,
    denoising_loss,
    intervention_rows,
    schedule,
)
from assembly.live_policy import ContactProfile, LivePolicy
from assembly.remote import UMI


def make_episode(phases, source="umi", success=True):
    ep = Episode({"split": "train", "source": source, "outcome": {"success": success}})
    tcp = np.array([0.6, 0, 0.3])
    obs = SimpleNamespace(
        tcp=tcp, rotation=DOWN, state=np.zeros(7), rgb=np.zeros((256, 320, 3), np.uint8)
    )
    segment = 0
    for i, phase in enumerate(phases):
        segment += i > 0 and phase != phases[i - 1]
        grip = i / len(phases) if phase in ("human", "scripted") else 99
        ep.append(
            obs,
            np.r_[np.zeros(6), grip],
            phase,
            tcp,
            target_rotation=DOWN,
            segment=segment,
            active_tick=i,
        )
    return ep


FRAME = FixtureFrame(np.array([[0.6, -0.15], [0.6, 0.15]]))


def test_successful_interventions_never_include_policy_holds_or_next_takeover():
    ep = make_episode(["live", "human", "human", "hold", "human", "live", "human"])
    _, _, actions, valid = intervention_rows(ep, FRAME, "umi")
    assert actions.shape == (4, H, 7)
    np.testing.assert_array_equal(valid.sum(1), [2, 1, 1, 1])
    np.testing.assert_allclose(actions[0, :, 6] * 7, [1, 2, 2, 2, 2])
    assert actions.max() < 1
    assert intervention_rows(ep, FRAME, "scripted") is None
    ep.meta["split"] = "val"
    assert intervention_rows(ep, FRAME, "umi") is None
    assert intervention_rows(make_episode(["human"], success=False), FRAME, "umi") is None
    assert intervention_rows(make_episode(["human"], source="replay"), FRAME, "umi") is None
    assert intervention_rows(make_episode(["live", "hold"]), FRAME, "umi") is None


def test_vp_and_masked_loss_match_reference_epsilon_parameterization():
    assert (H, E, LEVELS) == (5, 2, 10)
    t = np.arange(1, LEVELS + 1)
    beta = 1 - np.exp(-0.1 / LEVELS - 0.5 * 9.9 * (2 * t - 1) / LEVELS**2)
    np.testing.assert_allclose(schedule()[1:], np.cumprod(1 - beta), rtol=1e-6)
    alpha = schedule()[[1, 6, 10]].double()
    a = alpha[:, None, None]
    clean = torch.randn(3, H, D, dtype=torch.float64)
    estimate = torch.randn_like(clean, requires_grad=True)
    mask = torch.arange(H)[None] < torch.tensor([[1], [3], [5]])
    noise = torch.randn_like(clean)
    noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
    pred = (noisy - a.sqrt() * estimate) / (1 - a).sqrt()
    expected = (
        ((noise - pred).square() * mask[:, :, None]).sum((1, 2)) / (mask.sum(1) * D) * (H * D)
    ).mean()
    actual = denoising_loss(clean, estimate, mask, alpha)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert estimate.grad[~mask].count_nonzero() == 0


def wait_for(learner, rows):
    with learner.cv:
        assert learner.cv.wait_for(
            lambda: learner.error is not None or learner.snapshot and learner.snapshot.rows >= rows,
            timeout=15,
        )
    return learner.latest()


def test_online_learner_freezes_normalization_and_publishes_immutable_snapshots():
    rows = intervention_rows(make_episode(["human"] * 12), FRAME, "umi")
    with Learner(7, 2, 8, "cpu") as learner:
        assert learner.latest() is None
        learner.add(rows)
        assert learner.latest() is None
        learner.add(rows)
        first = wait_for(learner, 24)
        saved = {k: v.clone() for k, v in first.weights.items()}
        correction = intervention_rows(make_episode(["live", "human"]), FRAME, "umi")
        learner.add(correction)
        second = wait_for(learner, 25)
        assert second.updates >= first.updates + BLOCK
        assert torch.equal(second.weights["action_mean"], first.weights["action_mean"])
        assert not torch.equal(second.weights["input.weight"], first.weights["input.weight"])
        assert all(torch.equal(v, saved[k]) for k, v in first.weights.items())
    assert not learner.worker.is_alive()


def test_handoff_cancels_inflight_query_and_requires_explicit_resume():
    events = SimpleQueue()
    obs = SimpleNamespace(state=np.zeros(7), tcp=np.array([0.6, 0, 0.37]), rotation=DOWN)
    arm = SimpleNamespace(data=SimpleNamespace(ctrl=np.r_[np.zeros(6), 127.5]))
    queue = []

    def send(seq, **kw):
        events.put({"seq": seq, "stamp": time.time(), **kw})

    def interrupt(arm, obs):
        queue.append(1)
        send(2, event="hold")
        return "live", np.ones(7)

    policy = SimpleNamespace(command=interrupt, cancel=queue.clear)
    authority = LiveAuthority(UMI({}), policy)
    send(0, enable=False)
    send(1, event="resume")
    phase, action = authority.command(arm, obs, events)
    assert phase == "hold" and not queue and not authority.automatic
    np.testing.assert_allclose(action, np.r_[np.zeros(6), 0.5])
    send(3, enable=False)
    assert authority.command(arm, obs, events)[0] == "hold"
    send(4, event="resume")
    policy.command = lambda *_: ("live", np.zeros(7))
    assert authority.command(arm, obs, events)[0] == "live"
    send(5, event="disconnected")
    assert authority.command(arm, obs, events)[0] == "hold"
    send(6, event="resume")
    assert authority.command(arm, obs, events)[0] == "hold"


def test_latest_is_read_on_each_query_and_immediately_after_handback(monkeypatch):
    latest = None
    actor = LivePolicy(7, lambda: latest)
    actor.frame = FRAME
    actor.queries = []
    actor.generator = torch.Generator()
    obs = SimpleNamespace(
        tcp=np.array([0.6, 0, 0.3]),
        rotation=DOWN,
        state=np.zeros(7),
        time=0,
        rgb=np.zeros((256, 320, 3), np.uint8),
    )
    with pytest.raises(ValueError, match="waiting_for_training"):
        actor.command(None, obs)

    def publish(n):
        weights = actor.model.state_dict()
        weights["action_mean"] = torch.full((D,), float(n))
        return SimpleNamespace(weights=weights, updates=n, published=time.monotonic())

    monkeypatch.setattr(
        actor.model, "sample", lambda *_: np.tile(actor.model.action_mean.numpy(), (E, 1))
    )
    monkeypatch.setattr(actor, "select", lambda arm, obs, values: values)
    latest = publish(5)
    assert actor.command(None, obs)[1][0] == 5
    latest = publish(10)
    assert actor.command(None, obs)[1][0] == 5
    assert actor.command(None, obs)[1][0] == 10
    latest = publish(15)
    actor.cancel()
    assert actor.command(None, obs)[1][0] == 15
    assert [q["version"] for q in actor.queries] == [5, 10, 15]


def test_fresh_session_commit_and_frozen_evaluation(tmp_path):
    args = SimpleNamespace(
        task="pick_place",
        gravity="earth",
        dual=False,
        root=tmp_path,
        episodes=3,
        steps=89,
        operator="scripted",
        demos=2,
        takeover_at=2,
        start=0,
        autonorm=1,
        batch=16,
        device="cpu",
        calibration=None,
        fast=True,
        seed=7,
        release_profile=False,
        headless=True,
    )
    directory = run(args)
    session = json.loads((directory / "session.json").read_text())
    info, episodes = session["info"], session["episodes"]
    assert info["initial_rows"] == 0 and info["init"] == "random" and info["source"] == "scripted"
    assert episodes[0]["new_rows"] == episodes[1]["new_rows"] == 89
    assert info["rows"] == sum(e["new_rows"] for e in episodes)
    final = json.loads((directory / "episode_0002/episode.json").read_text())
    assert final["queries"][0]["version"] > 0
    assert sum(q["used_ticks"] for q in final["queries"]) == final["counts"]["live"]
    assert (directory / "queries.csv").is_file()
    with pytest.raises(ValueError, match="incompatible"):
        LivePolicy.load(directory, args.task, "zero")
    actor = LivePolicy.load(directory, args.task, "earth")
    assert actor.version == info["updates"]
    result = experiment(args.task, "val", 1, None, actor)
    assert result["summary"]["attempts"] == 1
    assert all(q["version"] == actor.version for q in actor.queries)
    assert not (tmp_path / "train").exists()


def test_keyboard_manual_hold_and_explicit_handback():
    from assembly.live_keys import Keyboard

    keys = Keyboard()
    keys.observe({"index": 0, "grip_command": 0.6})
    assert keys.packet(0.1) == {"event": "status"}
    keys.press("space")
    assert keys.packet(0.1) == {"enable": False}
    start = keys.packet(0.1)
    assert start["position_m"] == [0, 0, 0]
    assert start["width_m"] == pytest.approx(0.085 * 0.4)
    keys.press("w")
    assert keys.packet(0.1)["position_m"][0] > 0
    keys.release("space")
    assert keys.packet(0.1) == {"enable": False}
    assert keys.packet(0.1) == {"event": "status"}
    keys.press("return")
    assert keys.packet(0.1) == {"enable": False}
    assert keys.packet(0.1) == {"event": "resume"}
    keys.hold()
    assert keys.packet(0.1) == {"event": "hold"}


def test_umi_integration_with_simulated_tracker_and_physical_success():
    from assembly.control import expert
    from assembly.live import collect
    from assembly.sensors import Camera

    arm = Arm("pick_place")
    arm.reset("train", 0)
    poses = [(arm.command_tcp(cmd) - arm.tcp, cmd[-1]) for _, cmd in expert(arm)]
    packets = [{"enable": False}]
    for xyz, grip in [(np.zeros(3), 0.0), *poses]:
        packets.append(
            {
                "enable": True,
                "tracked": True,
                "position_m": xyz,
                "quaternion_xyzw": [0, 0, 0, 1],
                "width_m": 0.085 * (1 - grip),
            }
        )
    packets.append({"event": "success"})

    class Tracker:
        """Supply one fresh packet per MuJoCo step without creating a human dataset."""

        @property
        def events(self):
            events = SimpleQueue()
            if packets:
                events.put({**packets.pop(0), "seq": 100 - len(packets), "stamp": time.time()})
            return events

    args = SimpleNamespace(
        start=0, dual=False, operator="umi", demos=0, takeover_at=None, steps=100, fast=True
    )
    camera = Camera(arm)
    policy = LivePolicy(7)
    try:
        ep, _ = collect(
            args,
            0,
            arm,
            camera,
            policy,
            SimpleNamespace(latest=lambda: None),
            UMI({}),
            Tracker(),
            None,
        )
    finally:
        camera.close()
    assert ep.meta["outcome"]["success"], ep.meta["outcome"]
    assert ep.meta["counts"] == {"human": 90, "scripted": 0, "live": 0, "hold": 2}
    assert len(intervention_rows(ep, policy.frame, "umi")[0]) == 90


def test_online_contact_profile_needs_repeated_consistent_nearby_targets():
    profile = ContactProfile()
    target = np.array([0.0, 1.0, 0.25, 0.0, 0.0, 0.0, 0.83])
    near = target + np.array([0.001, 0, 0.002, 0, 0, 0, -0.04])
    for _ in range(2):
        profile.add([65], [target])
    assert profile.refine(FRAME, 65, near) is near
    profile.add([65], [target])
    np.testing.assert_allclose(profile.refine(FRAME, 65, near), target)
    assert profile.refine(FRAME, 64, near) is near
    far = near.copy()
    far[0] = 0.025
    assert profile.refine(FRAME, 65, far) is far
    mid = target.copy()
    mid[1] = 0.5
    for _ in range(3):
        profile.add([44], [mid])
    assert 44 not in profile.targets
