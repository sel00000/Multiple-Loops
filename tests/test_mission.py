import pytest

from assembly.mission import held_out, parse, phrases
from assembly.scene import TASKS
from assembly.transfer_cases import CASES


def test_catalog():
    training, test = phrases(), held_out()
    assert (
        training.keys()
        == test.keys()
        == set(TASKS) | {"pair", "sensor_insert"} | {"case:" + code for code in CASES}
    )
    seen = set()
    for key, examples in training.items():
        assert examples
        for example in examples:
            assert parse(example) == [(key, example)]
            seen.add("".join(example.split()))
    for key, prompt in test.items():
        assert "".join(prompt.split()) not in seen
        assert parse(prompt) == [(key, prompt)]


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘",
            "satellite_join panel_mount part_fit",
        ),
        ("V자 양팔로 블록 두 개를 각 사각 소켓에 동시에 넣어 줘", "pair"),
        ("a에서 b로 블록을 옮기고 그 뒤에 사각 핀을 홀에 넣어 줘", "pick_place peg_in_hole"),
        ("패널을 틀에 먼저 장착한 뒤, 모듈을 도킹해 줘", "panel_mount module_dock"),
        ("패널을 달고 핀을 끼워 줘", "panel_mount peg_in_hole"),
        ("패널보다 먼저 핀을 꽂아 줘", "peg_in_hole panel_mount"),
        ("패널을 장착하기 전에 핀을 끼워 줘", "peg_in_hole panel_mount"),
        (
            "센서를 소켓에 장착한 뒤 본체를 결합하고 마지막으로 커넥터를 슬롯에 끼워 줘",
            "sensor_insert satellite_join part_fit",
        ),
        ("사각 핀을 구멍에 끼워 줘", "peg_in_hole"),
        ("양팔로 두 블록을 동시에 소켓에 끼워 줘", "pair"),
        ("먼저 패널을 달아 줘. 그 다음 블록을 옮겨 줘", "panel_mount pick_place"),
        ("블록을 옮긴 후에 센서 모듈을 꽂아 줘", "pick_place sensor_insert"),
    ],
)
def test_composition(text, expected):
    steps = parse(text)
    assert [k for k, _ in steps] == expected.split()
    assert all(s in text for _, s in steps)


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "파트를 조립해",
        "핀을",
        "패널을 달고",
        "핀을 끼우지 마",
        "핀을 끼워 주 지 말 아 줘",
        "핀을 안 끼워 줘",
        "핀을 끼우면 안 돼",
        "핀을 넣고 말고는 상관없어",
        "핀을 끼워 줘? 아니 됐어",
        "센서를 장착하고 볼트를 조여 줘",
        "핀을 끼우고 그만해",
        "패널을 달고 핀은 생략해",
        "A로 B의 핀을 옮겨",
        "B의 핀을 A에 삽입해",
        "B 위성에서 핀을 끼워 줘",
        "핀을 슬롯에 끼워",
        "패널을 떼어 줘",
        "블록을 소켓에 끼워",
        "패널을 반대로 장착해",
        "핀과 패널을 장착해",
        "패널을 달고 패널을 부착해",
        "핀을 넣기 전에 패널을 달고 핀을 넣어",
        "먼저 패널을 달기 전에 핀을 끼워",
        "핀을 먼저 꽂고 패널을 먼저 달아",
        "핀을 끼워 줘 그리고 취소",
        "핀을 꽂아 줘도 될지 모르겠어",
        "한쪽 팔로 두 블록을 동시에 끼워",
        "핀 대신 패널을 장착해",
        "패널을 달지 않아도 돼",
        "핀을 끼우고 커넥터는 빼",
        "커넥터를 꽂아 달라는 뜻이 아니야",
    ],
)
def test_reject_whole_prompt(prompt):
    with pytest.raises(ValueError):
        parse(prompt)


def test_legacy_direction_and_independent_paraphrases():
    from assembly.dm05_eval import NEW_REQUESTS

    for key, prompt in NEW_REQUESTS.items():
        assert parse(prompt) == [(key, prompt)]
        with pytest.raises(ValueError):
            parse(prompt.translate(str.maketrans("AB", "BA")))
    for prompt in (
        "핀을 구멍 위에 끼워 줘",
        "패널을 장착하기 전에 그 다음 핀을 끼워 줘",
        "우선 패널을 마지막으로 달아 줘",
        "패널보다 먼저 패널을 장착해",
        "양팔로 블록을 끼워",
        "블록으로 5단 탑을 쌓아",
        "두 블록을 동시에 끼우고 핀을 꽂아",
        "위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼우 지 말 아 줘",
    ):
        with pytest.raises(ValueError):
            parse(prompt)


def test_all_unseen_pair_orders_and_cancellations():
    from itertools import permutations

    clauses = {
        "sensor_insert": "센서 모듈을 소켓에 장착",
        "part_fit": "플러그를 슬롯에 연결",
        "peg_in_hole": "핀을 홀에 삽입",
        "panel_mount": "태양전지판을 틀에 부착",
        "module_dock": "작은 위성 모듈을 도킹",
        "satellite_join": "본체를 지그에 결합",
        "pick_place": "블록을 목표 지점에 배치",
    }
    for first, second in permutations(clauses, 2):
        left, right = clauses[first], clauses[second]
        assert [k for k, s in parse(f"{left}한 뒤 {right}해 줘")] == [first, second]
        assert [k for k, s in parse(f"{left}하기 전에, {right}해 줘")] == [second, first]
        with pytest.raises(ValueError):
            parse(f"{left}한 뒤 {right}하 지 말 아 줘")


def test_dm05_review_veto_and_evidence(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import numpy as np

    from assembly import mission_dm
    from assembly.dm05_intent import FEATURE_ID, LABELS, fit_linear
    from assembly.episodes import digest

    path = tmp_path / "checkpoints/dm05_intent.npz"
    path.parent.mkdir()
    x = np.eye(len(LABELS), dtype=np.float32)
    center, coef = fit_linear(x, np.arange(len(LABELS)))
    np.savez(path, center=center, coef=coef, labels=LABELS, feature_id=FEATURE_ID)
    identity = {"model": "test", "revision": "test", "weights_sha256": "test"}
    path.with_suffix(".json").write_text(
        json.dumps(dict(**identity, sha256=digest(path), feature_id=FEATURE_ID))
    )
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    clause = "사각 핀을 홀에 꽂아 줘"
    encoder = iter([x[1], x[3], center])

    def features(text, image):
        assert text == clause and image is rgb
        return next(encoder), "2"

    fake = SimpleNamespace(identity=identity, intent_features=features)
    monkeypatch.setattr(mission_dm, "local_model", lambda: fake)
    for reason in ["approved", "disagreement", "model_abstained"]:
        result = mission_dm.review("peg_in_hole", clause, rgb, tmp_path)
        assert result["reason"] == reason
        assert result["allowed"] == (reason == "approved")
        assert result["intent_sha256"] == digest(path)
    assert not mission_dm.review("sensor_insert", clause, rgb, tmp_path)["allowed"]
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        mission_dm.review("peg_in_hole", clause, rgb, tmp_path)
