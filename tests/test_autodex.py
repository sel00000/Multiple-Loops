"""Synthetic outcomes exercise auditing only. No simulation or results are published."""

import json
from copy import deepcopy

import numpy as np
import pytest

from Benchmark import autodex as dex


@pytest.fixture(scope="module")
def suite():
    return dex.conditions()


@pytest.fixture
def rows(suite):
    records = []
    for case in suite:
        success = case["index"] % 3 != 0
        result = {
            "success": success,
            "reason": "test",
            "steps": 89,
            "model_sha256": "a" * 64,
            "requested": case["prompt"],
            "plan": [case["part"]],
            "events": [],
            "scores": {
                case["part"]: {
                    "success": success,
                    "reason": "success" if success else "unstable_or_not_clear",
                    "grasp": True,
                    "lift": True,
                    "aligned": True,
                    "seated": True,
                    "stable_steps": 8 if success else 1,
                    "max_lift_mm": 87.0,
                    "xy_mm": 1.2,
                    "z_mm": 0.1,
                    "angle_deg": 0.05,
                }
            },
        }
        records.append({"case": deepcopy(case), "result": result})
    return records


def test_pinned_v1(suite):
    assert len(suite) == 240
    assert len({json.dumps(case["layout"]) for case in suite}) == 240
    for offset, key in enumerate(
        [("m1", "train"), ("m1", "ga_s"), ("m2", "train"), ("m2", "ga_s")]
    ):
        block = suite[offset * 60 : offset * 60 + 60]
        assert {(row["task"], row["cell"]) for row in block} == {key}
        assert [row["row"] for row in block] == [n for n in range(120) if n % 4 < 2]
        delta = np.abs(np.array([r["layout"] for r in block]) - dex.CENTERS)
        assert np.all(delta <= [0.055, 0.035, 0])


@pytest.mark.parametrize(
    "mutation",
    [
        lambda rows: rows.pop(),
        lambda rows: rows.append(rows[0]),
        lambda rows: rows.__setitem__(2, rows[1]),
        lambda rows: rows[0]["case"].update(cell="ga_s"),
        lambda rows: rows[0]["case"].update(row=120),
        lambda rows: rows[0]["case"].update(row=False),
        lambda rows: rows[0]["case"]["layout"][0].__setitem__(0, 0.6),
        lambda rows: rows[0]["case"]["draw"].update(condition_seed=1),
        lambda rows: rows[1]["result"].update(success=1),
        lambda rows: rows[0]["result"].update(success=True),
        lambda rows: rows[1]["result"]["scores"]["peg_in_hole"].update(stable_steps=2),
        lambda rows: rows[1]["result"]["scores"]["peg_in_hole"].update(seated=False),
        lambda rows: rows[1]["result"]["scores"]["peg_in_hole"].update(xy_mm=3.1),
        lambda rows: rows[121]["result"]["scores"]["part_fit"].update(angle_deg=4.1),
        lambda rows: rows[1]["result"].update(plan=["part_fit"]),
        lambda rows: rows[0]["result"].update(model_sha256="b" * 64),
    ],
)
def test_refuse_invalid(rows, mutation):
    mutation(rows)
    with pytest.raises(ValueError):
        dex.score(rows, {"weights": "a" * 64})


def test_upstream_score(rows):
    reports = dex.score(rows, {"weights": "a" * 64})
    for task in ("m1", "m2"):
        model = reports[task]["community"][dex.MODEL]
        assert model["headline"] is False and model["complete"]
        assert model["macro_sr"] == pytest.approx(2 / 3)
        for cell in model["cells"].values():
            assert (cell["k"], cell["n"]) == (40, 60)
            assert tuple(cell["ci95"]) == dex.scorer.beta_interval(40, 60)
            assert not cell["deviations"]


def test_pinned_input_corruption(tmp_path):
    import shutil

    shutil.copytree(dex.DEX, tmp_path / "upstream")
    next((tmp_path / "upstream").rglob("s2.jsonl")).write_bytes(b"{}\n")
    with pytest.raises(ValueError):
        dex.check_vendor(tmp_path / "upstream")


def test_recompute_and_replay(tmp_path, rows, monkeypatch):
    from Benchmark.autodex import __main__ as cli

    # Exercise the real reader and scorer against a temporary synthetic log.
    signature = {"weights": "a" * 64}
    monkeypatch.setattr(cli, "identity", lambda: signature)
    monkeypatch.setattr(cli, "simulate", lambda cases, jobs: iter(rows))
    report = cli.run(tmp_path, 1)
    assert dex.packed(report) == dex.packed(cli.verify(tmp_path, 1, replay=True))
    with pytest.raises(FileExistsError):
        cli.run(tmp_path, 1)
    rows[0]["result"]["reason"] = "different"
    with pytest.raises(ValueError, match="replay differs"):
        cli.verify(tmp_path, 1, replay=True)
    path = tmp_path / "report.json"
    report["reports"]["m1"]["community"][dex.MODEL]["cells"]["ga_s"]["k"] = 60
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="mismatch"):
        cli.verify(tmp_path, 1)


def test_changed_metadata(tmp_path, rows, monkeypatch):
    from Benchmark.autodex import __main__ as cli

    signatures = iter(
        [{"weights": "a" * 64, "metadata": sha} for sha in ["one", "two"]]
    )
    monkeypatch.setattr(cli, "identity", lambda: next(signatures))
    monkeypatch.setattr(cli, "simulate", lambda cases, jobs: iter(rows))
    with pytest.raises(ValueError, match="Inputs changed"):
        cli.run(tmp_path, 1)
    assert not (tmp_path / "report.json").exists()


def test_projection_excludes_object_yaw_and_mass(suite):
    case = suite[0]
    draw = deepcopy(case["draw"])
    draw["variations"]["drawer.pose"][2] += 0.5
    draw["variations"]["drawer.mass"][0] *= 2
    assert dex.layout("m1", draw) == case["layout"]
    draw["variations"]["drawer.pose"][0] += 0.01
    assert dex.layout("m1", draw)[0] != case["layout"][0]
    assert dex.layout("m1", draw)[1] == case["layout"][1]


def test_prompts_held_out(suite):
    from assembly.mission import parse, phrases

    for case in (suite[0], suite[120]):
        assert parse(case["prompt"]) == [(case["part"], case["prompt"])]
        assert all(case["prompt"] not in examples for examples in phrases().values())


def test_driver_only_passes_setup_and_instruction(suite, monkeypatch):
    import sys
    from types import SimpleNamespace

    from Benchmark.autodex import __main__ as cli

    case = suite[128]
    fixture_calls = []

    def fixture(prompt, parts, split, index, *, layout):
        fixture_calls.append((prompt, parts, split, index, layout.tolist()))
        return {"success": False}

    monkeypatch.setitem(
        sys.modules, "assembly.autonomous", SimpleNamespace(evaluate_table=fixture)
    )
    assert cli.execute(case)["result"] == {"success": False}
    assert fixture_calls == [
        (case["prompt"], ("part_fit",), "test", 128, case["layout"])
    ]


def test_strict_version_check(suite, monkeypatch, tmp_path):
    import shutil

    root = tmp_path / "pins"
    shutil.copytree(dex.frozen.PINNED_DIR, root)
    monkeypatch.setattr(dex.frozen, "PINNED_DIR", root)
    version = root / "versions_db_m2.json"
    version.write_bytes(version.read_bytes().replace(b"[0, 1, 4", b"[0, 2, 4"))
    with pytest.raises(ValueError, match="inconsistent v1 pin"):
        dex.load("m2")
