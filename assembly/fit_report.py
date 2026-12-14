"""Render the paired-insertion report from disjoint training and evaluation records."""

import argparse
import base64
import json
import re
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np

from .fit_camera import FOVY, HEAD
from .fit_env import OUT, PERIOD, STEPS, SUBSTEPS, layout
from .fit_eval import stats
from .fit_rollout import (
    HOLD,
    MAX_DEG,
    MAX_XY,
    MIN_DEPTH,
    MIN_LIFT,
    TEST,
    TRAIN,
)
from .scene import ROOT

TEMPLATE = ROOT / "design/fit/report.html"
REASONS = {
    "success": "성공",
    "vision": "영상 판독 실패",
    "collision": "의도하지 않은 접촉",
    "rate_limit": "관절 속도 초과",
    "initial_overlap": "초기 간격 부족",
    "no_paired_lift": "동시 들기 실패",
    "not_released": "분리 실패",
    "position": "위치 오차 초과",
    "rotation": "회전 오차 초과",
    "rim_overlap": "테두리 간섭",
    "not_seated": "삽입 깊이 또는 받침 접촉 미달",
    "motion": "정지 조건 미달",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def image(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def group(rows, seeds):
    ordered = sorted(rows, key=lambda row: row["seed"])
    require([r["seed"] for r in ordered] == list(seeds), "unexpected seed set")
    for r in ordered:
        require(
            r["success"] is (r["reason"] == "success")
            and r["reason"] in REASONS
            and (
                r["reason"] == "vision"
                or np.allclose(r["layout"], layout(r["seed"]), atol=1e-9, rtol=0)
            ),
            f"invalid result for {r['seed']}",
        )
        if r["success"]:
            require(
                r["hold_samples"] == HOLD
                and not r["failures"]
                and r["max_xy_mm"] <= MAX_XY * 1000
                and r["max_deg"] <= MAX_DEG
                and r["min_depth_mm"] >= MIN_DEPTH * 1000
                and r["min_margin_mm"] >= 0
                and min(r["lift_mm"]) >= MIN_LIFT * 1000
                and r["paired_lift_s"] > 0,
                f"inconsistent successful result for {r['seed']}",
            )
    return ordered


def training(directory):
    demos = group(load(directory / "expert.json"), TRAIN)
    trained = load(directory / "train.json")
    dataset = load(directory / "lerobot.json")
    frames = len(demos) * STEPS
    require(
        all(r["success"] for r in demos)
        and trained["episodes"] == dataset["episodes"] == len(TRAIN)
        and trained["steps"] == STEPS
        and trained["train_seeds"] == list(TRAIN)
        and trained["frames"] == dataset["frames_verified"] == frames
        and trained["fps"] == round(1 / PERIOD)
        and len(trained["cv"]) == 2,
        "inconsistent training figures",
    )
    choices = []
    for label, choice in zip(("빨간 큐브", "파란 큐브"), trained["cv"], strict=True):
        linear, selected = (
            choice[k]["joint_rmse_rad"] * 1000
            for k in ("linear_error", "selection_error")
        )
        exponent = round(np.log10(choice["ridge"]))
        power = f"10<sup>{str(exponent).replace('-', '−')}</sup>"
        choices.append(
            f"<tr><th scope='row'>{label}</th><td>{choice['degree']}차</td>"
            f"<td>{power}</td><td>{linear:.3f}</td><td>{selected:.3f}</td></tr>"
        )
    return {
        "EPISODES": len(demos),
        "STEPS": STEPS,
        "FRAMES": f"{frames:,}",
        "SECONDS": f"{STEPS * PERIOD:.2f}",
        "CV": "".join(choices),
        "HZ": round(1 / PERIOD),
        "SIM_HZ": round(SUBSTEPS / PERIOD),
        "HOLD": HOLD,
        "HOLD_TIME": f"{(HOLD - 1) * PERIOD:g}",
        "FIRST_TRAIN": TRAIN[0],
    }


def calibration(directory):
    report = load(directory / "detection.json")
    recipe = report["recipe"]
    x, y = recipe["fov_xy_deg"]
    require(
        recipe["camera_xyz_m"] == HEAD.tolist()
        and recipe["image_wh"] == [256, 192]
        and abs(y - FOVY) < 1e-8
        and recipe["layout_seeds_inclusive"] == [0, 1199]
        and report["layouts"] == 1200
        and report["centres"] == 4 * report["layouts"],
        "camera benchmark mismatch",
    )
    return {
        "FOVX": f"{x:g}",
        "FOVY": f"{y:.3f}",
        "CAL_N": f"{report['layouts']:,}",
        "CAL_MEAN": f"{report['mean_mm']:.3f}",
        "CAL_MAX": f"{report['max_mm']:.3f}",
    }


def comparison(directory):
    rows = load(directory / "trials.json")
    summary = load(directory / "summary.json")
    sensitivity = load(directory / "sensitivity.json")
    alignment = load(directory / "registration.json")
    pairs = alignment["pairs"]
    seeds = {p["seed"] for p in pairs}
    shifts = {(x, y) for x in range(-2, 3) for y in range(-2, 3)} - {(0, 0)}
    require(
        len(seeds) == len(pairs) == len(shifts)
        and seeds.isdisjoint(TRAIN + TEST)
        and alignment["checkpoint_sha256"] == summary["checkpoint_sha256"]
        and {tuple(p["shift"]) for p in pairs} == shifts
        and all(
            stats([p[k] for p in pairs]) == alignment[k]
            for k in ("original", "registered")
        ),
        "mismatched image registration trials",
    )
    modes = ("bc", "blind", "expert")
    require(
        len(rows) == len(TEST) * len(modes) and set(TEST).isdisjoint(TRAIN),
        "unexpected trial count or test overlap",
    )
    groups = {k: group([r for r in rows if r["mode"] == k], TEST) for k in modes}
    n = 10
    require(len(sensitivity) == n * 2, "incomplete camera stress test")
    for k in ("dim", "pixel"):
        groups[k] = group([r for r in sensitivity if r["mode"] == k], TEST[:n])
    for k, trials in groups.items():
        require(stats(trials) == summary[k], f"inconsistent {k} summary")
    bc = groups["bc"]
    low, high = summary["bc"]["wilson_95"]
    placed = [r for r in bc if r["success"]]
    mistakes = []
    for name, code in (
        ("영상 기반 정책", "bc"),
        ("평균 궤적", "blind"),
        ("전문가", "expert"),
    ):
        failures = Counter(
            REASONS[r["reason"]] for r in groups[code] if not r["success"]
        )
        if failures:
            parts = ", ".join(f"{k} {v}회" for k, v in failures.most_common())
            mistakes.append(f"{name}에서 {parts}가 발생했다.")
    # Full per-seed results are available in the expandable screen-only table.
    entries = []
    for visual, blind, expert in zip(*(groups[k] for k in modes), strict=True):
        cells = [REASONS[r["reason"]] for r in (visual, blind, expert)]
        cells += [
            f"{visual[x]:.3f}" if x in visual else "—"
            for x in ("camera_mm", "max_xy_mm", "min_margin_mm")
        ]
        entries.append(
            f"<tr><th scope='row'>{visual['seed']}</th>"
            + "".join(f"<td>{escape(v)}</td>" for v in cells)
            + "</tr>"
        )

    def extreme(field, fn):
        return f"{fn(r[field] for r in placed):.3f}" if placed else "—"

    camera = np.asarray([r["camera_mm"] for r in bc if r["reason"] != "vision"], float)
    require(np.isfinite(camera).all() and (camera >= 0).all(), "invalid camera error")
    return {
        "N": len(TEST),
        "BC": len(placed),
        "RATE": f"{len(placed) / len(TEST):.0%}",
        "CI": f"{100 * low:.1f}–{100 * high:.1f}%",
        "PROBES": n,
        "BASE": sum(r["success"] for r in bc[:n]),
        "DIM": summary["dim"]["ok"],
        "PIXEL": summary["pixel"]["ok"],
        "PIXEL_ERR": f"{summary['pixel']['max_camera_mm']:.3f}",
        "N_SHIFT": len(pairs),
        "RAW": alignment["original"]["ok"],
        "ALIGNED": alignment["registered"]["ok"],
        "EXPERT": sum(r["success"] for r in groups["expert"]),
        "BLIND": sum(r["success"] for r in groups["blind"]),
        "FAILURES": " ".join(mistakes) or "세 방식 모두 성공했다.",
        "XY": extreme("max_xy_mm", max),
        "ANGLE": extreme("max_deg", max),
        "DEPTH": extreme("min_depth_mm", min),
        "MARGIN": extreme("min_margin_mm", min),
        "CAMERA": f"{camera.max():.3f}",
        "LIFT": f"{MIN_LIFT * 1000:g}",
        "XY_MAX": f"{MAX_XY * 1000:g}",
        "DEG_MAX": f"{MAX_DEG:g}",
        "DEPTH_MIN": f"{MIN_DEPTH * 1000:g}",
        "ENTRIES": "".join(entries),
        "FIRST_TEST": TEST[0],
    }


def build(directory=OUT):
    data = {
        **training(directory),
        **calibration(directory),
        **comparison(directory),
        **{
            k.upper(): image(directory / (k + ".png"))
            for k in ("assembly", "start", "held", "seated")
        },
    }
    html = re.sub(
        r"@([A-Z_]+)@",
        lambda m: str(data[m.group(1)]),
        TEMPLATE.read_text(encoding="utf8"),
    )
    (directory / "report.html").write_text(html, encoding="utf8")
    print(f"Rendered {data['EPISODES']} demonstrations, {data['N']} held-out layouts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    build(parser.parse_args().directory)
