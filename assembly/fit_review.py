"""Publish the paired insertion experiments as one offline interactive page."""

import argparse
import json
import re
from collections import Counter

from .episodes import digest
from .fit_env import OUT, ROOT, STEPS
from .fit_eval import MODES, POLICY, stats
from .fit_failure import check
from .fit_rollout import TEST

TEMPLATE = ROOT / "design/fit/review.html"
TARGET = OUT / "review.html"
REASONS = ("success", "no_paired_lift", "position", "vision")
AXES = {"roll": "롤", "pitch": "피치", "yaw": "요"}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def score(rows, key, summary):
    counts = Counter(row[key]["reason"] for row in rows)
    require(
        len(rows) == summary["n"]
        and counts["success"] == summary["ok"]
        and dict(counts) == summary["reasons"]
        and set(counts) <= set(REASONS)
        and all(
            row[key]["success"] == (row[key]["reason"] == "success") for row in rows
        ),
        f"inconsistent outcomes in {key}",
    )
    return [counts[k] for k in REASONS]


def conditions(pixel, pose, registration):
    """Use matched raw and corrected counts. Keep pre-motion rejections explicit."""
    data = []
    for report, label, keys, code in (
        (pixel, "첫 영상만 오른쪽으로 1픽셀 이동", ("raw", "aligned"), "one"),
        (
            registration,
            "영상의 가로·세로 이동 24가지",
            ("original", "registered"),
            "grid",
        ),
        (pose, "카메라 위치·각도 변경 18가지 전체", ("raw", "aligned"), "pose"),
    ):
        rows = report["pairs"] if code == "grid" else report["rows"]
        summary = report if code == "grid" else report["summary"]
        data.append([label, code, *(score(rows, key, summary[key]) for key in keys)])
    for group in pose["summary"]["conditions"]:
        axis, amount = group["axis"], group["amount"]
        label = (
            f"{AXES[axis]} 회전 {amount:+.1f}°"
            if axis in AXES
            else f"{axis.upper()}축 이동 {amount:+d} mm"
        )
        rows = [r for r in pose["rows"] if (r["axis"], r["amount"]) == (axis, amount)]
        data.append(
            [
                label,
                "single",
                *(score(rows, key, group[key]) for key in ("raw", "aligned")),
            ]
        )
    for row in pose["rows"]:
        if row["aligned"]["reason"] == "vision":
            require(
                row["aligned"].get("stage") == "registration", "unexpected rejection"
            )
    return data


def trials(rows, summary):
    lookup = {(r["seed"], r["mode"]): r for r in rows}
    require(
        len(rows) == len(lookup)
        and set(lookup) == {(i, m) for i in TEST for m in MODES},
        "incomplete or duplicate trial",
    )
    for mode in MODES:
        require(
            stats([lookup[i, mode] for i in TEST]) == summary[mode],
            "incorrect trial summary",
        )
    groups = []
    for seed in TEST:
        group = [lookup[seed, mode] for mode in MODES]
        require(
            all(r["layout"] == group[0]["layout"] for r in group), "unmatched layouts"
        )
        values = [
            [r["success"], round(r["paired_lift_s"], 2), round(r["max_xy_mm"], 3)]
            for r in group
        ]
        groups.append([seed, *values])
    return groups


def chapter_times(clip):
    fps, (start, end) = clip["fps"], clip["slow_frames_inclusive"]
    require(0 < clip["slow_speed"] <= 1, "invalid comparison speed")
    repeat = round(1 / clip["slow_speed"])
    extra = (end - start + 1) * (repeat - 1)
    require(
        fps == 25
        and 0 < start < end < 235 < STEPS
        and clip["slow_speed"] == 1 / repeat
        and clip["frames"]
        == STEPS + extra + round((clip["intro_s"] + clip["end_card_s"]) * fps)
        and clip["frames"] / fps == clip["duration_s"],
        "inconsistent comparison timing",
    )
    return [
        round(clip["intro_s"] + frame / fps, 2)
        for frame in (start, 235 + extra, STEPS + extra)
    ]


def payload():
    clip, summary = read("comparison"), read("summary")
    pose, pixel, registration = read("pose"), read("failure"), read("registration")
    check("pixel", pixel)
    check("pose", pose)
    require(
        clip["checkpoint_sha256"]
        == registration["checkpoint_sha256"]
        == summary["checkpoint_sha256"]
        == digest(POLICY)
        and registration["reference_sha256"] == pixel["reference_sha256"]
        and clip["mp4_sha256"] == digest(OUT / "comparison.mp4"),
        "comparison files differ from the scored experiment",
    )
    pairs = registration["pairs"]
    require(
        {r["seed"] for r in pairs} == set(range(63000, 63024))
        and len(pairs) == 24
        and {tuple(r["shift"]) for r in pairs}
        == {(x, y) for x in range(-2, 3) for y in range(-2, 3) if x or y}
        and all(
            r["estimate"] == r["shift"]
            and r["original"]["seed"] == r["registered"]["seed"] == r["seed"]
            and r["original"]["layout"] == r["registered"]["layout"]
            for r in pairs
        ),
        "incomplete translation study",
    )
    point = pixel["rows"][0]
    for tag, key in (("baseline", None), ("shifted", "raw"), ("aligned", "aligned")):
        run = clip["runs"][tag]
        expected = (
            point[key]["action_sha256"] if key else point["nominal_action_sha256"]
        )
        require(
            clip["seed"] == point["seed"] == TEST[0]
            and run["command_sha256"] == expected,
            "comparison commands differ",
        )
    require(
        pixel["summary"]["raw"]["upper_edge_first_contacts"] == 2 * len(pixel["rows"])
        and pixel["summary"]["raw"]["cubes_always_supported"] == 2 * len(pixel["rows"])
        and pixel["summary"]["aligned"]["identical_action_sequences"]
        == len(pixel["rows"]),
        "comparison narrative differs from evidence",
    )
    return {
        "times": chapter_times(clip),
        "sets": conditions(pixel, pose, registration),
        "trials": trials(read("trials"), summary),
        "error": round(pixel["summary"]["raw"]["peak_camera_mm"], 3),
    }


def render():
    data = json.dumps(
        payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    template = TEMPLATE.read_text(encoding="utf-8")
    require(template.count("@DATA@") == 1, "missing page data marker")
    for name in re.findall(r'(?:href|src)="([^"]+)"', template):
        require((OUT / name).is_file(), f"missing offline file {name}")
    return template.replace("@DATA@", data.replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="check the page without rewriting it"
    )
    args = parser.parse_args()
    page = render()
    if args.check:
        require(TARGET.read_text(encoding="utf-8") == page, "stale review.html")
    else:
        pending = TARGET.with_suffix(".html.tmp")
        pending.write_text(page, encoding="utf-8", newline="\n")
        pending.replace(TARGET)
    print("Verified" if args.check else "Wrote", TARGET)


if __name__ == "__main__":
    main()
