"""Recount an earlier DM05 task-selection study, independently of the V-arm score."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

HISTORY = Path(__file__).resolve().parents[1] / "results/dex_independent"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def key(r):
    return tuple(r[k] for k in ("rig", "task", "cell", "row"))


def summarize(trials, matches):
    bc = {}
    for r in trials:
        if r["policy"] != "bc":
            continue
        if key(r) in bc or r["success"] not in {"True", "False"}:
            raise ValueError("invalid or duplicate BC run")
        bc[key(r)] = r
    prompts = defaultdict(Counter)
    seen = defaultdict(set)
    by_variant = {}
    stop = 0
    for m in matches:
        k, variant = key(m), m["variant"]
        if (
            m["split"] != "eval"
            or k not in bc
            or variant in seen[k]
            or m["image_sha256"] != bc[k]["image_sha256"]
        ):
            raise ValueError("duplicate or unmatched image and trial")
        seen[k].add(variant)
        if variant == "2":
            if m["choice"] != "hold" or m["hold_chosen"] != "True":
                raise ValueError("mismatched stop record")
            stop += 1
            continue
        prompt = m["prompt"]
        if (
            variant not in {"0", "1"}
            or by_variant.setdefault((m["task"], variant), prompt) != prompt
        ):
            raise ValueError("unexpected variant or prompt")
        selected = m["choice"] == m["task"]
        success = selected and bc[k]["success"] == "True"
        if (
            str(selected) != m["allowed"]
            or m["bc_success"] != bc[k]["success"]
            or str(success) != m["combined_success"]
        ):
            raise ValueError("decision or physical outcome mismatch")
        prompts[prompt].update(
            n=1,
            selected=int(selected),
            held=int(m["choice"] == "hold"),
            combined=int(success),
        )
    if (
        len(seen) != 160
        or len(prompts) != 16
        or stop != 32
        or any(not {"0", "1"}.issubset(v) for v in seen.values())
        or any(c["n"] != 20 for c in prompts.values())
    ):
        raise ValueError("unexpected command coverage")
    return prompts, stop


def main():
    prompts, stop = summarize(
        rows(HISTORY / "trials.csv"), rows(HISTORY / "matches.csv")
    )
    print("| 평가 문장 | 작업 선택 일치 | 선택과 동작 모두 성공 | 성공률 |")
    print("|---|---:|---:|---:|")
    for prompt, c in prompts.items():
        n, good = c["n"], c["combined"]
        print(f"| {prompt} | {c['selected']}/{n} | {good}/{n} | {good / n:.0%} |")
    total = sum(prompts.values(), Counter())
    print(
        f"\n성공 {total['combined']}/{total['n']}, 보류 {total['held']}, "
        f"오선택 {total['n'] - total['held'] - total['selected']}, 별도 정지 {stop}/32"
    )


if __name__ == "__main__":
    main()
