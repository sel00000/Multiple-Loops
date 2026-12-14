"""Build a local Korean review and CSV exports from measured run records only."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from .episodes import write_json
from .fit_eval import interval
from .scene import ROOT, TASKS

NAMES = dict(
    zip(
        TASKS,
        [
            "픽앤플레이스",
            "사각 핀 삽입",
            "커넥터 끼우기",
            "태양광 패널 장착",
            "위성 본체 결합",
            "모듈 도킹",
        ],
        strict=True,
    )
)


def export(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

    def csvfile(name, rows):
        with (folder / name).open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    table, attempts, requests, chosen = [], [], [], []
    summary = defaultdict(list)

    def add(track, task, policy, seed, result, request="", kind="", steps="", selected=False):
        ok = result["success"]
        attempts.append(
            {
                "track": track,
                "task": task,
                "policy": policy,
                "index_or_seed": seed,
                "kind": kind,
                "instruction": request,
                "steps": steps,
                "success": ok,
                "reason": result["reason"],
                "selected": selected,
                "xy_mm": result.get("xy_mm", result.get("max_xy_mm", "")),
            }
        )

    tags = read("tags")
    for key, spec in TASKS.items():
        doc = read("table_" + key)
        winner = doc["selection"]["policy"]
        if doc["selection"]["split"] != "val":
            raise ValueError("selection leak")
        counts = {}
        ids = None
        for actor, data in doc["results"].items():
            trials = data["trials"]
            current = [(r["index"], r["layout"]) for r in trials]
            if ids is not None and current != ids:
                raise ValueError("unpaired controllers")
            ids = current
            for r in trials:
                if r["split"] != "test" or r["task"] != key:
                    raise ValueError("wrong split")
                add(
                    "table",
                    key,
                    actor,
                    r["index"],
                    r["outcome"],
                    steps=r["steps"],
                    selected=actor == winner,
                )
            summary[actor].extend(r["outcome"] for r in trials)
            if actor == winner:
                chosen.extend(r["outcome"] for r in trials)
            counts[actor] = sum(r["outcome"]["success"] for r in trials)
            if counts[actor] != data["summary"]["successes"]:
                raise ValueError("bad summary")
        tagged = tags["summary"][key]
        if len(ids) != tagged["n"]:
            raise ValueError("different trial counts")
        table.append(
            [
                NAMES[key],
                f"{spec.xy_tol * 1000:g} mm / {spec.angle_deg}°",
                counts["expert"],
                counts["pocket"],
                counts["guided"],
                f"{counts[winner]} ({winner})",
                tagged["hits"],
            ]
        )
    summary["validated"] = chosen
    for r in tags["trials"]:
        add("apriltag", r["task"], r["policy"], r["index"], r, steps=r["steps"])
        summary["tags_pair" if r["task"] == "pair" else "tags_table"].append(r)
    csvfile(
        "tag_errors.csv",
        [
            {
                "task": r["task"],
                "index_or_seed": r["index"],
                **{k: v for k, v in t.items() if not isinstance(v, list)},
            }
            for r in tags["trials"]
            for t in r["measurements"]
        ],
    )
    for r in read("pair")["trials"]:
        add("pair", "dual_insert", r["mode"], r["seed"], r)
        summary["pair_" + r["mode"]].append(r)
    for model, name in [("live", "live-test"), ("act", "act"), ("opendm", "native")]:
        for k, d in read(name).items():
            for r in d["trials"]:
                add("other", k, model, r["index"], r["outcome"], steps=r["steps"])
                summary[model].append(r["outcome"])
    for name in ["language", "language_tags"]:
        grouped = defaultdict(list)
        for r in read(name)["trials"]:
            hold = r["kind"] == "hold"
            answer = (
                {
                    "success": not r["decision"]["allowed"] and r["steps"] == 0,
                    "reason": r["decision"]["reason"],
                }
                if hold
                else r["outcome"]
            )
            add(
                name,
                r["task"],
                r["requested_policy"],
                r["index"],
                answer,
                r["request"],
                r["kind"],
                r["steps"],
            )
            summary[name + ("_hold" if hold else "")].append(answer)
            grouped[r["task"], r["request"], r["kind"]].append((answer, r["decision"]["allowed"]))
        for (k, request, kind), group in grouped.items():
            requests.append(
                {
                    "vision": name,
                    "task": k,
                    "kind": kind,
                    "instruction": request,
                    "n": len(group),
                    "approved": sum(y for _, y in group),
                    "correct": sum(x["success"] for x, _ in group),
                    "failures": " | ".join(x["reason"] for x, _ in group if not x["success"]),
                }
            )
    for r in read("video")["trials"]:
        add("catalog", r["code"], "planning", r["seed"], r, kind=r["mode"])
        if r["scored"]:
            summary["video_" + str(r["seed"])].append(r)

    rates = {}
    for key, trials in summary.items():
        hits = sum(r["success"] for r in trials)
        rates[key] = {
            "k": hits,
            "n": len(trials),
            "rate": hits / len(trials),
            "wilson95": interval(hits, len(trials)),
            "failures": dict(Counter(r["reason"] for r in trials if not r["success"])),
        }
    csvfile("trials.csv", attempts)
    csvfile("commands.csv", requests)
    write_json(folder / "summary.json", rates)

    def rate(name):
        r = rates[name]
        return f"{r['k']}/{r['n']}"

    def htmlrows(rows):
        return "".join(
            "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows
        )

    tag_stats = []
    for k, title in [("table", "테이블 단팔"), ("pair", "V자 양팔")]:
        s = tags["summary"][k]
        values = s["errors_p50_p95_max"]
        tag_stats.append(
            [
                title,
                s["tags"],
                *[
                    f"{values[key][0]:.3f} / {values[key][1]:.3f}"
                    for key in ("mono_error_mm", "fused_error_mm", "xy_error_mm")
                ],
            ]
        )
    language = []
    for a, b in zip(requests[: len(requests) // 2], requests[len(requests) // 2 :], strict=True):
        if a["instruction"] != b["instruction"]:
            raise ValueError("unpaired prompts")
        language.append(
            [
                NAMES[a["task"]],
                {"catalog": "기본", "paraphrase": "새 표현", "hold": "보류"}[a["kind"]],
                a["instruction"],
                f"{a['correct']}/{a['n']}",
                f"{b['correct']}/{b['n']}",
            ]
        )
    blocks = dict(
        table=htmlrows(table),
        tags=htmlrows(tag_stats),
        commands=htmlrows(language),
        videos=htmlrows(
            [
                [r["code"], r["title"], "통과" if r["scored"] and r["success"] else r["reason"]]
                for r in read("video")["trials"]
                if not r["seed"]
            ]
        ),
        trials=str(len(ids)),
        **{"score_" + k: rate(k) for k in rates},
    )
    template = Path(__file__).with_name("review_ko.html").read_text(encoding="utf-8")
    for k, v in blocks.items():
        template = template.replace("{{" + k + "}}", v)
    if "{{" in template:
        raise ValueError("unresolved report field")
    (folder / "index.html").write_text(template, encoding="utf-8")
    print(len(attempts), "trial records,", len(requests), "command rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "results/campaign")
    export(parser.parse_args().folder)
