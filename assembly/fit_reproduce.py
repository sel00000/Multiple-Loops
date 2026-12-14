"""Retrain from LeRobot and replay cases with the new weights in an isolated directory."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from . import fit_eval, fit_registration
from .episodes import digest, write_json
from .fit_env import FOLDER, OUT, STEPS
from .fit_lerobot import read_episodes
from .fit_rollout import TEST, TRAIN


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inventory(full):
    """Fixed comparisons. Each test seed stays intact across controllers."""
    seeds = TEST if full else TEST[:1]
    sensitivity = TEST[:10] if full else TEST[:1]
    return (
        [(seed, mode) for seed in seeds for mode in fit_eval.MODES]
        + [
            (seed, mode)
            for seed in sensitivity
            for mode in (*fit_eval.ROBUST, "aligned")
        ]
        + (
            [(i, "registration") for i in range(len(fit_registration.OFFSETS))]
            if full
            else []
        )
    )


def simulate(request, checkpoint):
    seed, mode = request
    if mode == "registration":
        return fit_registration.compare(seed, checkpoint=checkpoint)
    if mode == "aligned":
        row = fit_eval.one(seed, "pixel", align=True, checkpoint=checkpoint)
        row["mode"] = "aligned"
        return row
    return fit_eval.one(seed, mode, checkpoint=checkpoint)


def same_measurements(a, b):
    return {k: v for k, v in a.items() if k != "sha256"} == {
        k: v for k, v in b.items() if k != "sha256"
    }


def compare(rows, pairs, reference, paired_reference, full):
    """Keep mismatches visible even if successes happen to cancel out in the totals."""
    ref = {(r["seed"], r["mode"]): r for r in reference}
    expect = {(i, m) for i, m in inventory(full) if m != "registration"}
    require(len(ref) == len(reference), "duplicate reference row")
    keys = {(r["seed"], r["mode"]) for r in rows}
    require(
        keys == expect and len(rows) == len(expect),
        "incomplete, duplicate or unexpected trial",
    )
    require(not (set(TRAIN) & set(TEST)), "overlapping split")
    require(
        {p["seed"] for p in pairs} == (set(fit_registration.SEEDS) if full else set())
        and len(pairs) == (len(fit_registration.SEEDS) if full else 0),
        "registration split mismatch",
    )
    paired = {p["seed"]: p for p in paired_reference}
    require(
        len(paired) == len(paired_reference), "duplicate registration reference row"
    )
    changed, different = [], []
    for row in rows:
        seed, mode = row["seed"], row["mode"]
        aligned = mode == "aligned"
        base = ref[seed, "bc" if aligned else mode]
        if (row["success"], row["reason"]) != (base["success"], base["reason"]):
            changed.append([seed, mode])
        if aligned:
            # Border replication changes pixels at the edge, not the detected coordinates.
            skip = {"sha256", "mode", "detected_shift_px", "initial_rgb_sha256"}
            matches = row.get("detected_shift_px") == [1, 0] and {
                k: v for k, v in row.items() if k not in skip
            } == {k: v for k, v in base.items() if k not in skip}
        else:
            matches = same_measurements(row, base)
        if not matches:
            different.append([seed, mode])
    for row in pairs:
        seed = row["seed"]
        for name in ("original", "registered"):
            ref_row = paired[seed][name]
            if (row[name]["success"], row[name]["reason"]) != (
                ref_row["success"],
                ref_row["reason"],
            ):
                changed.append([seed, name])
        if row != paired[seed]:
            different.append([seed, "registration"])
    return changed, different


def reproduce(directory, full, jobs, strict, dataset):
    destination = Path(directory)
    require(jobs >= 1, "worker count must be positive")
    require(
        not destination.exists()
        or (destination.is_dir() and not any(destination.iterdir())),
        "choose a new or empty directory",
    )
    reference = read(OUT / "trials.json") + read(OUT / "sensitivity.json")
    paired_reference = read(OUT / "registration.json")["pairs"]
    target = (destination / "policy.npz").resolve()
    require(
        target != fit_eval.POLICY.resolve() and not target.exists(),
        "protect existing checkpoint",
    )
    reference_hash = digest(fit_eval.POLICY)
    require(
        reference_hash == read(OUT / "summary.json")["checkpoint_sha256"],
        "invalid reference checkpoint",
    )
    trained = fit_eval.fit_checked(dataset, target)
    frame = next(read_episodes(dataset, first_rgb_only=True))["rgb"][0]
    Image.fromarray(frame).save(destination / "start.png")
    fit_registration.reference_image(trained, checkpoint=target)
    new_hash = digest(target)
    print(f"Trained {len(TRAIN)} episodes. SHA-256 {new_hash}", flush=True)
    requests = inventory(full)
    rows, pairs = [], []
    with ProcessPoolExecutor(
        max_workers=min(len(requests), jobs), mp_context=get_context("spawn")
    ) as pool:
        for i, (request, result) in enumerate(
            zip(
                requests,
                pool.map(partial(simulate, checkpoint=target), requests),
                strict=True,
            ),
            1,
        ):
            if request[1] == "registration":
                pairs.append(result)
            else:
                rows.append(result)
            if full and (i % 25 == 0 or i == len(requests)):
                print(f"Completed {i}/{len(requests)} cases", flush=True)
    require(
        digest(target) == new_hash and digest(fit_eval.POLICY) == reference_hash,
        "changed weights during replay",
    )
    changed, different = compare(rows, pairs, reference, paired_reference, full)
    metrics = {
        k: fit_eval.stats([r for r in rows if r["mode"] == k])
        for k in (*fit_eval.MODES, *fit_eval.ROBUST, "aligned")
    }
    if pairs:
        for mode in ("original", "registered"):
            metrics[mode] = fit_eval.stats([r[mode] for r in pairs])
    for mode, score in metrics.items():
        print(f"{mode:12}  {score['ok']}/{score['n']}   {score['reasons']}")
    bit_exact = new_hash == reference_hash and not different
    summary = {
        "scope": "full" if full else "quick",
        "episodes": len(TRAIN),
        "frames": len(TRAIN) * STEPS,
        "physics_runs": len(rows) + 2 * len(pairs),
        "checkpoint_sha256": new_hash,
        "checkpoint_matches": new_hash == reference_hash,
        "same_verdicts": not changed,
        "changed_verdicts": changed,
        "different_measurements": different,
        "exact_match": bit_exact,
        "metrics": metrics,
    }
    write_json(destination / "trials.json", rows)
    write_json(destination / "registration.json", pairs)
    write_json(destination / "summary.json", summary)
    print(
        f"Same verdicts: {not changed}. Same checkpoint and measurements: {bit_exact}."
    )
    if changed or (strict and not bit_exact):
        raise ValueError(
            f"reproduction differs: verdicts {changed[:5]}, measurements {different[:5]}"
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional new or empty folder for weights and JSON results",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="228 runs including 24 matched registration pairs",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also require identical weights and numerical measurements",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=FOLDER / "lerobot",
        help="verified LeRobot directory for training",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("worker count must be positive")
    work = nullcontext(args.output) if args.output else TemporaryDirectory()
    with work as directory:
        try:
            reproduce(directory, args.full, args.jobs, args.strict, args.dataset)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
