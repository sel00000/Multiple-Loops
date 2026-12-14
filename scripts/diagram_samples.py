"""Collect the small, reproducible evidence set used by the Multiple Loops README figures."""

import hashlib
import json

from assembly import fit_lerobot, lerobot_data
from assembly.unified_model import Model
from scripts import autonomy_movie as movie
from scripts.assemble import execute


def demonstrations(model, out):
    # The same readers used for training check the episode boundaries and value digests.
    _, meta, table = next(
        lerobot_data.read_episodes(
            movie.ROOT / "runs/table/lerobot", task="panel_mount", gravity="earth"
        )
    )
    dual = next(fit_lerobot.read_episodes(movie.ROOT / "runs/fit/lerobot"))
    samples = {}
    for key, ep, digest, ids, steps, fps in [
        (
            "table",
            table,
            meta["lerobot_sha256"],
            model.metadata["table_frames_sha256"],
            [0, 27, 53, 88],
            lerobot_data.FPS,
        ),
        (
            "pair",
            dual,
            dual["sha256"],
            model.metadata["pair_sha256"],
            [0, 138, 236, 448],
            fit_lerobot.FPS,
        ),
    ]:
        for t in steps:
            movie.Image.fromarray(ep["rgb"][t]).save(out / f"{key}-{t}.png")
        samples[key] = {
            "episode": ids.index(digest),
            "sha256": digest,
            "fps": fps,
            "frames": steps,
            "joint_1_rad": ep["state"][:, 0].astype(float).round(6).tolist(),
        }
    return samples


def run(model, out, clip, steps):
    prompt, index, _ = movie.CLIPS[clip]
    paired = clip == 2
    camera = movie.Capture(paired)
    name = "pair" if paired else "table"
    count = movie.STEPS if paired else movie.TICKS * 3

    def view(rig):
        if camera.tick in steps:
            camera.render(rig).save(out / f"run-{name}-{camera.tick}.png")
        camera.tick += 1

    try:
        report = execute(prompt, index=index, hook=view)
    finally:
        camera.close()
    if not (
        report["success"]
        and report["model_sha256"] == model.sha256
        and camera.tick == count
    ):
        raise RuntimeError(f"unexpected {name} run")
    return {"prompt": prompt, "index": index, "frames": steps, "ticks": count}


def main():
    model = Model.load()
    out = movie.ROOT / "docs/diagrams/samples"
    out.mkdir(parents=True, exist_ok=True)
    movie.W, movie.VIEW = 544, 400
    evidence = {
        "model": model.sha256,
        "demonstrations": model.metadata["demonstrations"],
        "intent_labels": len(model.labels),
        "part_classes": len(model.table),
        "language_width": int(model.a["language_0"].shape[1]),
        "observations": demonstrations(model, out),
        "runs": {
            "table": run(model, out, 0, [0, 64]),
            "pair": run(model, out, 2, [45, 322]),
        },
    }
    evidence["images"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.glob("*.png"))
    }
    (out / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Verified two expert episodes and two simulation runs", model.sha256)


if __name__ == "__main__":
    main()
