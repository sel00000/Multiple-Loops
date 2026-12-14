"""Lossless local LeRobot v3 episodes for the A0912 V square-insertion task."""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

FPS = 25
TASK = "Pick up both blocks and insert each into its matching square socket."
REPO_ID = "local/a0912_v_square_insert"
ROBOT = "a0912_v_dual_2f85"
RGB = "observation.images.head"
STATE = "observation.state"
ACTION = "action"
MANIFEST = "meta/fit.json"
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
INDICES = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def _features(h, w):
    def vector(grip):
        names = [
            f"arm{i}_{name}"
            for i in (1, 2)
            for name in [*(f"joint_{n}" for n in range(1, 7)), grip]
        ]
        return {"shape": (14,), "names": names, "dtype": "float32"}

    return {
        RGB: {
            "shape": (3, h, w),
            "names": ["channel", "height", "width"],
            "dtype": "image",
        },
        STATE: vector("gripper_closure"),
        ACTION: vector("gripper_command"),
    }


def _file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _signature(item, arrays, first=False):
    """Bind the pixels, control sequence and original source identity to one episode."""
    keys = ("episode_index", "length", "source", "source_sha256", "seed", "split")
    identity = [item[k] for k in keys]
    if first:
        identity.append(item["sha256"])
    h = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode())
    for name in ("state", "action", "timestamp", "rgb"):
        data = arrays[name]
        if first and name == "rgb":
            data = data[:1]
        h.update(str(data.shape).encode())
        h.update(
            memoryview(
                np.ascontiguousarray(data, dtype="u1" if name == "rgb" else "<f4")
            ).cast("B")
        )
    return h.hexdigest()


def _validate(a, n, shape):
    if (
        n < 1
        or a["rgb"].dtype != np.uint8
        or a["rgb"].shape != (n, *shape, 3)
        or min(shape) < 1
    ):
        raise ValueError("expected nonempty uint8 RGB frames of consistent size")
    for key in ("state", "action"):
        v = a[key]
        if v.dtype != np.float32 or v.shape != (n, 14) or not np.isfinite(v).all():
            raise ValueError(f"invalid {key}, expected finite float32 [T,14]")
        if np.any((v[:, 6::7] < 0) | (v[:, 6::7] > 1)):
            raise ValueError(f"invalid {key} gripper closure")
    t = a["timestamp"]
    if (
        t.shape != (n,)
        or t.dtype.kind != "f"
        or not np.allclose(t, np.arange(n) / FPS, rtol=1e-7, atol=1e-6)
    ):
        raise ValueError("timestamps must start at zero and follow the 25 Hz clock")
    # The official writer generates timestamps from the per-episode frame index.
    a["timestamp"] = (np.arange(n) / FPS).astype(np.float32)


def _raw(path, expected_shape=None):
    with np.load(path, allow_pickle=False) as src:
        keys = ("rgb", "state", "action", "timestamp")
        if not set(keys).issubset(src.files):
            raise ValueError(f"missing required fields in {path.name}")
        a = {name: src[name] for name in keys}
        if "seed" in src:
            seed = src["seed"]
            if seed.size != 1 or seed.dtype.kind not in "iu":
                raise ValueError("invalid episode seed")
            seed = int(seed.item())
        else:
            match = re.search(r"(\d+)$", path.stem)
            seed = int(match[1]) if match else None
    if a["rgb"].ndim != 4:
        raise ValueError("expected RGB video [T,H,W,3]")
    _validate(a, len(a["rgb"]), expected_shape or a["rgb"].shape[1:3])
    return a, seed


def _write(source, root, dataset_cls):
    files = sorted(source.glob("*.npz"))
    if not files:
        raise ValueError("no input NPZ episodes")
    writer = None
    episodes = []
    shape = None
    try:
        for i, path in enumerate(files):
            a, seed = _raw(path, shape)
            if writer is None:
                shape = a["rgb"].shape[1:3]
                writer = dataset_cls.create(
                    REPO_ID,
                    root=root,
                    fps=FPS,
                    robot_type=ROBOT,
                    features=_features(*shape),
                    use_videos=False,
                    video_backend="pyav",
                    image_writer_threads=4,
                )
            item = {
                "episode_index": i,
                "source": path.name,
                "source_sha256": _file_hash(path),
                "seed": seed,
                "length": len(a["rgb"]),
                "split": "train",
            }
            item["sha256"] = _signature(item, a)
            item["first_sha256"] = _signature(item, a, first=True)
            for rgb, state, action in zip(
                a["rgb"], a["state"], a["action"], strict=True
            ):
                writer.add_frame({RGB: rgb, STATE: state, ACTION: action, "task": TASK})
            writer.save_episode()
            episodes.append(item)
    finally:
        if writer is not None:
            writer.finalize()
    manifest = {
        "repo_id": REPO_ID,
        "episodes": episodes,
        "stats_sha256": _file_hash(root / "meta/stats.json"),
    }
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _index(root):
    meta = root / "meta"
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    items = manifest["episodes"]
    n = len(items)
    if (
        not n
        or manifest["repo_id"] != REPO_ID
        or info["codebase_version"] != "v3.0"
        or info["fps"] != FPS
        or info["robot_type"] != ROBOT
        or info["data_path"] != DATA
        or info["total_episodes"] != n
        or info["total_tasks"] != 1
        or info["splits"] != {"train": f"0:{n}"}
        or info["video_path"] is not None
        or _file_hash(meta / "stats.json") != manifest["stats_sha256"]
    ):
        raise ValueError("invalid LeRobot metadata")
    features = info["features"]
    if set(features) != {RGB, STATE, ACTION, *INDICES}:
        raise ValueError("unexpected LeRobot features")
    _, h, w = features[RGB]["shape"]
    if any(
        features[k] != {**v, "shape": list(v["shape"])}
        for k, v in _features(h, w).items()
    ):
        raise ValueError("unexpected LeRobot features")
    if pq.read_table(meta / "tasks.parquet").to_pylist() != [
        {"task": TASK, "task_index": 0}
    ]:
        raise ValueError("incorrect task label")
    columns = [
        "episode_index",
        "tasks",
        "length",
        "dataset_from_index",
        "dataset_to_index",
        "data/chunk_index",
        "data/file_index",
    ]
    rows = pq.read_table(meta / "episodes", columns=columns).to_pylist()
    rows.sort(key=lambda x: x["episode_index"])
    offset = 0
    sizes = {}
    index = []
    for i, (item, row) in enumerate(zip(items, rows, strict=True)):
        size = item["length"]
        if (
            size <= 0
            or item["split"] != "train"
            or item["episode_index"] != i
            or row["episode_index"] != i
            or row["length"] != size
            or row["dataset_from_index"] != offset
            or row["dataset_to_index"] != offset + size
            or row["tasks"] != [TASK]
        ):
            raise ValueError(f"invalid episode boundaries at {i}")
        file = root / DATA.format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        sizes[file] = sizes.get(file, 0) + size
        index.append((file, offset, item))
        offset += size
    if offset != info["total_frames"] or set((root / "data").rglob("*.parquet")) != set(
        sizes
    ):
        raise ValueError("incorrect LeRobot data inventory")
    types = {name: pa.int64() for name in INDICES}
    types["timestamp"] = pa.float32()
    types[STATE] = types[ACTION] = pa.list_(pa.float32(), 14)
    for path, expected in sizes.items():
        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow
        if (
            parquet.metadata.num_rows != expected
            or set(schema.names) != set(features)
            or any(schema.field(name).type != dtype for name, dtype in types.items())
        ):
            raise ValueError("unexpected parquet rows or columns")
    return index, (h, w)


def _png(value, shape):
    with Image.open(io.BytesIO(value["bytes"])) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != shape[::-1]:
            raise ValueError("expected lossless RGB PNG")
        return np.asarray(image)


def read_episodes(output: Path, *, first_rgb_only=False):
    """Yield train episodes without torch. First-image mode still checks every control and time."""
    index, shape = _index(Path(output))
    for file, offset, item in index:
        i, n = item["episode_index"], item["length"]
        table = pq.read_table(
            file, filters=[("episode_index", "=", i)], use_threads=False
        )
        if (
            len(table) != n
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
            or not np.array_equal(table["index"].to_numpy(), offset + np.arange(n))
            or not np.all(table["task_index"].to_numpy() == 0)
            or not np.array_equal(
                table["timestamp"].to_numpy(), (np.arange(n) / FPS).astype(np.float32)
            )
        ):
            raise ValueError(f"invalid frame indices or timestamps at episode {i}")
        values = table[RGB].slice(0, 1 if first_rgb_only else n).to_pylist()
        a = {
            "rgb": np.stack([_png(v, shape) for v in values]),
            "state": np.asarray(table[STATE].to_pylist(), dtype=np.float32),
            "action": np.asarray(table[ACTION].to_pylist(), dtype=np.float32),
            "timestamp": table["timestamp"].to_numpy(),
        }
        if _signature(item, a, first=True) != item["first_sha256"] or (
            not first_rgb_only and _signature(item, a) != item["sha256"]
        ):
            raise ValueError(f"changed LeRobot training values in episode {i}")
        yield {**item, **a}


def _native(root, source=None):
    from importlib.metadata import version

    from datasets import disable_progress_bars
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    disable_progress_bars()
    if source is not None:
        _write(source, root, LeRobotDataset)
    dataset = LeRobotDataset(
        REPO_ID, root=root, video_backend="pyav", return_uint8=True
    )
    count = samples = episodes = 0
    for ep in read_episodes(root):
        n = ep["length"]
        for j in sorted({0, n // 2, n - 1}):
            row = dataset[count + j]
            if (
                row["task"] != TASK
                or int(row["episode_index"]) != episodes
                or int(row["frame_index"]) != j
                or int(row["index"]) != count + j
                or float(row["timestamp"]) != float(ep["timestamp"][j])
            ):
                raise ValueError("native LeRobot row mismatch")
            pixels = row[RGB].numpy().transpose(1, 2, 0)
            # The image backend can return CHW float tensors even when the
            # video backend is configured for uint8. Recover original bytes.
            if pixels.dtype != np.uint8:
                pixels = np.rint(pixels * 255)
            np.testing.assert_array_equal(pixels, ep["rgb"][j])
            np.testing.assert_array_equal(row[STATE].numpy(), ep["state"][j])
            np.testing.assert_array_equal(row[ACTION].numpy(), ep["action"][j])
            samples += 1
        count += n
        episodes += 1
    if len(dataset) != count or dataset.num_episodes != episodes:
        raise ValueError("native LeRobot count mismatch")
    return {
        "format": "v3.0",
        "lerobot": version("lerobot"),
        "fps": FPS,
        "task": TASK,
        "episodes": episodes,
        "frames": count,
        "frames_verified": count,
        "native_samples": samples,
        "sha256": _file_hash(root / MANIFEST),
    }


def _run(root, source=None):
    default = (
        sys.executable
        if find_spec("lerobot")
        else Path.home() / ".venvs/sat-lerobot/bin/python"
    )
    python = os.environ.get("LEROBOT_PYTHON", str(default))
    if not Path(python).is_file():
        raise FileNotFoundError(
            "install scripts/requirements-lerobot.txt and set LEROBOT_PYTHON"
        )
    result = subprocess.run(
        [
            python,
            "-m",
            "assembly.fit_lerobot",
            "_native",
            root,
            *([source] if source else []),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "OMP_NUM_THREADS": "1",
        },
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(
            result.stderr.strip() or f"LeRobot worker exited {result.returncode}"
        )
    return json.loads(result.stdout.splitlines()[-1])


def verify(output: Path):
    """Verify every frame independently and sample each episode via the native loader."""
    return _run(Path(output).resolve())


def build(source_dir: Path, output: Path):
    """Write, verify and atomically install a new dataset. Preserve any existing files."""
    source, dest = Path(source_dir).resolve(), Path(output).absolute()
    if not any(source.glob("*.npz")):
        raise ValueError("no input NPZ episodes")
    if dest.is_symlink() or (
        dest.exists() and (not dest.is_dir() or any(dest.iterdir()))
    ):
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch, TemporaryDirectory(dir=dest.parent) as temp:
        local = Path(scratch) / "dataset"
        report = _run(local, source)
        (local / "meta/verification.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        staged = Path(temp) / "dataset"
        shutil.move(local, staged)
        if dest.exists():
            dest.rmdir()
        staged.rename(dest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify", "_native"))
    parser.add_argument("path", type=Path)
    parser.add_argument("other", nargs="?", type=Path)
    args = parser.parse_args()
    if args.command == "build" and not args.other:
        parser.error("build requires SOURCE OUTPUT")
    if args.command == "verify" and args.other:
        parser.error("verify requires only OUTPUT")
    print(
        json.dumps(
            {"build": build, "verify": verify, "_native": _native}[args.command](
                args.path, *([args.other] if args.other else [])
            )
        )
    )
