"""Replay the held-out policy run and its unannotated head-height RGB stream."""

import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from . import fit_camera
from .cube_video import font
from .earth_video import shot
from .episodes import digest
from .fit_env import FOLDER, LABELS, OUT, PERIOD, PHASES, STEPS, InsertionBench, xml
from .fit_rollout import TEST, save_arrays
from .vision_grip import PINCH
from .vision_studio import FRONT, scene

FPS = round(1 / PERIOD)
SEED = TEST[0]
CLOSE = (164, -27, 1.34, 0.586, 0.203)
SOCKET = (176, -45, 1.22, 0.672, 0.180)
TEAL, LIGHT, SUB = "#72E2CB", "#F4F8FD", "#A9BFD1"
TITLES = {
    "approach": "두 부품 위로 이동",
    "descend": "양팔을 함께 내리기",
    "close": "양쪽 그리퍼 닫기",
    "lift": "부품 두 개 들어 올리기",
    "carry": "같은 색 소켓으로 이송",
    "insert": "소켓 안으로 삽입",
    "open": "손가락 벌리기",
    "withdraw": "그리퍼 들어 올리기",
    "return": "양팔 복귀",
    "verify": "분리 후 안착 확인",
}
typeface = lru_cache(maxsize=24)(font)


def sensor(b, t):
    rgb = np.empty((len(t["qpos"]), fit_camera.HEIGHT, fit_camera.WIDTH, 3), np.uint8)
    try:
        for j, q in enumerate(t["qpos"]):
            b.data.qpos[:] = q
            mj.mj_fwdPosition(b.model, b.data)
            if not np.array_equal(b.state(), t["state"][j]):
                raise ValueError("mismatched policy state")
            rgb[j] = fit_camera.render(b)
    finally:
        fit_camera.close()
    return rgb


def studio(b):
    root = scene(PINCH, samples=4, root=xml())
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if m.nq != b.model.nq or m.nmocap != b.model.nmocap:
        raise ValueError("incorrect replay scene")
    d = mj.MjData(m)
    d.mocap_pos[:] = b.data.mocap_pos
    d.mocap_quat[:] = b.data.mocap_quat
    return m, d


def frame(outer, rgb, t, row, j):
    canvas = Image.new("RGB", (1280, 720), "#0D1C2B")
    canvas.paste(outer, (20, 80))
    draw = ImageDraw.Draw(canvas)

    def put(x, y, s, sz, c=LIGHT, bold=False, anchor="lm"):
        draw.text((x, y), s, fill=c, font=typeface(sz, bold), anchor=anchor)

    put(26, 37, "A0912", 26, TEAL, True)
    put(138, 37, "양팔 부품 조립", 26, LIGHT, True)
    put(812, 39, "행동복제   /   평가 배치 " + str(row["seed"]), 18, SUB, False, "rm")
    put(858, 40, "머리 높이의 RGB 영상", 21, LIGHT, True)
    put(1257, 40, "25 Hz", 18, TEAL, True, "rm")
    canvas.paste(
        Image.fromarray(rgb).resize((400, 300), Image.Resampling.BILINEAR), (858, 80)
    )
    put(858, 411, "정책은 첫 영상과 초기 관절 상태로", 19)
    put(858, 441, "17.96초 동안의 명령을 예측합니다.", 19)
    draw.line((858, 475, 1257, 475), fill="#355065")
    put(858, 509, "부품 높이 변화", 18, SUB, True)
    put(1257, 509, "초기 위치 기준", 16, SUB, False, "rm")
    rise = t["rise"][j - 1] * 1000 if j else np.zeros(2)
    for i, (label, tint) in enumerate((("빨강", "#FF9380"), ("파랑", "#6FCCFF"))):
        y = 555 + 44 * i
        put(858, y, label, 18, tint, True)
        draw.rounded_rectangle((919, y - 5, 1132, y + 5), radius=5, fill="#233B50")
        w = round(213 * np.clip(rise[i] / 140.0, 0, 1))
        if w > 1:
            draw.rounded_rectangle(
                (919, y - 5, 919 + w, y + 5), radius=min(5, w // 2), fill=tint
            )
        put(1257, y, f"{max(0.0, rise[i]):.1f} mm", 18, LIGHT, True, "rm")
    phase = LABELS[j]
    num = [p for p, n in PHASES].index(phase) + 1
    put(23, 663, f"{num:02d} / 10", 20, TEAL, True)
    put(128, 662, TITLES[phase], 24, LIGHT, True)
    if phase == "verify":
        put(
            813, 664, f"최종 최대 오차  {row['max_xy_mm']:.3f} mm", 19, TEAL, True, "rm"
        )
    else:
        put(
            813, 664, "MuJoCo    /    지구 중력    /    2F-85 × 2", 17, SUB, False, "rm"
        )
    put(858, 664, f"{j / FPS:05.2f}  /  {STEPS / FPS:05.2f} s", 19, LIGHT, True)
    put(1257, 664, "실시간 재생", 17, SUB, False, "rm")
    draw.rectangle((20, 700, 1258, 704), fill="#233B50")
    draw.rectangle((20, 700, 20 + round(1238 * (j + 1) / STEPS), 704), fill=TEAL)
    return canvas


def segment(batch):
    folder, start, stop, t = batch
    b = InsertionBench(SEED)
    np.save(folder / f"head_{start}.npy", sensor(b, t))
    m, d = studio(b)
    with (
        mj.Renderer(m, 540, 800, max_geom=2000) as r,
        (folder / f"outer_{start}.raw").open("wb") as f,
    ):
        for j, pose in enumerate(t["qpos"], start):
            view = FRONT if j < 84 or j >= 367 else CLOSE if j < 259 else SOCKET
            f.write(shot(m, d, r, pose, view).tobytes())
    return start, stop


def encode(folder, intervals, t, row):
    rgb = np.concatenate([np.load(folder / f"head_{a}.npy") for a, _ in intervals])
    if hashlib.sha256(rgb[0].tobytes()).hexdigest() != row["initial_rgb_sha256"]:
        raise ValueError("first observation differs from policy input")
    save_arrays(
        FOLDER / "demo_rgb.npz",
        {"rgb": rgb, "seed": np.int64(SEED), "timestamp": t["timestamp"]},
    )
    for j in (0, 235, 448):
        Image.fromarray(rgb[j]).save(OUT / f"bc_{j}.png")
    print("Saved aligned RGB")
    with TemporaryDirectory(dir=OUT) as directory:
        movie = Path(directory) / "assembly.mp4"
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1280x720",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            for a, z in intervals:
                with (folder / f"outer_{a}.raw").open("rb") as data:
                    for j in range(a, z):
                        outer = Image.frombytes(
                            "RGB", (800, 540), data.read(800 * 540 * 3)
                        )
                        proc.stdin.write(frame(outer, rgb[j], t, row, j).tobytes())
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("movie encoder")
        movie.replace(OUT / movie.name)
    print("Saved 25 Hz replay")


def build(jobs=6):
    row = next(
        r
        for r in json.loads((OUT / "trials.json").read_text())
        if r["mode"] == "bc" and r["seed"] == SEED
    )
    path = FOLDER / f"bc/bc_{SEED}.npz"
    if row.get("sha256") != digest(path):
        raise ValueError("policy trace changed")
    with np.load(path, allow_pickle=False) as data:
        t = dict(data)
    b = InsertionBench(SEED)
    m, d = studio(b)
    with mj.Renderer(m, 792, 1408, max_geom=2000) as r:
        shot(m, d, r, t["qpos"][235], CLOSE).save(OUT / "assembly.png")
    print("Saved held-out insertion image")
    if jobs < 1 or jobs > STEPS:
        raise ValueError("expected 1 to 449 workers")
    with (
        TemporaryDirectory() as directory,
        ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool,
    ):
        folder = Path(directory)
        ranges = np.linspace(0, STEPS, jobs + 1, dtype=int)
        segments = [
            (folder, a, z, {k: t[k][a:z] for k in ("qpos", "state")})
            for a, z in pairwise(ranges)
        ]
        intervals = list(pool.map(segment, segments))
        encode(folder, intervals, t, row)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    build(parser.parse_args().jobs)
