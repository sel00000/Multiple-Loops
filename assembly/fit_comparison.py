"""Replay nominal, displaced and registered observations in the same dynamic scene.

The comparison uses the exact commands predicted from a rendered first observation.
Only the presentation cameras, timing and labels are set here.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import fit_camera
from .earth_video import shot
from .episodes import digest, write_json
from .fit_env import FOLDER, OUT, PERIOD, STEPS, InsertionBench
from .fit_eval import POLICY, commands
from .fit_media import FRONT, studio
from .fit_rollout import TEST, execute
from .vision_grip import gap_mm

SEED = TEST[0]
FPS = round(1 / PERIOD)
SIZE = (1440, 810)
VIEW = (684, 418)
CARRY = (165, -27, 1.35, 0.588, 0.203)
PLACE = (176, -39, 1.37, 0.621, 0.185)
FINISH = (180, -68, 1.32, 0.59, 0.157)
SLOW = range(108, 168)
INTRO, END = 60, 100
# A fresh OpenGL context can round edge pixels differently on its first
# frame. Keep the original eight context boundaries independent of CPU count.
RENDER_GROUPS = 8


def require(valid, message):
    if not valid:
        raise ValueError(message)


def replay():
    data = {}
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    records = [
        row
        for name in ("trials", "sensitivity")
        for row in json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        if row["seed"] == SEED
    ]
    require(
        digest(POLICY) == summary["checkpoint_sha256"],
        "checkpoint differs from evaluation",
    )
    for tag, mode, align in (
        ("baseline", "bc", False),
        ("shifted", "pixel", False),
        ("aligned", "pixel", True),
    ):
        b = InsertionBench(SEED)
        try:
            actions, diag = commands(b, mode, align)
        finally:
            fit_camera.close()
        verdict, t = execute(b, actions)
        result = verdict | diag | {"mode": mode}
        if not align:
            saved = next(row for row in records if row["mode"] == mode)
            require(
                result == {k: v for k, v in saved.items() if k != "sha256"},
                f"replay differs for {mode}",
            )
            if mode == "bc":
                path = FOLDER / f"bc/bc_{SEED}.npz"
                require(digest(path) == saved["sha256"], "altered rollout")
                with np.load(path, allow_pickle=False) as source:
                    require(
                        all(np.array_equal(t[k], source[k]) for k in t),
                        "trace differs from saved run",
                    )
        require(len(t["qpos"]) == STEPS, "incomplete comparison")
        gaps = []
        for q in t["qpos"]:
            b.data.qpos[:] = q
            mj.mj_fwdPosition(b.model, b.data)
            gaps.append(gap_mm(b, 0))
        data[tag] = {
            "result": result,
            "poses": t["qpos"],
            "action_hash": hashlib.sha256(t["action"].tobytes()).hexdigest(),
            "gaps": np.asarray(gaps),
            # The logs record forces and height at the end of the commanded interval.
            "height": np.vstack([np.zeros((1, 2)), 1000 * t["rise"][:-1]]),
            "force": np.concatenate([np.zeros((1, 2, 2)), t["forces"][:-1]]),
        }
    a, f, c = data.values()
    require(
        a["result"]["success"]
        and f["result"]["reason"] == "no_paired_lift"
        and c["result"]["success"],
        "unexpected verdicts",
    )
    require(c["result"]["detected_shift_px"] == [1, 0], "unexpected registration")
    require(
        np.array_equal(a["poses"], c["poses"]) and a["action_hash"] == c["action_hash"],
        "registered commands differ",
    )
    require(
        np.array_equal(a["poses"][0], f["poses"][0]), "different initial conditions"
    )
    return data


def image(r, b, m, d, pose, j):
    if j not in SLOW:
        view = (
            FRONT
            if j < SLOW.start
            else CARRY
            if j < 269
            else PLACE
            if j < 370
            else FINISH
        )
        return shot(m, d, r, pose, view)
    # Straight-on view of the red block. Both clips share the same fixed centre.
    d.qpos[:] = pose
    mj.mj_fwdPosition(m, d)
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.azimuth, camera.elevation, camera.distance = 0, 0, 0.36
    w = np.clip((j - 146) / 22, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    height = 0.16 + 0.116 * w
    camera.lookat[:] = [*b.start[0, :2], 0.155 + 0.05 * w]
    r.update_scene(d, camera=camera)
    for eye in r.scene.camera:
        eye.orthographic = True
        eye.frustum_top, eye.frustum_bottom = height / 2, -height / 2
        eye.frustum_width = 0
    return Image.fromarray(r.render())


def segment(request):
    folder, start, stop, poses = request
    b = InsertionBench(SEED)
    m, d = studio(b)
    with mj.Renderer(m, VIEW[1], VIEW[0], max_geom=2000) as r:
        for j in range(start, stop):
            for idx, t in enumerate(poses):
                image(r, b, m, d, t[j - start], j).save(
                    folder / f"{j}_{idx}.png", compress_level=1
                )
    return start, stop


def renders(folder, data, jobs):
    require(1 <= jobs <= STEPS, "invalid worker count")
    series = [data[k]["poses"] for k in ("baseline", "shifted")]
    pieces = [
        (folder, int(group[0]), int(group[-1]) + 1, [arr[group] for arr in series])
        for group in np.array_split(np.arange(STEPS), RENDER_GROUPS)
    ]
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(pieces)), mp_context=get_context("spawn")
    ) as pool:
        for start, stop in pool.map(segment, pieces):
            print(f"rendered {start}–{stop - 1}", flush=True)


BG = "#0c1929"
WHITE = "#f0f7fe"
PALE = "#b6cade"
TEAL = "#7cebd2"
ORANGE = "#ffba7c"
BORDER = "#2d445b"
PANEL = "#172b41"
COLUMNS = (24, 732)
COLORS = (TEAL, ORANGE)


@lru_cache(maxsize=16)
def font(size, bold):
    path = Path(os.environ.get("CUBE_FONTS", Path.home() / ".local/share/fonts/win-ko"))
    windows = Path(os.environ.get("WINDIR", "/mnt/c/Windows")) / "Fonts"
    for name in (
        path / ("malgunbd.ttf" if bold else "malgun.ttf"),
        windows / ("malgunbd.ttf" if bold else "malgun.ttf"),
        path / "NotoSansKR-VF.ttf",
        Path("/usr/share/fonts/opentype/noto")
        / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"),
    ):
        if name.is_file():
            result = ImageFont.truetype(
                str(name), size, index=1 if name.suffix == ".ttc" else 0
            )
            if name.suffix == ".ttf" and "VF" in name.name:
                result.set_variation_by_axes([700 if bold else 400])
            return result
    raise FileNotFoundError(
        "Set CUBE_FONTS to the folder containing Malgun Gothic or NotoSansKR-VF.ttf"
    )


def put(draw, x, y, label, size=20, color=WHITE, bold=False, anchor="lm"):
    face = font(size, bold)
    left, _, right, _ = draw.textbbox((x, y), label, font=face, anchor=anchor)
    require(left >= 0 and right <= SIZE[0], f"text outside canvas: {label}")
    draw.text((x, y), label, fill=color, font=face, anchor=anchor)


def pair(panel, folder, j, y):
    for i, x in enumerate(COLUMNS):
        with Image.open(folder / f"{j}_{i}.png") as photo:
            require(photo.size == VIEW, "unexpected render size")
            panel.paste(photo, (x, y))


def caption(j):
    if j < 50:
        return "같은 배치와 같은 정책으로 실행합니다. 오른쪽 실험에서만 첫 RGB 영상을 한 픽셀 옮겼습니다."
    if j < 108:
        return "큐브 폭은 80 mm입니다. 그리퍼를 완전히 열면 한쪽에 약 2.6 mm의 틈이 남습니다."
    if j < 137:
        return "오른쪽에서는 내려오는 손가락 하나가 큐브의 위쪽 모서리에 먼저 닿습니다."
    if j < 155:
        return (
            "한쪽 패드에만 힘이 걸리면 반대쪽이 비어 있어 큐브를 들어 올릴 수 없습니다."
        )
    if j < 220:
        return "두 부품이 동시에 60 mm 이상 올라가야 합니다. 오른쪽에서는 그리퍼만 올라갑니다."
    if j < 280:
        return "정책은 시작할 때 동작 전체를 예측합니다. 파지에 실패해도 빈손으로 이송을 계속합니다."
    if j < 350:
        return "80 mm 큐브를 안쪽 폭 84 mm인 홈에 끼운 다음 손가락을 벌립니다."
    return "양손이 물러난 뒤 1초간 두 큐브의 위치와 자세, 삽입 깊이, 바닥 접촉과 정지를 확인합니다."


def contact(t, j):
    n = int(np.sum(t["force"][j, 0] > 0))
    return ("접촉 전" if j < 140 else "접촉 없음", "한쪽만 접촉", "양쪽 접촉")[n]


def panel(folder, data, j, stage="live"):
    canvas = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(canvas)
    start, finish = stage == "intro", stage == "end"
    live = not start and not finish
    title = (
        "첫 영상이 한 픽셀 밀리면 어떻게 될까?"
        if start
        else "양팔 조립   /   성공과 실패"
        if live
        else "작업대 양쪽 경계로 첫 영상을 다시 맞춘 결과"
    )
    put(d, 26, 39, title, 31, WHITE, True)
    put(
        d,
        1414,
        42,
        "A0912 × 2    /    2F-85 × 2    /    MuJoCo    /    배치 62000",
        18,
        PALE,
        True,
        "rm",
    )
    d.line((24, 81, 1416, 81), BORDER, 2)
    pair(canvas, folder, j, 147)
    labels = (
        ("기본 영상", "첫 영상만 오른쪽으로 1픽셀 이동")
        if not finish
        else ("보정 후   /   성공", "보정 전   /   실패")
    )
    for i, (x, c, label) in enumerate(zip(COLUMNS, COLORS, labels, strict=True)):
        key = ("aligned" if finish else "baseline", "shifted")[i]
        trace = data[key]
        row = trace["result"]
        d.rounded_rectangle((x, 103, x + 7, 128), 3, c)
        put(d, x + 21, 115, label, 23, c, True)
        put(
            d,
            x + VIEW[0] - 1,
            116,
            f"최대 인식 오차  {row['camera_mm']:.2f} mm",
            18,
            PALE,
            False,
            "rm",
        )
        d.rounded_rectangle((x, 576, x + VIEW[0], 668), 9, PANEL)
        if live:
            if j in SLOW:
                force = trace["force"][j, 0]
                pairs = [
                    ("빨간 큐브", contact(trace, j)),
                    ("두 패드의 접촉력", f"{force[0]:.1f}  /  {force[1]:.1f} N"),
                    ("패드 간격", f"{trace['gaps'][j]:.2f} mm"),
                ]
            else:
                rise = np.maximum(trace["height"][j], 0)
                pads = int(np.sum(np.all(trace["force"][j] > 0, axis=1)))
                pairs = [
                    ("양쪽 접촉", f"{pads} / 2개"),
                    ("빨간 큐브 상승량", f"{rise[0]:.1f} mm"),
                    ("파란 큐브 상승량", f"{rise[1]:.1f} mm"),
                ]
        else:
            pairs = [
                ("조립 결과", "성공" if row["success"] else "실패"),
                ("동시 들기 시간", f"{row['paired_lift_s']:.2f}초"),
                ("최종 수평 오차", f"{row['max_xy_mm']:.3f} mm"),
            ]
        for col, (name, v) in enumerate(pairs):
            xp = x + (19, 224, 475)[col]
            put(d, xp, 602, name, 17, PALE)
            put(d, xp, 637, v, 22, c if col == 0 else WHITE, True)
    if live:
        phase = (
            "빨간 큐브 확대  ·  접촉력은 시뮬레이터 계산값"
            if j in SLOW
            else "양팔 동작"
        )
        put(d, 26, 712, caption(j), 22, WHITE, True)
        put(
            d,
            26,
            759,
            phase + "    /    " + ("⅓ 배속" if j in SLOW else "1배속"),
            17,
            PALE,
        )
        put(
            d,
            1414,
            759,
            f"모의 시간   {j / FPS:05.2f}  /  {STEPS / FPS:.2f} s",
            18,
            PALE,
            True,
            "rm",
        )
        d.rounded_rectangle((24, 784, 1416, 789), 2, BORDER)
        d.rectangle((24, 784, 24 + round(1392 * (j + 1) / STEPS), 789), TEAL)
    elif start:
        put(
            d,
            26,
            717,
            "동일한 초기 자세와 가중치로 비교한 두 번의 실행입니다. 화면은 이송 중인 9.40초 시점입니다.",
            23,
            WHITE,
            True,
        )
        put(
            d,
            26,
            764,
            "전문가 시연 96편    /    RGB 한 장과 초기 관절 상태    /    25 Hz 행동복제    /    접촉과 마찰로 운반",
            19,
            PALE,
        )
    else:
        put(
            d,
            26,
            716,
            "오른쪽 영상의 밀림을 감지해 되돌리면 기본 시험과 같은 명령이 나옵니다. 같은 배치에서 처음부터 다시 실행했습니다.",
            21,
            WHITE,
            True,
        )
        put(
            d,
            26,
            764,
            "카메라 입력에 인위적으로 준 평행 이동을 보정한 시험입니다. 로봇이 움직이는 도중에 재파지하는 기능은 없습니다.",
            19,
            PALE,
        )
    return canvas


def montage(folder):
    canvas = Image.new("RGB", (1440, 1116), BG)
    d = ImageDraw.Draw(canvas)
    for i, (x, label) in enumerate(
        zip(
            COLUMNS,
            ("기본 영상   /   성공", "첫 영상 1픽셀 이동   /   실패"),
            strict=True,
        )
    ):
        put(d, x + 2, 42, label, 30, COLORS[i], True)
    pair(canvas, folder, 145, 86)
    pair(canvas, folder, 235, 610)
    for i, x in enumerate(COLUMNS):
        put(
            d,
            x + 2,
            543,
            "5.80초    "
            + (
                "두 패드가 양쪽 옆면을 누른다."
                if not i
                else "패드 한쪽이 위 모서리에 걸렸다."
            ),
            24,
            WHITE,
            True,
        )
        put(
            d,
            x + 2,
            1067,
            "9.40초    "
            + ("두 부품을 함께 옮긴다." if not i else "두 부품이 작업대에 남았다."),
            24,
            WHITE,
            True,
        )
    return canvas


def encode(directory, folder, data):
    target = directory / "comparison.mp4"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE[0]}x{SIZE[1]}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    schedule = [
        (235, "intro", INTRO),
        *((j, "live", 3 if j in SLOW else 1) for j in range(STEPS)),
        (STEPS - 1, "end", END),
    ]
    p = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for j, stage, count in schedule:
            raw = panel(folder, data, j, stage).tobytes()
            for _ in range(count):
                p.stdin.write(raw)
    finally:
        p.stdin.close()
        if p.wait():
            raise RuntimeError("H.264 encoding failed")
    montage(folder).save(directory / "comparison.png")
    total = sum(n for _, _, n in schedule)
    write_json(
        directory / "comparison.json",
        {
            "seed": SEED,
            "checkpoint_sha256": digest(POLICY),
            "mp4_sha256": digest(target),
            "fps": FPS,
            "frames": total,
            "duration_s": total / FPS,
            "intro_s": INTRO / FPS,
            "end_card_s": END / FPS,
            "slow_frames_inclusive": [SLOW.start, SLOW.stop - 1],
            "slow_speed": 1 / 3,
            "runs": {
                k: {"result": v["result"], "command_sha256": v["action_hash"]}
                for k, v in data.items()
            },
        },
    )
    print(f"Saved {total} frames, {total / FPS:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg with libx264 is required")
    font(22, True)
    data = replay()
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as d, TemporaryDirectory(dir=args.output) as temp:
        renders(Path(d), data, args.jobs)
        encode(Path(temp), Path(d), data)
        for path in Path(temp).iterdir():
            path.replace(args.output / path.name)


if __name__ == "__main__":
    main()
