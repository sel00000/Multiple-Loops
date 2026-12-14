"""Render the measured cloned trajectory. This process never drives the robot."""

import argparse
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .cube_bench import validate
from .cube_rebuild import ORDER, CubeRig
from .episodes import digest

LABELS = (
    "프레임  +X",
    "프레임  +Y",
    "프레임  -X",
    "프레임  -Y",
    "하판  -Z",
    "상판  +Z",
    "태양광 패널  +X",
    "태양광 패널  +Y",
    "태양광 패널  -X",
    "태양광 패널  -Y",
)
PHASES = {
    "index": "조립면 회전",
    "approach": "보관대 접근",
    "touch": "접촉 확인",
    "lift": "인양",
    "carry": "이송",
    "lower": "정렬",
    "fit": "안착",
    "probe": "접촉 탐색",
    "withdraw": "공구 후퇴",
    "home": "원위치 복귀",
    "verify": "지그 해제 후 검사",
}
MINT = "#62e3ce"
WHITE = "#edf5fc"
GRAY = "#9cb4ca"
GOLD = "#ffc374"
BG = "#081320"
W, H = 1440, 810
VW, VH = 1080, 710


@lru_cache
def font(sz, bold=False):
    name = "malgunbd.ttf" if bold else "malgun.ttf"
    directory = Path(
        os.environ.get("CUBE_FONTS", Path.home() / ".local/share/fonts/win-ko")
    )
    return ImageFont.truetype(str(directory / name), sz)


def shot(rig, viewer, q, angle, el, dist, z):
    rig.data.qpos[:] = q
    mj.mj_kinematics(rig.model, rig.data)
    mj.mj_camlight(rig.model, rig.data)
    mj.mj_fwdPosition(rig.model, rig.data)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.60, 0, z]
    cam.azimuth = angle
    cam.elevation = el
    cam.distance = dist
    viewer.update_scene(rig.data, camera=cam)
    return Image.fromarray(viewer.render())


def display(raw, phase, idx, t, done, report, ending):
    img = Image.new("RGB", (W, H), BG)
    img.paste(raw, (0, 50))
    draw = ImageDraw.Draw(img)

    def text(x, y, s, sz, c=WHITE, b=False, anchor="lm"):
        draw.text((x, y), s, fill=c, font=font(sz, b), anchor=anchor)

    draw.rectangle([VW, 50, W, H - 50], fill="#102234")
    text(25, 24, "ORESAT    /    1U", 20, MINT, True)
    text(237, 24, "A0912    ·    10개 부품 정밀 조립", 19, WHITE, True)
    text(
        W - 26,
        24,
        "MuJoCo     /     행동복제     /     잡음 없음     /     본편 4배속",
        17,
        GRAY,
        False,
        "rm",
    )
    x = VW + 27
    text(x, 93, "장착 완료", 18, GRAY)
    text(x, 147, f"{done:02}  /  10", 41, MINT, True)
    for j, label in enumerate(LABELS):
        y = 222 + j * 41
        if j == idx and done <= j:
            draw.rounded_rectangle([x - 10, y - 18, W - 18, y + 20], 6, "#254257")
        text(x, y, f"{j + 1:02}", 16, GRAY)
        text(x + 49, y, label, 19, WHITE if j <= idx else GRAY, j == idx)
        if j < done:
            draw.ellipse((W - 46, y - 5, W - 36, y + 5), fill=MINT)
        elif j == idx:
            draw.ellipse((W - 46, y - 5, W - 36, y + 5), fill=GOLD)
    draw.line((x, 641, W - 26, 641), fill="#355166")
    if not done:
        text(x, 678, "조립 전", 18, GRAY)
        text(x, 717, "자유 강체 10개", 23, WHITE, True)
    else:
        if ending:
            a, b = np.max(report["retention"], axis=0)
            label = "해제 후 1초간 최대 오차"
        else:
            p = report["parts"][done - 1]
            a, b = p["mm"], p["deg"]
            label = f"{done:02}   장착 직전 오차"
        text(x, 678, label, 18, GRAY)
        text(x, 716, f"{a:.3f} mm    {b:.3f}°", 24, MINT, True)
    text(
        25,
        H - 25,
        "완료  ·  지그 해제 후 1초 유지" if ending else PHASES[phase],
        19,
        MINT,
        True,
    )
    text(VW - 22, H - 25, f"SIM   {t:05.2f} s", 17, GRAY, False, "rm")
    text(W - 26, H - 25, "허용 오차    0.5 mm   /   0.5°", 17, WHITE, False, "rm")
    draw.rectangle((0, H - 51, int(VW * t / report["time_s"]), H - 48), MINT)
    return img


def load_run(folder):
    report = json.loads((folder / "test_700_00.json").read_text())
    validate(report)
    trace = folder / "test_700_00_trace.npz"
    if (
        not report["success"]
        or digest(trace) != report["trace"]
        or digest(folder / "clone.npz") != report["checkpoint"]
    ):
        raise ValueError("replay mismatch")
    with np.load(trace, allow_pickle=False) as z:
        return report, dict(z)


def render(folder, out):
    report, s = load_run(folder)
    rig = CubeRig()
    rig.reset(700)
    m = rig.model
    m.vis.global_.fovy = 32
    m.vis.quality.offsamples = 0
    m.light_castshadow[:] = False
    targets = [rig.ids["mount", p] for p in ORDER]
    out.mkdir(exist_ok=True, parents=True)
    with mj.Renderer(m, height=VH, width=VW, max_geom=2000) as viewer:

        def frame(k, orbit=None):
            i, t, phase = s["ids"][k], s["times"][k], s["phases"][k]
            done = int(s["active"][k, targets].sum()) if phase != "verify" else 10
            if orbit is not None:
                view = (
                    115 + 110 * orbit,
                    -29 - 13 * np.sin(np.pi * orbit),
                    0.44,
                    0.219,
                )
            elif phase in ("lower", "fit", "withdraw", "verify"):
                view = (130 if i % 2 == 0 else 62, -32, 0.519, 0.243)
            elif phase == "home":
                view = (112, -33, 0.67, 0.235)
            else:
                view = (
                    (108, 69, 112, 67, 95, 122, 100, 63, 106, 68)[i],
                    -51,
                    1.50,
                    0.237,
                )
            raw = shot(rig, viewer, s["qpos"][k], *view)
            return display(raw, phase, i, t, done, report, orbit is not None)

        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "OreSat-assembly.mp4"),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:

            def emit(img, n=1):
                buf = img.tobytes()
                for _ in range(n):
                    proc.stdin.write(buf)

            emit(frame(0), 22)
            for k in range(0, len(s["ids"]), 4):
                emit(frame(k))
                if k % 400 == 0:
                    print(k, flush=True)
            for u in np.linspace(0, 1, 80):
                emit(frame(-1, u * u * (3 - 2 * u)))
            emit(frame(-1, 1.0), 18)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("video encoding failed")
    m.vis.quality.offsamples = 4
    m.vis.quality.shadowsize = 2048
    m.light_castshadow[0] = True
    with mj.Renderer(m, height=840, width=1344, max_geom=2000) as viewer:
        for name, k, view in [
            ("parts", 0, (106, -55, 1.51, 0.244)),
            ("frame", 829, (123, -29, 0.496, 0.235)),
            ("panel", 1465, (64, -31, 0.49, 0.236)),
            ("assembled", -1, (125, -32, 0.435, 0.219)),
        ]:
            img = shot(rig, viewer, s["qpos"][k], *view)
            img.save(out / (name + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runs/cube_rebuild"))
    parser.add_argument("--out", type=Path, default=Path("results/cube_rebuild"))
    args = parser.parse_args()
    render(args.folder, args.out)
