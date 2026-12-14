"""Render only sampled joint traces from the transfer benchmark with MuJoCo."""

import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .cube_rebuild import add, block
from .cube_video import font
from .earth_learning import read, require
from .earth_video import shot
from .episodes import digest
from .scene import VIS
from .transfer_bench import RESULT, RUN
from .transfer_cases import CASES, world
from .transfer_rig import LIT, make_bench

W, H = 1280, 720
LEFT, VH = 906, 568
FPS = 20
WIDE = (179, -25, 2.57, 0.60, 0.38)
DESK = (180, -51, 1.62, 0.60, 0.20)
BOARD = (180, -64, 1.15, 0.60, 0.155)
MINT = "#6de5cc"
GOLD = "#ffbb68"
BG = "#091523"
LIGHT = "#eef5fc"
MUTED = "#9cb4c9"
PHASE = {
    "reset": "초기 상태",
    "index": "접근",
    "touch": "접촉",
    "lift": "들기",
    "carry": "이송",
    "lower": "하강",
    "fit": "놓기",
    "withdraw": "후퇴",
    "park": "팔 복귀",
    "verify": "유지 검사",
    "poke": "외력 적용",
    "approach": "정렬",
}
CUTS = [
    ("01", 6),
    ("02", 6),
    ("06", 7),
    ("08", 6),
    ("12", 7),
    ("16", 6),
    ("27", 7),
    ("24", 8),
]


def load(code, base=RUN / "bench"):
    r = read(base / (code + "_nominal.json"))
    path = base / (code + "_nominal.npz")
    require(r["trace"] == digest(path), "recording changed")
    with np.load(path, allow_pickle=False) as f:
        t = {k: f[k] for k in f.files}
    return r, t


def studio(case):
    root = make_bench(case)
    w = root.find("worldbody")
    for x in (0.166, 1.034):
        for y in (-0.92, 0.92):
            block(w, [x, y, -0.419], [0.04, 0.04, 0.34], ".31 .4 .5 1", **VIS)
    asset = root.find("asset")
    add(
        asset,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        rgb1=".37 .44 .50",
        rgb2=".41 .48 .54",
        width="128",
        height="128",
    )
    add(
        asset,
        "material",
        name="tiles",
        texture="tiles",
        texrepeat="2 2",
        texuniform="true",
    )
    add(
        w, "geom", type="plane", pos="0 0 -.77", size="0 0 .02", material="tiles", **VIS
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.vis.global_.fovy = 32
    m.vis.quality.offsamples = 2
    m.light_castshadow[:] = False
    m.vis.headlight.ambient[:] = [0.48, 0.49, 0.52]
    m.vis.headlight.diffuse[:] = [0.42, 0.42, 0.44]
    m.light_diffuse[:] *= 0.5
    m.light_specular[:] *= 0.34
    m.vis.map.zfar = 14
    return m


def paint(m, bits):
    for i, b in enumerate(bits):
        m.geom("cap" + str(i)).rgba[:] = np.fromstring(LIT[b], sep=" ")


def goal_picture(m, d, renderer, case, t):
    q = t["qpos"][0].copy()
    if case.category == "buttons":
        paint(m, case.goal["bits"])
        cam = (180, -78, 1.085, 0.60, 0.152)
    else:
        for k, slot in case.goal.items():
            adr = m.jnt_qposadr[m.joint("free_" + k).id]
            q[adr : adr + 7] = np.r_[world(slot), 1, 0, 0, 0]
        cam = (
            (167, -22, 1.04, 0.60, 0.20)
            if case.category == "stack"
            else (180, -82, 1.32, 0.6, 0.128)
        )
    return shot(m, d, renderer, q, cam)


def close(code):
    if code == "02":
        return (155, -25, 1.20, 0.60, 0.233)
    if code in ("16", "17", "27"):
        return (161, -26, 1.42, 0.60, 0.206)
    if code == "06":
        return BOARD
    if code == "12":
        return (180, -82, 1.38, 0.60, 0.133)
    return (180, -64, 1.37, 0.60, 0.152)


def schedule(code, r, t, n):
    last = len(t["seconds"]) - 1
    if code == "08":
        a = np.searchsorted(t["seconds"], r["disturbance"]["time"] - 0.75)
        b = np.searchsorted(t["seconds"], r["disturbance"]["end"] + 0.54)
        ids = np.r_[
            np.linspace(a - 102, a, 17, endpoint=False),
            np.linspace(a, b, 40, endpoint=False),
            np.linspace(b, last, n - 77),
        ]
    elif code == "24":
        ids = np.r_[
            np.linspace(0, 2999, 52, endpoint=False),
            np.full(16, 2999),
            np.linspace(2999, last, n - 88),
        ]
    else:
        ids = np.linspace(0, last, n - 20)
    return np.r_[ids, np.full(20, last)].astype(int)


def frame(raw, ref, case, r, t, j, seq):
    img = Image.new("RGB", (W, H), BG)
    img.paste(raw, (0, 66))
    draw = ImageDraw.Draw(img)
    draw.rectangle((LEFT, 66, W, 66 + VH), fill="#102537")

    def label(x, y, s, sz=20, color=LIGHT, bold=True, anchor="lm"):
        draw.text((x, y), s, fill=color, font=font(sz, bold), anchor=anchor)

    tc = float(t["seconds"][j])
    phase = t["phase"][j]
    ended = j == len(t["seconds"]) - 1
    k = case.code
    isbutton = case.category == "buttons"
    lbl = f"{k}    {case.title}"
    label(25, 31, "A0912   /   DUAL ARM", 20, MINT)
    label(295, 31, lbl, 27)
    label(
        W - 26,
        32,
        f"MuJoCo    /    9.81 m/s²    /    {seq + 1:02}   of   {len(CUTS):02}",
        17,
        MUTED,
        True,
        "rm",
    )
    x = LEFT + 24
    label(x, 100, "목표 색상" if isbutton else "목표 배치", 20)
    img.paste(ref, (x, 130))
    draw.line((x, 367, W - 26, 367), fill="#30516a", width=1)
    arm = int(t["arm"][j])
    hand = "A팔" if arm == 0 else "B팔"
    caption = (
        PHASE[phase] if arm < 0 or phase == "poke" else hand + "   /   " + PHASE[phase]
    )
    if ended:
        caption = "검사 통과" if r["success"] else "검사 실패"
    label(x, 404, caption, 24, MINT if arm == 0 or ended else GOLD)
    if isbutton:
        count = np.count_nonzero(t["buttons"][j] == case.goal["bits"])
        a, b = "색상 일치", f"{count} / 24"
        c, d = "누른 횟수", str(sum(x["time"] <= tc for x in r["presses"])) + "회"
    else:
        q = t["qpos"][j][12:].reshape(-1, 7)
        wanted = np.array([world(case.goal[key]) for key in case.start])
        matches = sum(np.linalg.norm(q[:, :3] - wanted, axis=1) <= 0.008)
        a, b = "위치 일치", f"{matches} / {len(case.goal)}"
        c, d = "이송 완료", f"{sum(x['time'] <= tc for x in r['moves'])}회"
        if k == "08" and tc >= r["disturbance"]["end"]:
            c, d = "외력 이동", f"{r['disturbance']['shift_mm']:.1f} mm"
        if k == "24" and tc >= 120 - 1e-6:
            c, d = "120초 시점", f"{r['check_3000']['matched']} / 16"
    label(x, 469, a, 18, MUTED)
    label(W - 27, 469, b, 25, LIGHT, True, "rm")
    label(x, 526, c, 18, MUTED)
    label(W - 27, 526, d, 24, LIGHT, True, "rm")
    label(x, 582, "모의 시간", 18, MUTED)
    label(W - 27, 582, f"{tc:.2f} s", 23, LIGHT, True, "rm")
    draw.rectangle((0, 634, W, 639), fill="#294059")
    draw.rectangle((0, 634, round(W * tc / r["time_s"]), 639), fill=MINT)
    note = {
        "01": "두 팔이 중간 지점에서 큐브를 내려놓고 다시 집습니다.",
        "02": "네 색의 순서와 각 층이 아래 큐브에 닿는지 확인합니다.",
        "06": "4 mm 이상 눌리면 해당 칸과 상하좌우의 색이 바뀝니다.",
        "08": "탁자 위 10 mm 지점에 힘을 가한 후 파란 큐브를 다시 집습니다.",
        "12": "큐브 12개로 눈과 입을 만들고 각 색상의 위치를 확인합니다.",
        "16": "두 탑의 각 층과 양쪽 단독 큐브의 위치를 확인합니다.",
        "27": "위층 큐브가 아래 두 큐브에 모두 닿아야 통과합니다.",
        "24": "16개가 모두 자리를 바꿉니다. 3,000번째 제어 시점은 120초입니다.",
    }
    label(25, 677, note[k], 20)
    label(
        W - 25,
        677,
        "가속 편집    /    지구 중력 · 동작 계획기 사용",
        16,
        MUTED,
        False,
        "rm",
    )
    return img


def clip(job):
    seq, folder, preview = job
    code, duration = CUTS[seq]
    case = CASES[code]
    r, t = load(code)
    m = studio(case)
    d = mj.MjData(m)
    with mj.Renderer(m, width=W - LEFT - 48, height=214, max_geom=1400) as rend:
        ref = goal_picture(m, d, rend, case, t)
    out = folder / f"{seq:02}.mp4"
    schedule_ids = schedule(code, r, t, duration * FPS)
    with mj.Renderer(m, width=LEFT, height=VH, max_geom=1400) as rend:

        def draw(j, last=False):
            paint(m, t["buttons"][j])
            cam = (
                close(code)
                if last
                else WIDE
                if code == "01"
                else BOARD
                if code == "06"
                else DESK
            )
            if code == "08" and not last:
                cam = (167, -45, 1.13, 0.67, 0.17)
            raw = shot(m, d, rend, t["qpos"][j], cam)
            return frame(raw, ref, case, r, t, j, seq)

        if preview:
            draw(schedule_ids[len(schedule_ids) // 2]).save(
                folder / f"scene_{code}.png"
            )
            draw(schedule_ids[-1], True).save(folder / f"end_{code}.png")
            return code
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "15",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            old = -1
            for j in schedule_ids:
                if j != old:
                    img = draw(j, j == len(t["seconds"]) - 1)
                    if j == len(t["seconds"]) - 1:
                        img.save(folder / f"end_{code}.png")
                    old = j
                proc.stdin.write(img.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg error")
    return code


def build(folder, jobs, preview):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for result in pool.map(clip, [(i, folder, preview) for i in range(len(CUTS))]):
            print(result, flush=True)
    if not preview:
        parts = folder / "cuts.txt"
        parts.write_text("".join(f"file '{i:02}.mp4'\n" for i in range(len(CUTS))))
        RESULT.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(parts),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(RESULT / "transfer.mp4"),
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=RUN / "cuts")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    build(args.work, args.jobs, args.preview)
