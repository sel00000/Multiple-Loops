"""Render the measured 25 Hz trajectory in MuJoCo, independent of the controller."""

import argparse
import subprocess
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .cube_rebuild import ORDER, add, block
from .cube_video import BG, GOLD, GRAY, LABELS, MINT, WHITE, font
from .cube_video import PHASES as BASE_PHASES
from .earth_dual import make_scene
from .earth_task import RESULT, load_run
from .scene import VIS

PHASES = dict(
    BASE_PHASES,
    slide="레일 삽입",
    unbrace="지지 해제",
    park="대기 위치",
    upright="수직 복귀",
    land="받침대 상승",
    verify="지그 해제 후 검사",
)
FINISH = ("upright", "land", "verify")


def studio():
    root = make_scene()
    world = root.find("worldbody")
    for x in (0.16, 1.04):
        for y in (-0.92, 0.92):
            block(world, [x, y, -0.419], [0.04, 0.04, 0.345], ".37 .45 .52 1", **VIS)
    asset = root.find("asset")
    add(
        asset,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        rgb1=".40 .47 .52",
        rgb2=".44 .51 .56",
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
        world,
        "geom",
        type="plane",
        pos="0 0 -.765",
        size="0 0 .025",
        material="tiles",
        **VIS,
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.vis.global_.fovy = 32
    m.vis.quality.offsamples = 0
    m.light_castshadow[:] = False
    m.vis.headlight.ambient[:] = [0.43, 0.45, 0.51]
    m.vis.headlight.diffuse[:] = [0.4, 0.42, 0.45]
    m.light_diffuse[:] *= 0.58
    m.light_specular[:] *= 0.4
    m.vis.map.zfar = 14
    return m


def shot(m, d, r, q, cam):
    d.qpos[:] = q
    mj.mj_fwdPosition(m, d)
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    c.azimuth, c.elevation, c.distance, x, z = cam
    c.lookat[:] = [x, 0, z]
    r.update_scene(d, camera=c)
    return Image.fromarray(r.render())


W, H = 1440, 810
TOP, VH, LEFT = 74, 606, 904
RIGHT = W - LEFT - 4
WIDE = (179, -26, 2.68, 0.60, 0.40)
FINAL = (134, -24, 0.405, 0.60, 0.22)
TINT = (MINT, "#FFA064")
BADGE = "#122535"


def frames(trace, panels):
    if panels:
        for i in range(6, 10):
            ticks = np.flatnonzero((trace["part"] == i) & (trace["phase"] == "slide"))
            yield from range(ticks[0] - 20, ticks[-1] + 45)
    else:
        yield from range(0, len(trace["part"]) - 1, 4)
    yield len(trace["part"]) - 1


def frame(m, d, detail, wide, r, t, k, panels):
    i = int(t["part"][k])
    hand = i % 2
    phase = t["phase"][k]
    end = phase in FINISH
    q = t["qpos"][k]
    done = (
        sum(t["active"][k, m.equality("mount_" + p).id] for p in ORDER)
        if not end
        else 10
    )
    img = Image.new("RGB", (W, H), BG)
    if not panels:
        img.paste(shot(m, d, wide, q, WIDE), (0, TOP))
    cam = (120 if not hand else 240, -30, 0.46, 0.60, 0.23)
    if i >= 6:
        cam = (108 if not hand else 252, -30, 0.333 if panels else 0.56, 0.548, 0.256)
    if end:
        cam = FINAL if not panels else (134, -24, 0.36, 0.6, 0.22)
    img.paste(shot(m, d, detail, q, cam), (0 if panels else LEFT + 4, TOP))
    draw = ImageDraw.Draw(img)

    def label(x, y, s, size=20, color=WHITE, bold=False, anchor="lm"):
        draw.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    def tag(x, y, s, color):
        width = draw.textlength(s, font=font(19, True))
        draw.rounded_rectangle((x, y, x + width + 32, y + 40), radius=6, fill=BADGE)
        label(x + 16, y + 19, s, 19, color, True)

    label(30, 35, "ORESAT   /   1U", 22, MINT, True)
    title = "태양광 패널 네 면 삽입" if panels else "A0912 양팔 정밀 조립"
    label(244, 34, title, 29, WHITE, True)
    label(
        W - 30,
        35,
        "MuJoCo     /     지구 중력  9.81 m/s²     /     행동복제     /     "
        + ("실시간" if panels else "4배속"),
        20,
        GRAY,
        True,
        "rm",
    )
    if not end:
        if panels:
            tag(26, TOP + 22, f"패널   {i - 5} / 4     {LABELS[i][-2:]}", TINT[hand])
        else:
            tag(
                22,
                TOP + 21,
                "A     " + ("부품 이송" if not hand else "지그 지지"),
                TINT[0],
            )
            tag(
                LEFT - 170,
                TOP + 21,
                "B     " + ("부품 이송" if hand else "지그 지지"),
                TINT[1],
            )
            tag(LEFT + 26, TOP + 21, "조립면 확대", WHITE)
    else:
        tag(22, TOP + 21, "장착 완료    10 / 10", MINT)
    y = TOP + VH
    for j in range(4 if panels else 10):
        n = j + 6 if panels else j
        c = MINT if n < done else GOLD if n == i else "#254359"
        width = W // (4 if panels else 10)
        draw.rectangle((j * width, y + 1, (j + 1) * width - 4, y + 6), fill=c)
    if end:
        label(
            30,
            y + 44,
            "조립 완료" if phase == "verify" else "조립체 인계",
            30,
            MINT,
            True,
        )
        label(30, y + 92, PHASES[phase], 22)
        if phase == "verify":
            idx = 26 - (len(t["part"]) - k)
            label(575, y + 40, "받침대 하중", 20, GRAY)
            label(575, y + 86, f"{r['loads_n'][idx]:.2f} N", 29, WHITE, True)
            label(927, y + 40, "현재 최대 상대 오차", 20, GRAY)
            label(
                927,
                y + 86,
                "{:.3f} mm    /    {:.3f}°".format(*tuple(r["retention"][idx])),
                27,
                WHITE,
                True,
            )
        else:
            label(595, y + 67, "양팔 후퇴    /    지그에서 받침대로", 25, WHITE, True)
    else:
        label(30, y + 44, f"{i + 1:02}    {LABELS[i]}", 28, WHITE, True)
        label(30, y + 91, PHASES[phase], 23, TINT[hand], True)
        label(427, y + 40, "이송    /    지지", 19, GRAY)
        label(
            427, y + 86, "B    /    A" if hand else "A    /    B", 26, TINT[hand], True
        )
        label(675, y + 40, "지지력", 19, GRAY)
        label(675, y + 86, f"{t['support'][k]:.2f} N", 26, TINT[1 - hand], True)
        if i >= 6 and (panels or phase in ("slide", "fit", "withdraw")):
            part = r["parts"][i]
            if phase in ("withdraw", "unbrace", "park"):
                title, value = "끝단 접촉력", f"{part['end_stop_n']:.2f} N"
            else:
                start = np.flatnonzero((t["part"] == i) & (t["phase"] == "slide"))[0]
                travel = part["slide_m"][max(0, k - start)][0] - part["slide_m"][0][0]
                title, value = "레일 축 이동", f"{1000 * travel:.2f} mm"
        else:
            title, value = "장착 완료", f"{done:02}  /  10"
        label(940, y + 40, title, 19, GRAY)
        label(940, y + 86, value, 26, GOLD, True)
    label(W - 31, y + 40, "모의 시간", 19, GRAY, False, "rm")
    label(W - 31, y + 86, f"{t['time'][k]:.2f} s", 24, WHITE, True, "rm")
    return img


def build(panels, check=False):
    report, t = load_run()
    model = studio()
    model.vis.quality.offsamples = 2
    d = mj.MjData(model)
    name = "panels" if panels else "assembly"
    seq = list(frames(t, panels))
    with (
        mj.Renderer(model, height=VH, width=LEFT, max_geom=2000) as a,
        mj.Renderer(model, height=VH, width=W if panels else RIGHT, max_geom=2000) as b,
    ):

        def draw(k):
            return frame(model, d, b, a, report, t, k, panels)

        middle = np.flatnonzero(t["phase"] == "slide")[26]
        draw(middle).save(RESULT / ("panel.png" if panels else "arms.png"))
        if not panels:
            draw(seq[-1]).save(RESULT / "finished.png")
        if check:
            return
        file = RESULT / (name + ".mp4")
        cmd = [
            "ffmpeg",
            "-hide_banner",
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
            "2",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(file),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for j, k in enumerate(seq):
                if j % 100 == 0:
                    print(name, j, "/", len(seq), flush=True)
                img = draw(k)
                proc.stdin.write(img.tobytes() * (48 if j == len(seq) - 1 else 1))
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("video encoding failed")
        print(name, "frames", len(seq) + 47)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    build(args.panels, args.check)
