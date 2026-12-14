"""Render recorded simulation steps with Korean captions. Run from the project root."""

import os
from copy import copy
from functools import lru_cache
from pathlib import Path
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory

for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS"):
    os.environ[env] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from assembly.autonomous import run
from assembly.fit_env import PERIOD, STEPS
from assembly.scene import DT, ROOT

OUTPUT = ROOT / "results/autonomy/A0912-autonomous.mp4"
FONT = Path(os.getenv("KOREAN_FONT", Path.home() / ".local/share/fonts/win-ko/malgunbd.ttf"))
FPS, W, H, TOP, VIEW = 20, 1280, 720, 108, 506
CLIPS = (
    (
        "위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘",
        0,
        ("위성 본체", "태양광 패널", "커넥터"),
    ),
    ("센서를 소켓에 끼워 줘", 0, ("비대칭 센서",)),
    ("양팔로 블록 두 개를 소켓에 동시에 끼워 줘", 62000, ("양팔 동시 삽입",)),
)
TICKS = 107  # One 89-tick motor command and the 18-tick observation return.
INK, WHITE, PALE, MINT = "#0C1927", "#F5F8FD", "#B6C8DC", "#74E6C7"


@lru_cache
def font(size):
    return ImageFont.truetype(str(FONT), size)


class Capture:
    """Only the display model has a cinematic camera and lighting. Read live poses in the hook."""

    def __init__(self, pair):
        self.pair = pair
        self.renderer = None
        self.tick = 0

    def start(self, rig):
        m = copy(rig.model)
        m.vis.global_.offwidth, m.vis.global_.offheight = W, VIEW
        m.vis.global_.fovy = 34
        m.vis.map.zfar = 20
        m.vis.quality.offsamples = 4
        m.vis.headlight.ambient[:] = [0.42, 0.45, 0.51]
        m.vis.headlight.diffuse[:] = [0.42, 0.42, 0.42]
        m.light_castshadow[:] = False
        m.light_diffuse[:] *= 0.70
        m.light_specular[:] *= 0.40
        self.renderer = mj.Renderer(m, VIEW, W)
        self.camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(m, self.camera)
        self.opt = mj.MjvOption()
        self.opt.sitegroup[:] = 0

    def view(self, rig):
        if self.pair:
            if self.tick < 95 or self.tick >= 367:
                return (173, -21, 3.00, 0.42, 0, 0.445)
            return (167, -39, 1.05, 0.59, 0, 0.167)
        t = self.tick % TICKS
        if t < 11 or t >= 82:
            return (137, -25, 2.02, 0.42, 0, 0.31)
        x, y, z = rig.tcp
        return (158, -35, 0.68, x, 0.58 * y, 0.45 * z + 0.094)

    def render(self, rig, final=False):
        if self.renderer is None:
            self.start(rig)
        cam = self.camera
        shot = self.view(rig)
        if final:
            shot = (
                (180, -59, 0.72, 0.71, 0, 0.112)
                if self.pair
                else (-90, -48, 0.58, 0.60, 0.145, 0.17)
            )
        cam.azimuth, cam.elevation, cam.distance, *xyz = shot
        cam.lookat[:] = xyz
        self.renderer.update_scene(rig.data, camera=cam, scene_option=self.opt)
        # A display-only background behind the workbench, never in the policy view.
        scene = self.renderer.scene
        gl = scene.camera[0]
        normal = -gl.forward
        rotation = np.stack([np.cross(gl.up, normal), gl.up, normal], axis=1)
        back = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            back,
            mj.mjtGeom.mjGEOM_BOX,
            np.array([8.0, 4.0, 0.01]),
            gl.pos + 6.0 * gl.forward,
            rotation.ravel(),
            np.array([0.24, 0.34, 0.42, 1.0]),
        )
        back.specular = 0
        scene.ngeom += 1
        return Image.fromarray(self.renderer.render())

    def close(self):
        if self.renderer:
            self.renderer.close()


def commentary(clip, tick):
    if clip == 2:
        return next(
            text
            for end, text in [
                (149, "머리 높이의 RGB 카메라로 두 블록과 소켓을 찾습니다."),
                (277, "두 팔이 블록을 함께 들어 각 소켓으로 옮깁니다."),
                (367, "블록을 끼운 뒤 두 그리퍼를 엽니다."),
                (STEPS, "양팔이 물러난 뒤에도 두 블록이 안착해 있는지 확인합니다."),
            ]
            if tick < end
        )
    if clip == 1:
        return (
            "손잡이와 센서 몸체의 중심 차이를 RGB-D로 측정합니다."
            if tick < 38
            else "중심 차이만큼 삽입 위치를 보정합니다."
        )
    return (
        "상위 모델이 지시를 세 단계로 나누고 카메라로 부품을 찾습니다.",
        "하위 모델이 관측한 위치에 맞춰 이동 경로와 그립 동작을 정합니다.",
        "커넥터를 끼운 뒤 앞서 조립한 두 부품도 다시 확인합니다.",
    )[tick // TICKS]


def caption(image, clip, tick, summary=None):
    prompt, _, labels = CLIPS[clip]
    pair = clip == 2
    step = 0 if pair else tick // TICKS
    n = STEPS if pair else TICKS * len(labels)
    canvas = Image.new("RGB", (W, H), INK)
    canvas.paste(image, (0, TOP))
    d = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color=WHITE, anchor="lm"):
        d.text((x, y), text, fill=color, font=font(size), anchor=anchor)

    label(34, 29, f"0{clip + 1}   /   03", 18, MINT)
    label(159, 29, ("연속 조립", "편심 보정", "양팔 협동")[clip], 18, MINT)
    label(
        W - 34,
        29,
        f"DOOSAN A0912     /     MuJoCo {mj.__version__} 시뮬레이션     /     AprilTag 미사용",
        18,
        PALE,
        "rm",
    )
    label(32, 71, f"“{prompt}”", 32)
    d.rectangle((0, TOP + VIEW, W, TOP + VIEW + 4), fill="#293D52")
    d.rectangle((0, TOP + VIEW, round(W * (tick + 1) / n), TOP + VIEW + 4), fill=MINT)
    if summary:
        title, subtitle = summary
    else:
        title = f"{step + 1}단계   {labels[step]}" if len(labels) > 1 else labels[step]
        subtitle = commentary(clip, tick)
    label(34, 649, title, 26, MINT)
    label(34, 688, subtitle, 22)
    label(W - 34, 649, "최종 판정" if summary else "2배속", 19, PALE, "rm")
    label(W - 34, 687, f"{(tick + 1) * (PERIOD if pair else DT):05.2f} s", 26, WHITE, "rm")
    return canvas


def result(clip, report):
    scores = report["scores"]
    if clip == 0:
        names = zip(CLIPS[0][2], report["plan"], strict=True)
        return "세 부품 모두 안착", "최종 수평 오차      " + "     /     ".join(
            f"{label}   {scores[key]['xy_mm']:.2f} mm" for label, key in names
        )
    if clip == 1:
        event = next(e for e in report["events"] if e["type"] == "execute")
        dx = event["motor"]["correction_mm"][0]
        return "센서 삽입 성공", (
            f"X축 보정량   {dx:+.2f} mm     /     "
            f"최종 수평 오차   {scores['sensor_insert']['xy_mm']:.2f} mm"
        )
    s = scores["pair"]
    return "두 블록 모두 안착", (
        f"최소 삽입 깊이   {s['min_depth_mm']:.2f} mm     /     "
        f"최대 수평 오차   {s['max_xy_mm']:.2f} mm"
    )


def shoot(clip, stream):
    prompt, index, labels = CLIPS[clip]
    pair = clip == 2
    camera = Capture(pair)
    count = STEPS if pair else TICKS * len(labels)
    frames = round(count * (PERIOD if pair else DT) * FPS / 2)
    keep = set(np.linspace(0, count - 1, frames).round().astype(int))
    last = None

    def hook(rig):
        nonlocal last
        tick = camera.tick
        if tick in keep:
            last = camera.render(rig)
            raw = caption(last, clip, tick).tobytes()
            stream.write(raw)
            if tick == count - 1:
                last = camera.render(rig, final=True)
        camera.tick += 1

    try:
        report = run(prompt, index=index, hook=hook)
    finally:
        camera.close()
    if not report["success"] or camera.tick != count or last is None:
        raise RuntimeError(f"unexpected run {prompt} {report['reason']} at step {camera.tick}")
    summary = result(clip, report)
    print(prompt, *summary, flush=True)
    freeze = caption(last, clip, count - 1, summary).tobytes()
    for _ in range(3 * FPS):
        stream.write(freeze)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as folder:
        movie = Path(folder) / OUTPUT.name
        args = [
            "ffmpeg",
            "-v",
            "error",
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
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-maxrate",
            "3100k",
            "-bufsize",
            "3500k",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with Popen(args, stdin=PIPE) as encoder:
            for j in range(len(CLIPS)):
                shoot(j, encoder.stdin)
        if encoder.returncode or movie.stat().st_size >= 18_000_000:
            raise RuntimeError("MP4 encoding failed or exceeded size limit")
        movie.replace(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
