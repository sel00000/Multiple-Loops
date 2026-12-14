"""Render the two measured demonstrations. Cameras used here never feed the controllers."""

import argparse
import os
import subprocess
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .control import Arm
from .episodes import Score, digest, write_json
from .fit_env import InsertionBench, xml
from .scene import ROOT, compose, vec
from .sensors import Camera
from .vision_grip import PINCH
from .vision_studio import scene

OUT = ROOT / "results/campaign"
FG, MINT, DIM = "#f6f8fc", "#7ce7ce", "#a4bad0"


def table_scene():
    root = compose("panel_mount")
    asset, world = root.find("asset"), root.find("worldbody")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".10 .17 .25",
        rgb2=".44 .53 .64",
        width="512",
        height="3072",
    )
    # High-contrast display materials. The sensor and collision models are unchanged.
    asset.find("material[@name='blue']").set("rgba", ".77 .82 .88 1")
    asset.find("material[@name='metal']").set("rgba", ".27 .34 .42 1")
    world.remove(world.find("light"))
    for pos, direction, color, shadow in [
        ("1 -1 2.1", "-.4 .48 -1", ".5 .49 .47", "true"),
        ("-.4 .6 1.8", ".5 -.45 -1", ".36 .40 .45", "false"),
    ]:
        ET.SubElement(
            world,
            "light",
            type="directional",
            pos=pos,
            dir=direction,
            diffuse=color,
            specular=".14 .14 .15",
            castshadow=shadow,
        )
    ET.SubElement(
        root.find("visual"),
        "headlight",
        ambient=".36 .37 .39",
        diffuse=".26 .26 .26",
        specular=".1 .1 .1",
    )
    return root


def export(root, bench, path):
    """A standalone MJCF with a physical initial pose, including both fixture transforms."""
    root.find("compiler").set("meshdir", os.path.relpath(ROOT / "models", path.parent))
    for i, p in enumerate(bench.data.mocap_pos):
        model = bench.model
        name = model.body(int(np.flatnonzero(model.body_mocapid == i)[0])).name
        root.find(f".//body[@name='{name}']").set("pos", vec(p))
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keyframe,
        "key",
        name="ready",
        qpos=vec(bench.data.qpos),
        ctrl=vec(bench.data.ctrl),
        qvel=vec(bench.data.qvel),
    )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8")
    m = mj.MjModel.from_xml_path(str(path.resolve()))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.xpos, bench.data.xpos, atol=2e-7)
    if m.nu != bench.model.nu or m.neq != bench.model.neq:
        raise ValueError("mechanism mismatch")


def record_table(folder, index, tagged=False):
    from .policies import load_policy

    args = SimpleNamespace(policy="guided", root=folder, gravity="earth", checkpoint=None)
    arm = Arm("panel_mount")
    arm.reset("test", index)
    export(compose(arm.name), arm, ROOT / "models/a0912_table_panel.xml")
    guide = load_policy(args, arm.name)
    tags = {}
    if tagged:
        from .apriltag import acquire, check

        obs, *_ = acquire(arm)
        check(obs, False)
        tags["apriltag"] = obs
    score, sensor = Score(arm), Camera(arm)
    frames, actions = [], []
    try:
        guide.reset(sensor.calibration | tags, index)
        for tick in range(guide.info["steps"]):
            obs = sensor.read(tick * 0.1)
            _, action = guide.command(arm, obs)
            actions.append(action)
            arm.set_command(action)
            # Record actual substeps at 30 fps. Keep solver warm starts unchanged.
            for n in (67, 66, 67):
                mj.mj_step(arm.model, arm.data, nstep=n)
                frames.append(arm.data.qpos.copy())
            mj.mj_forward(arm.model, arm.data)
            score.update(arm)
    finally:
        sensor.close()
    report = {
        "task": arm.name,
        "split": "test",
        "index": index,
        "policy": "guided",
        "provenance": guide.provenance,
        **tags,
        "outcome": score.result(),
    }
    return arm, table_scene(), np.array(frames), np.array(actions), report


def record_pair(folder, index, tagged=False):
    from .fit_eval import commands
    from .fit_rollout import execute

    b = InsertionBench(index, coupler_margin=0.0005)
    export(xml(0.0005), b, ROOT / "models/a0912_v_insert.xml")
    path = folder / "pair.npz"
    actions, info = commands(b, "bc", checkpoint=path, apriltag=tagged)
    result, trace = execute(b, actions)
    report = {
        "task": "dual_insert",
        "split": "test",
        "index": index,
        "policy": "bc",
        "checkpoint_sha256": digest(path),
        "outcome": result,
        "coupler_margin_rad": 0.0005,
        **(info if tagged else {}),
    }
    return (
        b,
        scene(PINCH, root=xml(0.0005)),
        np.vstack([trace["qpos"][1:], trace["end_qpos"]]),
        actions,
        report,
    )


@lru_cache
def font(size, bold):
    base = Path(os.environ.get("CUBE_FONTS", Path.home() / ".local/share/fonts/win-ko"))
    for f in (base, Path("/mnt/c/Windows/Fonts"), Path("C:/Windows/Fonts")):
        path = f / ("malgunbd.ttf" if bold else "malgun.ttf")
        if path.exists():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError("set CUBE_FONTS to a directory with malgun.ttf and malgunbd.ttf")


def canvas(main, close, pair, i, fps, length, lift, error, index, tagged=False):
    image = Image.new("RGB", (1280, 720), "#0b1928")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=19, color=FG, bold=False, side="lm"):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor=side)

    title = "V자 양팔  /  사각 부품 동시 삽입" if pair else "테이블 단팔  /  위성 태양광 패널 장착"
    label(26, 37, "A0912", 27, MINT, True)
    label(151, 37, title, 26, FG, True)
    label(1254, 38, f"MuJoCo {mj.__version__}     /     평가 배치 {index}", 18, DIM, side="rm")
    image.paste(main, (24, 80))
    image.paste(close, (862, 80))
    label(
        865,
        433,
        "높이는 낮은 쪽, 오차는 큰 쪽을 표시" if pair else "측정 기준은 패널의 시작 높이입니다",
        17,
        DIM,
    )
    draw.line((865, 466, 1254, 466), fill="#2d485b")
    for y, text, value in [(506, "들어 올린 높이", lift), (569, "목표까지 수평 오차", error)]:
        label(865, y, text, 19, FG, True)
        label(1253, y, f"{value:.2f} mm", 24, MINT if y == 506 else FG, True, "rm")
    label(
        25,
        657,
        ("AprilTag 36h11 + RGB-D    /    " + ("양팔 행동복제" if pair else "PocketDP3 + 궤적 보정"))
        if tagged
        else (
            "RGB 행동복제   ·   관절 12개 + 그리퍼 2개"
            if pair
            else "PocketDP3   ·   RGB-D 궤적 보정"
        ),
        21,
        FG,
        True,
    )
    label(862, 657, "실시간 재생", 18, DIM)
    label(1255, 657, f"{(i + 1) / fps:05.2f}  /  {length / fps:05.2f} s", 20, FG, True, "rm")
    draw.rectangle((25, 694, 1254, 698), fill="#243d51")
    draw.rectangle((25, 694, 25 + round(1229 * (i + 1) / length), 698), fill=MINT)
    return image


def render(bench, tree, poses, report, movie, preview):
    pair = report["task"] == "dual_insert"
    fps = 25 if pair else 30
    model = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    data = mj.MjData(model)
    data.mocap_pos[:] = bench.data.mocap_pos
    model.vis.global_.offwidth, model.vis.global_.offheight = 820, 540
    model.vis.global_.fovy = 32
    model.vis.quality.offsamples, model.vis.quality.shadowsize = 4, 1536
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[3:5] = 0
    wide = (174, -15, 2.9, (0.39, 0, 0.53)) if pair else (127, -22, 1.97, (0.36, 0, 0.37))
    detail = (172, -42, 1.39, (0.59, 0, 0.18)) if pair else (167, -39, 0.94, (0.60, 0, 0.18))

    def view(r, params):
        cam = mj.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance, cam.lookat[:] = params
        r.update_scene(data, camera=cam, scene_option=options)
        if "apriltag" in report:
            from .apriltag import PAIR, TABLE, draw_tags

            draw_tags(r.scene, data, PAIR if pair else TABLE)
        return Image.fromarray(r.render())

    poster = round(len(poses) * 0.49)
    with ExitStack() as stack:
        main = stack.enter_context(mj.Renderer(model, 540, 816))
        near = stack.enter_context(mj.Renderer(model, 320, 394))
        if not preview:
            proc = stack.enter_context(
                subprocess.Popen(
                    [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "1280x720",
                        "-r",
                        str(fps),
                        "-i",
                        "-",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "3",
                        "-crf",
                        "17",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(movie),
                    ],
                    stdin=subprocess.PIPE,
                )
            )
        for i in [0, poster, len(poses) - 1] if preview else range(len(poses)):
            data.qpos[:] = poses[i]
            mj.mj_forward(model, data)
            if pair:
                xyz = data.xpos[bench.part_ids]
                lift = (xyz[:, 2] - bench.start[:, 2]).min()
                error = np.linalg.norm(xyz[:, :2] - bench.layout[2:], axis=1).max()
            else:
                delta = data.body("payload").xpos - bench.goal
                lift, error = delta[2], np.linalg.norm(delta[:2])
            frame = canvas(
                view(main, wide),
                view(near, detail),
                pair,
                i,
                fps,
                len(poses),
                max(0, lift * 1000),
                error * 1000,
                report["index"],
                "apriltag" in report,
            )
            if i == poster:
                frame.save(movie.with_suffix(".png"))
            if preview:
                frame.save(movie.with_name(f"{movie.stem}_{i}.png"))
            else:
                proc.stdin.write(frame.tobytes())
        if not preview:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rig", choices=("table", "pair"))
    p.add_argument("--root", type=Path, default=Path("runs/table"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--apriltag", action="store_true")
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    item = (
        record_table(args.root, 0, args.apriltag)
        if args.rig == "table"
        else record_pair(args.out, 62000, args.apriltag)
    )
    bench, tree, poses, actions, report = item
    print(report["outcome"])
    if not report["outcome"]["success"]:
        raise RuntimeError("demonstration failed")
    data = args.out / (args.rig + ("_tagged.npz" if args.apriltag else "_motion.npz"))
    np.savez_compressed(data, qpos=poses, actions=actions, mocap_pos=bench.data.mocap_pos)
    write_json(
        data.with_suffix(".json"), {**report, "sha256": digest(data), "mujoco": mj.__version__}
    )
    render(bench, tree, poses, report, data.with_suffix(".mp4"), args.preview)
