"""Measured-pose rendering and standalone MJCF export for the V-shoulder workstation."""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .cube_rebuild import add, block
from .earth_learning import read, require
from .earth_video import shot
from .episodes import digest
from .scene import ROOT, VIS, vec
from .transfer_cases import CASES
from .transfer_video import paint
from .vision_bench import OUT, RUN, key
from .vision_grip import PINCH
from .vision_rig import Bench, make_bench


def case_for(code):
    return PINCH if code == "G" else CASES[code]


FRONT = (180, -12, 2.88, 0.389, 0.535)
THREE = (168, -17, 2.90, 0.389, 0.532)
DESK = (171, -43, 1.64, 0.60, 0.195)
DETAIL = (166, -29, 1.24, 0.60, 0.212)
BOARD = (180, -60, 1.24, 0.60, 0.155)
TOP = (180, -82, 1.25, 0.60, 0.139)


def load(code, seed=0, mode="nominal", base=RUN / "bench"):
    if code == "G":
        r = read(OUT / "grip.json")
        path = RUN / "grip.npz"
    else:
        p = base / (key(code, seed, mode) + ".json")
        r = read(p)
        path = p.with_suffix(".npz")
    require(r["trace"] == digest(path), "changed trace")
    with np.load(path, allow_pickle=False) as f:
        trace = {k: f[k] for k in f.files}
    return r, trace


def scene(case, samples=2, *, root=None):
    if root is None:
        root = make_bench(case)
    w = root.find("worldbody")
    asset = root.find("asset")
    add(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".12 .18 .28",
        rgb2=".48 .56 .65",
        width="512",
        height="3072",
    )
    add(
        w,
        "geom",
        type="plane",
        size="0 0 .02",
        pos="0 0 -.80",
        rgba=".32 .38 .46 1",
        **VIS,
    )
    block(w, [-3.4, 0, 1.75], [0.025, 12, 3.5], ".28 .345 .42 1", **VIS)
    block(w, [0.46, 0, -0.076], [0.617, 0.686, 0.006], ".26 .32 .41 1", **VIS)
    block(w, [0.46, 0, -0.099], [0.603, 0.67, 0.017], ".085 .12 .165 1", **VIS)
    for x in [-0.070, 0.982]:
        for y in [-0.58, 0.58]:
            block(w, [x, y, -0.435], [0.037, 0.037, 0.36], ".29 .345 .40 1", **VIS)
    # Two side lamps and a soft frontal fill; the sensor pass uses its own calibration.
    for lamp in list(w.findall("light")):
        w.remove(lamp)
    for p, d, col, shadow in [
        ("1.3 -1.4 2.8", "-.55 .44 -1", ".454 .45 .44", "true"),
        ("-.7 .6 1.8", ".5 -.5 -1", ".36 .40 .45", "false"),
    ]:
        add(
            w,
            "light",
            type="directional",
            pos=p,
            dir=d,
            diffuse=col,
            specular=".13 .13 .14",
            castshadow=shadow,
        )
    root.find("visual/headlight").attrib.update(
        ambient=".36 .37 .385", diffuse=".30 .30 .30", specular=".105 .105 .105"
    )
    root.find("visual/global").attrib.update(fovy="32", azimuth="180", elevation="-12")
    root.find("visual/quality").attrib.update(
        offsamples=str(samples), shadowsize="2048"
    )
    root.find("visual/map").attrib.update(zfar="14", fogstart="20", fogend="26")
    stat = root.find("statistic")
    if stat is None:
        stat = add(root, "statistic")
    stat.attrib.update(center=".389 0 .535", extent="1.95")
    return root


def model(code, samples=2):
    return mj.MjModel.from_xml_string(
        ET.tostring(scene(case_for(code), samples), encoding="unicode")
    )


def render(m, d, renderer, t, i, cam):
    if "buttons" in t:
        paint(m, t["buttons"][i])
    return shot(m, d, renderer, t["qpos"][i], cam)


def export(path, code="G"):
    """Export the same physical arm trees and a home key for MuJoCo's native viewer."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    s = Bench(case_for(code))
    root = scene(case_for(code))
    from .fit_camera import FOVY, HEAD, RIGHT, UP

    add(
        root.find("worldbody/body[@name='rig']"),
        "camera",
        name="head_rgb",
        pos=vec(HEAD),
        xyaxes=vec(np.r_[RIGHT, UP]),
        fovy=str(FOVY),
    )
    root.find("compiler").set(
        "meshdir", Path(os.path.relpath(ROOT / "models", path.parent)).as_posix()
    )
    add(
        add(root, "keyframe"),
        "key",
        name="ready",
        qpos=vec(s.data.qpos),
        ctrl=vec(s.data.ctrl),
    )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8")
    m = mj.MjModel.from_xml_path(str(path.resolve()))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    require(m.nu == 14 and np.max(np.abs(d.xpos - s.data.xpos)) < 1e-8, "MJCF differs")


def stills():
    export(ROOT / "models/a0912_v.xml")
    for code in ("G", "27", "24"):
        _r, t = load(code)
        m = model(code, 4)
        d = mj.MjData(m)
        with mj.Renderer(m, 792, 1408, max_geom=2000) as rend:
            if code == "G":
                ids = np.flatnonzero(t["phase"] == "carry")
                j = ids[len(ids) // 2]
                render(m, d, rend, t, j, FRONT).save(OUT / "robot.png")
                render(m, d, rend, t, j, (171, -12, 0.745, 0.598, 0.31)).save(
                    OUT / "grippers.png"
                )
                render(m, d, rend, t, j, (180, -7, 1.47, 0.073, 0.763)).save(
                    OUT / "mount.png"
                )
            elif code == "27":
                render(m, d, rend, t, -1, FRONT).save(OUT / "pyramid.png")
                ids = np.flatnonzero(
                    np.all(t["loads"] != "", axis=1) & (t["phase"] == "carry")
                )
                render(m, d, rend, t, ids[len(ids) // 2], THREE).save(OUT / "dual.png")
            else:
                ids = np.flatnonzero(
                    np.all(t["loads"] != "", axis=1) & (t["phase"] == "carry")
                )
                render(m, d, rend, t, ids[len(ids) // 3], FRONT).save(
                    OUT / "transfer.png"
                )


if __name__ == "__main__":
    stills()
