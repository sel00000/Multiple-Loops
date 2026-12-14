"""Replay Multiple Loops in MuJoCo and render the poses observed during each verified run."""

import argparse
import hashlib
import json
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from assembly.mission import held_out
from assembly.scene import ROOT
from assembly.transfer_cases import CASES
from scripts.assemble import execute


class Capture:
    """Record poses and button colours without changing the controller or physics."""

    def __init__(self):
        self.model = None
        self.frames = []

    def __call__(self, rig):
        if self.model is None:
            self.model = copy(rig.model)
        colors = None
        if hasattr(rig, "keys") and len(rig.keys):
            colors = (list(rig.keys), rig.model.geom_rgba[list(rig.keys)].copy())
        self.frames.append((rig.data.qpos.copy(), colors, float(rig.data.time)))

    def render(self, case, output):
        m = self.model
        width, height = 640, 384
        m.vis.global_.offwidth, m.vis.global_.offheight = width, height
        m.vis.global_.fovy = 32
        m.vis.quality.offsamples = 2
        m.vis.map.zfar = 20
        m.vis.headlight.ambient[:] = [0.43, 0.45, 0.48]
        m.vis.headlight.diffuse[:] = [0.40, 0.42, 0.44]
        m.light_castshadow[:] = False
        m.light_diffuse[:] *= 0.64
        m.light_specular[:] *= 0.3
        d, opt, cam = mj.MjData(m), mj.MjvOption(), mj.MjvCamera()
        mj.mjv_defaultFreeCamera(m, cam)
        opt.sitegroup[:] = 0
        cam.azimuth, cam.elevation, cam.distance = 180, -58, 1.48
        cam.lookat[:] = [0.60, 0, 0.18]
        if case.category == "stack":
            cam.azimuth, cam.elevation, cam.distance = 163, -33, 1.53
            cam.lookat[2] = 0.22
        if case.category == "buttons":
            cam.elevation, cam.distance = -68, 1.12
            cam.lookat[2] = 0.145
        times = np.array([frame[2] for frame in self.frames])
        if len(times) < 2 or np.any(np.diff(times) < 0):
            raise ValueError("incomplete capture")
        indices = np.searchsorted(times, np.linspace(times[0], times[-1], 109))
        images = []
        with mj.Renderer(m, height, width, max_geom=1600) as renderer:
            for idx in indices:
                qpos, colors, _ = self.frames[idx]
                d.qpos[:] = qpos
                if colors:
                    m.geom_rgba[colors[0]] = colors[1]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera=cam, scene_option=opt)
                images.append(Image.fromarray(renderer.render()))
        images[0].save(output / "start.jpg", quality=91)
        images[-1].save(output / "end.jpg", quality=91)
        images[0].save(output / "run.webp", save_all=True, append_images=images[1:],
                       quality=74, method=3, loop=0, duration=[600] + [70] * 107 + [1400])
        return [round(float(t), 3) for t in times[indices]]


def replay(code, seed, folder):
    capture = Capture()
    prompt = held_out()["case:" + code]
    report = execute(prompt, index=seed, hook=capture)
    result = report["scores"]["case:" + code]
    # The old log is only read after the new run has returned.
    previous = json.loads((ROOT / "results/autonomy/friction.json").read_bytes())
    expected, = (r for r in previous["rows"] if r["code"] == code and r["index"] == seed)
    if result != expected or result["welds"] != 0 or report["success"] != expected["success"]:
        raise RuntimeError(f"replay differs from archived trial {code} / {seed}")
    dest = folder / code
    dest.mkdir(parents=True, exist_ok=True)
    times = capture.render(CASES[code], dest)
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(dest.iterdir()) if f.suffix in {".webp", ".jpg"}}
    record = dict(result=result, frame_times_s=times, sha256=hashes)
    (dest / "trial.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(code, result["reason"], result["seconds"], len(capture.frames), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=39205)
    p.add_argument("--out", type=Path, default=ROOT / "docs/tasks")
    p.add_argument("codes", nargs="*")
    a = p.parse_args()
    for key in a.codes or CASES:
        replay(key, a.seed, a.out)
