"""Launch the OreSat model or verify it without a display."""
import argparse
from pathlib import Path
import time
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent

def load(name):
    model = mj.MjModel.from_xml_path(str(ROOT / (name+'.xml')))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data

def check(name):
    model, data = load(name)
    assert model.nv == 6 and model.nq == 7
    np.testing.assert_allclose(mj.mj_getTotalmass(model), 1 if name=='satellite' else .035)
    data.qvel[:3] = [.01, 0, 0]
    data.qvel[5] = .5
    mj.mj_step(model, data, nstep=5000)
    np.testing.assert_allclose(data.qpos[:3], [.05,0,0], atol=1e-7)
    np.testing.assert_allclose(data.qpos[3:], [np.cos(1.25),0,0,np.sin(1.25)],atol=1e-6)
    assert not data.warning.number.any()
    # Drop onto a temporary plane, leaving the floating scene unchanged.
    xml = (ROOT / (name+'.xml')).read_text().replace('file="','file="'+ROOT.as_posix()+'/')
    xml = xml.replace('<worldbody>', '<worldbody><geom type="plane" size="1 1 .01"/>')
    ground = mj.MjModel.from_xml_string(xml)
    ground.opt.gravity[2] = -9.81
    d = mj.MjData(ground)
    d.qpos[2] = .08
    mj.mj_step(ground,d,nstep=2000)
    expected = .05675 if name=='satellite' else .000823
    assert d.ncon >= 1 and not d.warning.number.any()
    assert abs(d.qpos[2]-expected)<.0005 and np.linalg.norm(d.qvel)<1e-4
    print(name, 'OK', mj.mj_getTotalmass(model), 'kg, contacts', d.ncon, 'height',d.qpos[2])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--spin',action='store_true')
    args=parser.parse_args()
    if args.check:
        for name in ('satellite','panel'):
            check(name)
        return
    import mujoco.viewer as viewer
    model,data=load('panel' if args.panel else 'satellite')
    if args.spin:
        data.qvel[5]=.45
    with viewer.launch_passive(model,data) as window:
        while window.is_running():
            start=time.monotonic()
            mj.mj_step(model,data,nstep=10)
            window.sync()
            time.sleep(max(0,10*model.opt.timestep-(time.monotonic()-start)))

if __name__=='__main__':
    main()
