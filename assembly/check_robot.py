"""Independent geometry, contact and motion checks for the assembled A0912 in MuJoCo."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .control import Arm, expert
from .episodes import Score, digest, write_json
from .robot_model import ARM, HAND, MODELS, ROBOT_URDF
from .scene import ROBOT_XML, TASKS


def require(ok, label):
    if not ok:
        raise ValueError(label)


def kinematics():
    """Compare imported URDF and MJCF, including both offset follower pivots, across 25 poses."""
    tree = mj.MjModel.from_xml_path(str(ROBOT_URDF))
    model = mj.MjModel.from_xml_path(str(ROBOT_XML))
    u, d = mj.MjData(tree), mj.MjData(model)
    require(tree.njnt == model.njnt == 14 and model.nu == 7, "wrong DOF/actuator count")
    require((model.neq, model.ntendon, model.nexclude) == (3, 1, 6), "missing gripper constraints")
    rng = np.random.default_rng(912)
    max_error = 0.0
    for pose in range(25):
        d.qpos[:6] = rng.uniform(*model.jnt_range[:6].T) if pose else np.zeros(6)
        closure = pose / 30
        d.qpos[6:] = np.tile([closure, 0, closure, -0.96 * closure], 2)
        for i in range(model.njnt):
            u.joint(model.joint(i).name).qpos[:] = d.joint(model.joint(i).name).qpos
        mj.mj_forward(tree, u)
        mj.mj_forward(model, d)
        diff = np.linalg.norm(u.xpos[1:7] - d.xpos[1:7], axis=1)
        pad_ids = np.flatnonzero(tree.geom_type == mj.mjtGeom.mjGEOM_BOX)
        require(len(pad_ids) == 4, "expected four pad faces")
        pads = [d.geom(f"{s}_pad{k}").xpos for s in ("right", "left") for k in (1, 2)]
        pad_diff = np.linalg.norm(u.geom_xpos[pad_ids] - pads, axis=1)
        max_error = max(max_error, *diff, *pad_diff)
        flange = d.body("link_6")
        R = flange.xmat.reshape(3, 3)
        np.testing.assert_allclose(
            R.T @ (d.body("base_mount").xpos - flange.xpos), [0, 0, 0.007], atol=1e-9
        )
        np.testing.assert_allclose(
            R.T @ (d.site("pinch").xpos - flange.xpos), [0, 0, 0.1558], atol=1e-9
        )
        np.testing.assert_allclose(
            R.T @ d.site("pinch").xmat.reshape(3, 3),
            Rotation.from_euler("z", -90, degrees=True).as_matrix(),
            atol=1e-9,
        )
    require(max_error < 1e-5, f"URDF and MJCF disagree by {max_error} m")
    d.qpos[:] = 0
    d.qpos[1] = np.pi / 2
    mj.mj_forward(model, d)
    reach = 1000 * np.linalg.norm(d.body("link_6").xpos - d.body("link_2").xpos)
    require(abs(reach - 1200) < 0.1, "unexpected shoulder to flange span")
    return {
        "extended_shoulder_to_flange_mm": reach,
        "poses": 25,
        "max_link_or_pad_error_mm": max_error * 1000,
        "mount_mm": 7,
        "tcp_offset_mm": [0, 0, 155.8],
        "tcp_yaw_deg": -90,
        "simulated_tool_mass_kg": float(model.body_subtreemass[model.body("base_mount").id]),
    }


def joint_limits(arm):
    m, d = arm.model, arm.data
    spec = ET.parse(ARM)
    rows = []
    for i in range(6):
        name = f"joint_{i + 1}"
        joint, actuator = m.joint(name), m.actuator(name)
        limit = spec.find(f"joint[@name='{name}']/limit")
        bounds = [float(limit.get(k)) for k in ("lower", "upper")]
        effort = float(limit.get("effort"))
        require(joint.id == actuator.id == i and m.actuator_trnid[i, 0] == i, f"{name} mapping")
        require(m.jnt_limited[i] and m.actuator_ctrllimited[i] and m.jnt_actfrclimited[i], name)
        np.testing.assert_allclose(joint.range, bounds)
        np.testing.assert_allclose(actuator.ctrlrange, bounds)
        np.testing.assert_allclose(m.jnt_actfrcrange[i], [-effort, effort])
        for edge, sign in zip(bounds, [-1, 1], strict=True):
            # Test the software guard within 0.02 rad of the current angle, then the solver separately.
            mj.mj_resetData(m, d)
            d.qpos[:6] = arm.home
            d.qpos[i] = edge - sign * 0.01
            command = arm.state
            command[i] = edge + sign * 0.01
            try:
                arm.step(command)
            except ValueError as exc:
                require("out of range" in str(exc), str(exc))
            else:
                raise ValueError(f"{name} accepted invalid command")
            for outside in (False, True):
                d.qpos[i] = edge + sign * (0.01 if outside else -0.01)
                d.ctrl[:6] = d.qpos[:6]
                mj.mj_forward(m, d)
                ids = d.efc_id[d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT]
                require((i in ids) == outside, f"{name} limit not active at expected position")
        rows.append(
            {
                "name": name,
                "range_rad": bounds,
                "effort_Nm": effort,
                "velocity_rad_s": float(limit.get("velocity")),
                "lower_upper_guard_and_solver": True,
            }
        )
    return rows


def _gap_mm(m, d, number):
    # Signed minimum gap between the inner faces of the two oriented collision boxes.
    axis = d.body("base").xmat.reshape(3, 3)[:, 1]
    gap = 0.0
    for side, sign in (("left", -1), ("right", 1)):
        key = f"{side}_pad{number}"
        pad = d.geom(key)
        radius = np.abs(axis @ pad.xmat.reshape(3, 3)) @ m.geom(key).size
        gap += sign * (pad.xpos @ axis) - radius
    return float(gap * 1000)


def stroke(arm):
    arm.reset("val", 13)
    m, d = arm.model, arm.data
    np.testing.assert_equal(m.actuator("fingers_actuator").ctrlrange, [0, 255])
    samples = []
    for cmd in (0, 0.25, 0.5, 0.75, 1, 0):
        for _ in range(10):
            arm.step(np.r_[arm.home, cmd])
        gap = min(_gap_mm(m, d, i) for i in (1, 2))
        drivers = [d.joint(s + "_driver_joint").qpos[0] for s in ("left", "right")]
        require(abs(drivers[0] - drivers[1]) < 0.001, "asymmetric gripper motion")
        samples.append({"command": cmd, "gap_mm": gap, "driver_rad": drivers})
    gaps = [s["gap_mm"] for s in samples]
    require(np.all(np.diff(gaps[:5]) < 0) and abs(gaps[0] - 85) < 1, "opening or monotonicity")
    require(abs(gaps[4]) < 0.2 and abs(gaps[5] - gaps[0]) < 0.1, "closure or reopening")
    return samples


def collision_probes():
    """Move an external free sphere to a support point of each collision shape, then clear it."""
    tree = ET.parse(ROBOT_XML)
    tree.find("compiler").set("meshdir", str(MODELS))
    probe = ET.SubElement(tree.find("worldbody"), "body", name="probe")
    ET.SubElement(probe, "freejoint", name="probe_free")
    ET.SubElement(probe, "geom", type="sphere", size=".002", name="sphere")
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    sphere = m.geom("sphere").id
    checked = []
    for i in range(sphere):
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        R = d.geom_xmat[i].reshape(3, 3)
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[i]
            start = m.mesh_vertadr[mid]
            vertices = m.mesh_vert[start : start + m.mesh_vertnum[mid]]
            local = vertices[vertices[:, 0].argmax()]
            name = m.body(m.geom_bodyid[i]).name + "/" + m.mesh(mid).name
        else:
            require(m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX, "unexpected collision primitive")
            local = np.array([m.geom_size[i, 0], 0, 0])
            name = m.geom(i).name
        surface = d.geom_xpos[i] + R @ local
        for offset, expected in ((0.001, True), (0.005, False)):
            d.joint("probe_free").qpos[:3] = surface + R[:, 0] * offset
            mj.mj_forward(m, d)
            hit = any(set(c.geom) == {sphere, i} and c.dist < 0 for c in d.contact)
            require(hit == expected, f"probe mismatch on {name}, offset {offset}")
        checked.append(name)
    require(len(checked) == 28, "missing collision geometry")
    return checked


def motion(task, index):
    """Measure velocities at every 0.5 ms integration step on the actual scripted commands."""
    arm = Arm(task)
    arm.reset("test", index)
    m, d = arm.model, arm.data
    score = Score(arm)
    peak = np.zeros(6)
    max_angle = np.zeros(6)
    unexpected = set()
    root = m.body("link_1").id
    payload = m.body("payload").id
    arm_geoms = m.body_rootid[m.geom_bodyid] == root
    payload_geoms = m.body_rootid[m.geom_bodyid] == payload
    pads = {m.body(s + "_pad").id for s in ("left", "right")}
    ticks = 0
    for _, action in expert(arm):
        arm.set_command(action)
        for _ in range(arm.substeps):
            mj.mj_step(m, d)
            np.maximum(peak, np.abs(d.qvel[:6]), out=peak)
            np.maximum(max_angle, np.abs(d.qpos[:6]), out=max_angle)
            for u, v in d.contact.geom:
                if arm_geoms[v]:
                    u, v = v, u
                if arm_geoms[u] and not (m.geom_bodyid[u] in pads and payload_geoms[v]):
                    unexpected.add((m.body(m.geom_bodyid[u]).name, m.body(m.geom_bodyid[v]).name))
        mj.mj_forward(m, d)
        score.update(arm)
        ticks += 1
    require(not d.warning.number.any(), "MuJoCo solver warning")
    require(np.all(max_angle <= m.jnt_range[:6, 1]), "measured joint angle exceeded limit")
    return {
        "max_abs_angle_rad": max_angle.tolist(),
        "task": task,
        "split": "test",
        "index": index,
        "ticks": ticks,
        "peak_rad_s": peak.tolist(),
        "unexpected_contacts": sorted(unexpected),
        "outcome": score.result(),
    }


def check(trials=1):
    require(trials > 0, "expected positive number of trials")
    arm = Arm("peg_in_hole")
    limits = joint_limits(arm)
    report = {
        "mujoco": mj.__version__,
        "gravity": "earth",
        "physics_s": arm.model.opt.timestep,
        "source_sha256": {p.name: digest(p) for p in (ARM, HAND, ROBOT_URDF, ROBOT_XML)},
        "kinematics": kinematics(),
        "joint_limits": limits,
        "gripper": stroke(arm),
        "probe_contact_and_clear": collision_probes(),
    }
    records = [motion(t, i) for t in TASKS for i in range(20, 20 + trials)]
    peak = np.max([r["peak_rad_s"] for r in records], axis=0)
    report.update(
        trials=records,
        peak_rad_s=peak.tolist(),
        within_velocity_limits=bool(np.all(peak <= [x["velocity_rad_s"] for x in limits])),
        successes=sum(bool(r["outcome"]["success"]) for r in records),
        trials_with_unexpected_contact=sum(bool(r["unexpected_contacts"]) for r in records),
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials", type=int, default=1, help="Unseen test layouts per task, starting at index 20"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/urdf_check/model.json"))
    args = parser.parse_args()
    report = check(args.trials)
    write_json(args.out, report)
    print(
        f"{report['successes']}/{len(report['trials'])} expert trials, "
        f"{report['trials_with_unexpected_contact']} with unexpected contacts. {args.out}"
    )
    require(report["within_velocity_limits"], "velocity exceeded the URDF maximum")
    require(report["successes"] == len(report["trials"]), "expert execution failure")
    require(not report["trials_with_unexpected_contact"], "unexpected contact during assembly")


if __name__ == "__main__":
    main()
