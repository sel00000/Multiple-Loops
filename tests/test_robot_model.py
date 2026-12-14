from assembly.check_robot import (
    collision_probes,
    joint_limits,
    kinematics,
    motion,
    stroke,
)
from assembly.control import Arm
from assembly.robot_model import ROBOT_URDF, ROBOT_XML, _mjcf, _urdf, render


def test_generated_files_match_local_vendor_inputs():
    assert render(_urdf()) == ROBOT_URDF.read_text()
    assert render(_mjcf()) == ROBOT_XML.read_text()
    assert kinematics()["max_link_or_pad_error_mm"] < 0.01


def test_arm_limits_and_unloaded_stroke():
    arm = Arm("peg_in_hole")
    rows = joint_limits(arm)
    assert [j["range_rad"][1] for j in rows] == [6.2832, 6.2832, 2.7925, 6.2832, 6.2832, 6.2832]
    assert [j["effort_Nm"] for j in rows] == [411, 411, 194, 50, 50, 50]
    samples = stroke(arm)
    assert 84 < samples[-1]["gap_mm"] < 86
    assert abs(samples[-2]["gap_mm"]) < 0.2


def test_colliders_and_physical_grasp():
    names = collision_probes()
    assert all(f"{side}_pad{i}" in names for side in ("left", "right") for i in (1, 2))
    assert len([name for name in names if "/A0912_" in name]) == 14
    trial = motion("peg_in_hole", 20)
    assert not trial["unexpected_contacts"]
    assert trial["outcome"]["success"]
    assert all(v < 3.1416 for v in trial["peak_rad_s"])
