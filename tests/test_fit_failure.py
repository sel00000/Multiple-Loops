import numpy as np
import pytest

from assembly import fit_failure as diag


def test_pose_sweep_uses_same_ten_layouts_and_recovers_calibration(monkeypatch):
    cases = diag.cases("pose")
    assert len(cases) == len(set(cases)) == 180
    assert set(diag.SEEDS) == set(range(62000, 62010))
    assert {(a, -n) for a, n in diag.POSES} == set(diag.POSES)
    c = diag.camera
    original = (c.HEAD.copy(), c.FORWARD.copy(), c.UP.copy())

    def fail(_):
        angle = np.rad2deg(np.arccos(c.FORWARD @ original[1]))
        assert angle == pytest.approx(0.2)
        raise RuntimeError("lost context")

    monkeypatch.setattr(c, "render", fail)
    with pytest.raises(RuntimeError, match="lost context"):
        diag.render_pose(None, "yaw", 0.2)
    np.testing.assert_array_equal((c.HEAD, c.FORWARD, c.UP), original)


def test_bad_registration_stops_before_commands():
    rgb = np.zeros((192, 256, 3), dtype=np.uint8)
    row, trace = diag.view_trial(62000, rgb, True)
    assert not trace and "action_sha256" not in row
    assert (row["reason"], row["stage"]) == ("vision", "registration")


def test_actual_one_pixel_miss_and_correction():
    try:
        report = diag.pixel(62000)
    finally:
        diag.camera.close()
    raw, fixed = report["raw"], report["aligned"]
    assert raw["reason"] == "no_paired_lift"
    assert max(raw["lift_mm"]) < 0.01
    assert raw["min_depth_mm"] > 17.5 and raw["min_margin_mm"] < 0
    for part in raw["detail"].values():
        contact = part["first_contact"]
        assert contact["phase"] == "descend"
        assert contact["offset_from_centre_mm"][2] > 39
        assert part["unilateral_s"] > 0 and part["bilateral_s"] == 0
        assert part["rail_contact_ticks"] == part["unsupported_ticks"] == 0
    assert fixed["success"] and fixed["detected_shift_px"] == [1, 0]
    assert fixed["action_sha256"] == report["nominal_action_sha256"]
    assert fixed["detection_xy_m"] == report["nominal_detection_xy_m"]


def test_saved_rows_reject_both_edits_and_rehashed_duplicates():
    data = diag.read(diag.PATHS["pose"])
    diag.check("pose", data)
    data["rows"][0] = data["rows"][1]
    with pytest.raises(ValueError, match="rows changed"):
        diag.check("pose", data)
    data["rows_sha256"] = diag.signature(data["rows"])
    with pytest.raises(ValueError, match="duplicate"):
        diag.check("pose", data)
