"""Regression checks for subframe losses, changed records and an open-gripper run."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from assembly import fit_contact_audit as audit


def originals():
    return audit.rows(
        json.loads((audit.OUT / "trials.json").read_text(encoding="utf8"))
    )


def local_trace(row):
    """Use byte-exact vendor traces on their engine. Reintegrate fixed actions on newer engines."""
    t = audit.load_trace(row)
    release = json.loads((audit.OUT / "contacts.json").read_text(encoding="utf8"))
    if audit.mj.__version__ == release["mujoco"]:
        return row, t
    from assembly.fit_rollout import execute

    actual, current = execute(audit.InsertionBench(row["seed"]), t["action"])
    assert actual["success"] == row["success"]
    assert actual["reason"] == row["reason"]
    return row | actual, current


class InputChecks(unittest.TestCase):
    def test_manifest_and_trace_must_match(self):
        rows = originals()
        self.assertEqual(len(rows), 50)
        for bad in [rows[:-1], [rows[0], *rows[:-1]]]:
            with self.assertRaisesRegex(ValueError, "BC seed"):
                audit.rows(bad)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit.load_trace(rows[0] | {"sha256": "0" * 64})

    def test_no_assistance_or_writable_pose_playback(self):
        row = originals()[0]
        row, t = local_trace(row)
        b = audit.InsertionBench(row["seed"])
        b.data.eq_active[0] = False
        with self.assertRaisesRegex(ValueError, "constraint"):
            audit.check_model(b)
        b.data.eq_active[0] = True
        b.data.xfrc_applied[b.part_ids[0], 2] = 1
        with self.assertRaisesRegex(ValueError, "assistance"):
            audit.Samples(b).sample(b, 0)
        b.data.xfrc_applied[:] = 0
        t["qpos"][1, 0] += 0.001
        with self.assertRaisesRegex(ValueError, "encoder mismatch"):
            audit.replay(b, t["action"], t)

    def test_limits_apply_before_integration(self):
        b = audit.InsertionBench(62000)
        t = audit.load_trace(originals()[0])
        for channel, value, reason in (
            (6, -0.1, "gripper"),
            (0, 10, "actuator"),
            (0, 0, "speed"),
        ):
            action = t["action"].copy()
            action[0, channel] = value
            with self.assertRaisesRegex(ValueError, reason):
                audit.controls(b, action)
        self.assertEqual(b.data.time, 0)

    def test_check_does_not_rewrite_report(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            path.write_text('{"n": 50}', encoding="utf8")
            before = path.stat().st_mtime_ns
            audit.publish({"n": 50}, path, True)
            with self.assertRaisesRegex(ValueError, "differs"):
                audit.publish({"n": 49}, path, True)
            self.assertEqual(path.stat().st_mtime_ns, before)
            self.assertEqual(path.read_bytes(), b'{"n": 50}')


class PhysicalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = originals()[0]
        cls.row, cls.t = local_trace(cls.row)
        cls.b = audit.InsertionBench(cls.row["seed"])
        cls.s, cls.rate = audit.replay(cls.b, cls.t["action"], cls.t)
        cls.geom = audit.geometry(cls.b, cls.s)

    def test_actual_motion_and_passive_limits(self):
        audit.check_score(self.b, self.s, self.t, self.row, self.rate, self.geom)
        limits = audit.limits(self.b, self.s, self.rate)
        self.assertLess(limits["command_fraction"], 1)
        self.assertGreater(limits["arm_min_margin_rad"], 0)
        self.assertGreater(limits["hand_limit_excess_deg"], 0)
        self.assertTrue(
            all("coupler" in j for j in limits["hand_joints_outside_limits"])
        )
        for i in range(2):
            p = audit.transport(self.s, self.geom, i)
            self.assertTrue(p["opposed_side_grip"])
            self.assertLess(p["normal_from_horizontal_deg"], 1)
            self.assertGreater(p["min_normal_before_open_n"], 40)
            self.assertEqual(p["loss_before_open_steps"], 0)
            self.assertGreater(p["max_relative_drift_mm"], 0)
            self.assertLess(p["max_relative_drift_mm"], 1)
            self.assertGreater(p["release_depth_mm"], 15)
            self.assertAlmostEqual(p["unsupported_after_release_ms"], (20, 18)[i])
            self.assertEqual(p["hold_bad_steps"], 0)
        with self.assertRaisesRegex(ValueError, "max_xy_mm"):
            audit.check_score(
                self.b,
                self.s,
                self.t,
                self.row | {"max_xy_mm": 0},
                self.rate,
                self.geom,
            )

    def test_single_lost_substep_and_contact_orientation(self):
        # A 2 ms dropout between logged samples must remain visible to the audit.
        i = 235 * audit.SUBSTEPS + 7
        load, angle = self.s.load[i, 0, 0], self.s.min_cosine[0]
        try:
            self.s.load[i, 0, 0] = 0
            self.s.min_cosine[0] = 0
            p = audit.transport(self.s, self.geom, 0)
            self.assertEqual(p["loss_before_open_steps"], 1)
            self.assertEqual(p["loss_above_60mm_steps"], 1)
            self.assertEqual(p["loss_between_first_last_steps"], 1)
            self.assertFalse(p["opposed_side_grip"])
        finally:
            self.s.load[i, 0, 0], self.s.min_cosine[0] = load, angle

    def test_open_jaws_break_the_motion(self):
        control = audit.open_test(self.row)
        self.assertFalse(control["success"])
        self.assertLess(max(control["peak_lift_mm"]), 1e-6)
        self.assertGreater(min(control["final_xy_mm"]), 200)

    def test_one_pad_after_landing_does_not_erase_the_unsupported_fall(self):
        row = originals()[5]
        row, trace = local_trace(row)
        p = audit.audit_trial(row, trace)["parts"]["R"]
        self.assertEqual(row["seed"], 62005)
        self.assertGreater(p["release_rise_mm"], 1.5)
        self.assertLess(p["release_s"], p["touchdown_s"])
        self.assertGreater(p["last_pad_clear_s"], p["touchdown_s"])
        self.assertEqual(p["pad_recontact_steps"], 1)
        self.assertEqual(p["pad_recontact_before_landing_steps"], 0)
        self.assertAlmostEqual(p["unsupported_after_release_ms"], 18)


if __name__ == "__main__":
    unittest.main()
