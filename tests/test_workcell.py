import unittest

import mujoco as mj
import numpy as np

from assembly.control import HOME, expert
from assembly.workcell import PARTS, Workcell


class WorkcellTests(unittest.TestCase):
    def cell(self, parts, index=0, **kwargs):
        cell = Workcell(parts, "test", index, **kwargs)
        self.addCleanup(cell.close)
        return cell

    def test_rgbd_identifies_each_part_and_its_receiver(self):
        keys = tuple(PARTS)
        for i in range(0, len(keys), 3):
            parts = keys[i : i + 3]
            cell = self.cell(parts, i)
            rgb, seen = cell.observe()
            self.assertEqual(rgb.shape[-1], 3)
            self.assertEqual(set(seen), set(parts))
            self.assertFalse(np.any(cell.arm.model.eq_type == mj.mjtEq.mjEQ_WELD))
            for key in parts:
                for side in ("A", "B"):
                    deck = cell.arm.model.body(f"{key}_{side}")
                    start = deck.geomadr[0]
                    # No visual-only locator strips or painted outlines on the decks.
                    self.assertTrue(
                        cell.arm.model.geom_contype[
                            start : start + deck.geomnum[0]
                        ].all()
                    )
                self.assertFalse(seen[key]["done"])
                for field, body in [("source", "payload"), ("goal", "B")]:
                    xyz = cell.arm.data.body(f"{key}_{body}").xpos.copy()
                    if key == "sensor_insert" and field == "source":
                        xyz[0] += 0.009
                        np.testing.assert_allclose(
                            seen[key]["offset"], [0.009, 0], atol=0.001
                        )
                    xyz[2] = PARTS[key].pinch_height
                    np.testing.assert_allclose(seen[key][field], xyz, atol=0.0009)
            cell.close()

    def test_measure_displaced_handle_and_reject_idle(self):
        key = "part_fit"
        cell = self.cell(
            (key,), layout=np.array([[0.58, -0.14, 0.12], [0.62, 0.16, 0.12]])
        )
        first = cell.observe()[1][key]
        delta = np.array([0.009, -0.006, 0])
        cell.arm.data.joint(f"{key}_payload_free").qpos[:3] += delta
        mj.mj_forward(cell.arm.model, cell.arm.data)
        observed = cell.observe()[1][key]
        np.testing.assert_allclose(
            observed["source"] - first["source"], delta, atol=0.001
        )
        np.testing.assert_allclose(observed["goal"], first["goal"], atol=0.0001)
        cell.begin(key)
        cell.step(np.r_[cell.arm.home, 0])
        self.assertFalse(cell.result()["success"])

    def test_sensor_offset_comes_from_observation(self):
        cell = self.cell(("panel_mount", "satellite_join", "sensor_insert"), 5)
        first = cell.observe()[1]["sensor_insert"]
        # Reverse the fixture's handle position while leaving the specification unchanged.
        cell.arm.model.geom("sensor_insert_handle").pos[0] *= -1
        mj.mj_forward(cell.arm.model, cell.arm.data)
        second = cell.observe()[1]["sensor_insert"]
        np.testing.assert_allclose(first["offset"], [0.009, 0], atol=0.001)
        np.testing.assert_allclose(second["offset"], [-0.009, 0], atol=0.001)
        np.testing.assert_allclose(second["goal"], first["goal"], atol=0.0001)

    def test_persistent_two_transfers_and_lost_placement(self):
        parts = ("peg_in_hole", "module_dock")
        cell = self.cell(parts)
        arm = cell.arm
        for key in parts:
            t = arm.data.time
            pose = cell.observe()[1][key]
            # Reference controller only tests the fixture. Targets come from vision.
            arm.start, arm.goal, arm.task = pose["source"], pose["goal"], PARTS[key]
            cell.begin(key)
            for _, action in expert(arm):
                cell.step(action)
            for target in np.linspace(arm.tcp, HOME, 18):
                cell.step(np.r_[arm.ik(target), 0])
            self.assertGreater(arm.data.time, t + 10)
            self.assertTrue(cell.result()["success"], cell.result())
            self.assertTrue(cell.observe()[1][key]["done"])
        self.assertTrue(all(r["success"] for r in cell.results().values()))
        # Simulate an external displacement of a previously completed assembly.
        arm.data.joint("peg_in_hole_payload_free").qpos[:3] += [0.05, 0, 0.015]
        cell.step(np.r_[arm.home, 0])
        self.assertFalse(cell.results()["peg_in_hole"]["success"])
        self.assertFalse(cell.observe()[1].get("peg_in_hole", {}).get("done", False))
