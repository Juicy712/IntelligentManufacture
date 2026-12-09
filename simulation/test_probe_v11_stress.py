"""Run with: OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest simulation.test_probe_v11_stress."""

from unittest import TestCase, main

import numpy as np
from scipy.spatial.transform import Rotation

from .dual_arm_demo import OPENER_DOWN, StationScript
from .dual_arm_station import FIXTURE, POOL, TABLE_Z
from .eval_v11_joint import reset_episode
from .probe_v11_stress import (
    FaultInjectedStation, OFFTABLE_CAP_XYZ, resolve_video_paths,
    summarize_case_report, summarize_expert_exemptions,
)
from .station import CAP_SEAT, INFEED, RECOVERY


class FaultInjectedStationTests(TestCase):
    def _make_station(self, **kwargs):
        return FaultInjectedStation(
            v11=True, v11_concurrent=True, jitter=0.004,
            has_renderer=False, has_offscreen_renderer=False,
            use_camera_obs=False, ignore_done=True, **kwargs,
        )

    def test_offset_xy_overrides_random_jitter(self):
        station = self._make_station(scenario="nominal", offset_xy=(0.016, -0.014))
        try:
            reset_episode(station, 113)
            np.testing.assert_allclose(station.bottle_pos[:2], INFEED[:2] + [0.016, -0.014], atol=1e-4)
            np.testing.assert_allclose(station.cap_pos[:2], station.bottle_pos[:2], atol=1e-4)
        finally:
            station.close()

    def test_no_cap_skips_seal_and_still_requires_fixture_drain_and_trash(self):
        station = self._make_station(scenario="no_cap")
        try:
            reset_episode(station, 113)
            self.assertTrue(station.opened)
            self.assertFalse(bool(station.sim.data.eq_active[station.cap_seal]))
            np.testing.assert_allclose(station.cap_pos[:2], OFFTABLE_CAP_XYZ[:2], atol=1e-3)

            station.sim.data.set_joint_qpos(station.bottle.joints[0], np.r_[RECOVERY + [0, 0, 0.004], [1, 0, 0, 0]])
            station.sim.forward()
            action = np.asarray(StationScript(station).action())
            for _ in range(15):
                station.step(action)
            station.fixture_loaded = True
            station.retrieved = True
            station.collected = 1.0
            self.assertTrue(station.in_trash())
            self.assertTrue(station._check_success())
        finally:
            station.close()

    def test_sticky_cap_rejects_first_lift_then_opens_on_second_attempt(self):
        self.check_sticky_cap("sticky_cap")

    def test_sticky_cycle_requires_a_full_retreat_before_retry(self):
        self.check_sticky_cap("sticky_cap_cycle")

    def check_sticky_cap(self, scenario):
        station = self._make_station(scenario=scenario)
        try:
            reset_episode(station, 113)
            bottle_xyz = FIXTURE + [0, 0, 0.004]
            station.sim.data.set_joint_qpos(station.bottle.joints[0], np.r_[bottle_xyz, [1, 0, 0, 0]])
            station.sim.data.set_joint_qpos(station.cap.joints[0], np.r_[bottle_xyz + CAP_SEAT, [1, 0, 0, 0]])
            station.sim.forward()
            station._weld_at_current_pose(station.fixture_lock)
            station.fixture_loaded = True

            # Simulate first press-lift separation across V11_SIMPLE_LIFT threshold.
            opener_arm = station.cap_arm
            cap_axis = station.sim.data.body_xmat[station.bottle_id].reshape(3, 3)[:, 2]
            station.sim.data.site_xpos[station.robots[opener_arm].eef_site_id["right"]] = station.cap_pos + 0.02 * cap_axis
            station.sim.data.site_xmat[station.robots[opener_arm].eef_site_id["right"]] = (
                OPENER_DOWN.as_matrix().flatten()
            )
            station.press_height = float(((station.hand_pos(opener_arm) - station.mouth) @ cap_axis) - 0.01)
            station._update_simple_opening()

            self.assertEqual([e["event"] for e in station.fault_events], [f"{scenario}_rejected_first_lift"])
            self.assertTrue(bool(station.sim.data.eq_active[station.cap_seal]))
            self.assertFalse(station.opened)

            if scenario == "sticky_cap_cycle":
                height = float((station.hand_pos(opener_arm) - station.mouth) @ cap_axis)
                for _ in range(3):
                    station.press_height = height - 0.01
                    station._update_simple_opening()
                    self.assertTrue(station.sim.data.eq_active[station.cap_seal])
                site = station.robots[opener_arm].eef_site_id["right"]
                station.sim.data.site_xpos[site] = station.cap_pos + [0, 0, 0.041]
                station._update_simple_opening()
                self.assertEqual(station.fault_events[-1]["event"], "sticky_cap_cycle_cleared")
                self.assertIsNone(station.press_height)
                station.sim.data.site_xpos[site] = station.cap_pos + 0.02 * cap_axis

            # A new press-lift succeeds once the failure budget is consumed.
            station.press_height = float(((station.hand_pos(opener_arm) - station.mouth) @ cap_axis) - 0.01)
            station._update_simple_opening()
            self.assertFalse(bool(station.sim.data.eq_active[station.cap_seal]))
            self.assertTrue(bool(station.sim.data.eq_active[station.cap_hold]))
        finally:
            station.close()

    def test_infeed_bump_shifts_bottle_and_cap_once(self):
        station = self._make_station(scenario="infeed_bump", bump_xy=(0.014, -0.011), bump_step=3)
        try:
            reset_episode(station, 113)
            initial_xy = station.bottle_pos[:2].copy()
            idle = np.asarray(StationScript(station).action())
            station.step(idle)
            station.step(idle)
            np.testing.assert_allclose(station.bottle_pos[:2], initial_xy, atol=1e-3)
            station.step(idle)
            np.testing.assert_allclose(station.bottle_pos[:2], initial_xy + [0.014, -0.011], atol=1e-3)
            np.testing.assert_allclose(station.cap_pos[:2], station.bottle_pos[:2], atol=1e-3)
            station.step(idle)
            self.assertEqual(len(station.fault_events), 1)
            self.assertEqual(station.fault_events[0]["event"], "infeed_bump")
        finally:
            station.close()

    def test_drain_stall_caps_first_pour_at_45pct_until_upright_reset(self):
        station = self._make_station(scenario="drain_stall")
        try:
            reset_episode(station, 113)
            station.opened = True
            station.retrieved = True
            station.sim.data.eq_active[station.arm_hold] = True
            # Place upside-down bottle directly above pool to drain without motion lag.
            upside_down = np.roll(Rotation.from_euler("x", np.pi).as_quat(), 1)
            station.sim.data.set_joint_qpos(station.bottle.joints[0], np.r_[POOL[:2], TABLE_Z + 0.30, upside_down])
            station.sim.forward()
            idle = np.asarray(StationScript(station).action())
            idle[6] = 0.3
            for _ in range(20):
                station._post_action(idle)
            self.assertAlmostEqual(station.collected, 0.45, places=6)
            self.assertAlmostEqual(station.remaining, 0.55, places=6)
            self.assertEqual([e["event"] for e in station.fault_events], ["drain_stalled_at_45pct"])

            # Return upright to clear stall, then tilt again to finish draining.
            station.sim.data.set_joint_qpos(station.bottle.joints[0], np.r_[POOL[:2], TABLE_Z + 0.30, [1, 0, 0, 0]])
            station.sim.forward()
            station._post_action(idle)
            self.assertEqual(station.fault_events[-1]["event"], "drain_stall_cleared_on_upright")

            station.sim.data.set_joint_qpos(station.bottle.joints[0], np.r_[POOL[:2], TABLE_Z + 0.30, upside_down])
            station.sim.forward()
            for _ in range(20):
                station._post_action(idle)
            self.assertAlmostEqual(station.collected, 1.0, places=6)
            self.assertAlmostEqual(station.remaining, 0.0, places=6)
        finally:
            station.close()

    def test_summarize_expert_exemptions(self):
        base = {
            "bin_success": True,
            "collisions": {
                "pairs": [
                    {"geoms": ["drain_y_-1", "robot0_link7_collision"]},
                    {"geoms": ["robot0_link6_collision", "fixed_mount0_pedestal_col"]},
                ]
            },
        }
        res = summarize_expert_exemptions(base)
        self.assertTrue(res["expert_exempt_collision_free"])
        self.assertTrue(res["expert_exempt_success"])
        self.assertEqual(res["other_contacts"], [])

        extra = {
            "bin_success": True,
            "collisions": {
                "pairs": base["collisions"]["pairs"] + [{"geoms": ["gripper1_right_hook_tip_0", "bottle_neck"]}]
            },
        }
        res2 = summarize_expert_exemptions(extra)
        self.assertFalse(res2["expert_exempt_collision_free"])
        self.assertFalse(res2["expert_exempt_success"])
        self.assertEqual(len(res2["other_contacts"]), 1)

    def test_suite_helpers(self):
        from pathlib import Path

        paths = resolve_video_paths(3, 113, Path("first.mp4"), None)
        self.assertEqual(paths, [Path("first.mp4"), None, None])
        summary = summarize_case_report(dict(
            name="c1", scenario="sticky_cap", jitter_m=0.004, offset_xy_m=None,
            bin_successes=1, process_successes=1, expert_exempt_successes=1,
            collision_free_episodes=0, expert_exempt_collision_free_episodes=1,
            episodes=[
                dict(fixture_loaded=True, opened=True, collected=1.0, elapsed_s=90.5),
                dict(fixture_loaded=True, opened=False, collected=0.0, elapsed_s=130.0),
            ],
        ))
        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["opened"], 1)
        self.assertEqual(summary["total_elapsed_s"], 220.5)


if __name__ == "__main__":
    main()
