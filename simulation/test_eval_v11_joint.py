"""Run with: OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest simulation.test_eval_v11_joint."""

from contextlib import nullcontext
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import eval_v11_joint as evaluation
from .collect_v11 import Recorder
from .dual_arm_demo import StationScript
from .dual_arm_station import V11_RESET_POST
from .station import CAP_SEAT, INFEED, RECOVERY


class JointEvaluationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.station = evaluation.JointEvaluationStation(
            v11=True, jitter=0.004, has_renderer=False, has_offscreen_renderer=False,
            use_camera_obs=False, ignore_done=True)

    @classmethod
    def tearDownClass(cls):
        cls.station.close()

    def setUp(self):
        self.station.collision_monitor = None
        evaluation.reset_episode(self.station, 113)

    def test_reset_seed_reproduces_perturbed_bottle(self):
        first = self.station.bottle_pos.copy()
        evaluation.reset_episode(self.station, 113)
        np.testing.assert_array_equal(self.station.bottle_pos, first)
        evaluation.reset_episode(self.station, 114)
        self.assertFalse(np.array_equal(self.station.bottle_pos, first))

    def test_contact_exemptions_and_forbidden_pairs(self):
        monitor = self.station.collision_monitor
        model = self.station.sim.model._model
        geom = lambda name: model.geom(name).id
        finger = geom("gripper0_right_finger1_pad_collision")
        cap = geom("crown_cap_shell")
        hook = geom("gripper1_right_hook_tip_0")
        arm0 = geom("robot0_link7_collision")
        arm1 = geom("robot1_link7_collision")
        floor = geom("trash_floor")
        bottle = geom("bottle_glass_body")
        self.assertFalse(monitor.forbidden(finger, bottle))
        self.assertFalse(monitor.forbidden(cap, hook))
        self.assertFalse(monitor.forbidden(bottle, floor))
        self.assertTrue(monitor.forbidden(arm0, arm1))
        self.assertTrue(monitor.forbidden(arm0, floor))
        self.assertTrue(monitor.forbidden(hook, bottle))
        self.assertTrue(monitor.forbidden(finger, floor))
        self.assertTrue(monitor.forbidden(arm0, geom("robot0_link3_collision")))

    def test_actual_collision_latches_at_physics_substeps(self):
        s = self.station
        model, data = s.sim.model._model, s.sim.data._data
        # Put the movable bottle into an arm link: this is a real MuJoCo
        # contact, not a fabricated contact record or a rendering overlap.
        position = data.geom_xpos[model.geom("robot0_link3_collision").id].copy()
        s.sim.data.eq_active[s.cap_seal] = False
        s.sim.data.set_joint_qpos(s.bottle.joints[0], np.r_[position - [0, 0, 0.043], [1, 0, 0, 0]])
        s.sim.forward()
        s.step(StationScript(s).action())
        report = s.collision_monitor.report()
        self.assertFalse(report["collision_free"])
        self.assertTrue(any("robot0_link3_collision" in pair["geoms"] for pair in report["pairs"]))
        self.assertGreaterEqual(report["physics_samples"], 25)
        s.sim.data.set_joint_qpos(s.bottle.joints[0], np.r_[INFEED + [0, 0, 0.002], [1, 0, 0, 0]])
        s.sim.forward()
        self.assertFalse(s.collision_monitor.report()["collision_free"])

    def test_bin_requires_release_and_settling_without_process_gates(self):
        s = self.station
        s.sim.data.set_joint_qpos(s.bottle.joints[0], np.r_[RECOVERY + [0, 0, 0.004], [1, 0, 0, 0]])
        s.sim.data.set_joint_qpos(s.cap.joints[0], np.r_[RECOVERY + [0, 0, 0.004] + CAP_SEAT, [1, 0, 0, 0]])
        s.sim.forward()
        action = np.asarray(StationScript(s).action())
        for _ in range(15):
            s.step(action)
        self.assertTrue(evaluation.released_in_bin(s, action))
        self.assertFalse(s.opened)
        self.assertEqual(s.collected, 0)
        self.assertFalse(s._check_success())

        class HoldPolicy:
            def start_episode(self):
                pass

            def __call__(self, obs):
                return action

        with patch.object(evaluation, "rgb_renderer", lambda *args: nullcontext()), \
                patch.object(evaluation, "observe", lambda *args: {"state": s.bottle_pos}):
            transient = evaluation.rollout(s, HoldPolicy(), 1, 2, settle_steps=10)
            self.assertFalse(transient["success"])
            result = evaluation.rollout(s, HoldPolicy(), 10, 2, settle_steps=10)
            self.assertTrue(result["success"])
            self.assertFalse(result["process_success"])
        closed = action.copy()
        closed[6] = 1
        self.assertFalse(evaluation.released_in_bin(s, closed))
        s.sim.data.eq_active[s.arm_hold] = True
        self.assertFalse(evaluation.released_in_bin(s, action))
        s.sim.data.eq_active[s.arm_hold] = False
        s.sim.data.set_joint_qpos(s.bottle.joints[0], np.r_[INFEED + [0, 0, 0.2], [1, 0, 0, 0]])
        s.sim.forward()
        self.assertFalse(evaluation.released_in_bin(s, action))

    def test_full_action_replay_uses_both_arms_and_reports_collisions(self):
        # A successful expert recording is an oracle for routing 14D actions.
        # Only rendering is replaced to keep this integration test inexpensive.
        s = self.station
        recorder = Recorder(s)
        self.assertIsNone(recorder.run())
        actions = [sample[1] for sample in recorder.samples]
        evaluation.reset_episode(s, 113)

        class ReplayPolicy:
            def start_episode(self):
                self.cursor = 0

            def __call__(self, obs):
                action = actions[min(self.cursor, len(actions) - 1)]
                self.cursor += 1
                return action

        with patch.object(evaluation, "rgb_renderer", lambda *args: nullcontext()), \
                patch.object(evaluation, "observe", lambda *args: {"state": s.bottle_pos}):
            result = evaluation.rollout(s, ReplayPolicy(), len(actions) + 20, 2)
        self.assertTrue(result["bin_success"])
        self.assertTrue(result["opened"])
        self.assertGreaterEqual(result["collected"], 0.95)
        # This expert currently grazes the drain wall: strict collision reporting
        # must not silently accept it merely because the endpoint succeeds.
        self.assertFalse(result["collision_free"])
        self.assertFalse(result["success"])
        self.assertEqual(result["failed_reason"], "robot_collision")


class PassiveV11Tests(TestCase):
    def test_pressure_latches_then_lift_breaks_seal_with_pose_only_opener(self):
        s = evaluation.JointEvaluationStation(v11_passive=True, has_renderer=False,
                                              has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True)
        try:
            evaluation.reset_episode(s, 13)
            record = Recorder(s)
            self.assertEqual(s.action_dim, 13)
            self.assertEqual(s.robots[1].gripper["right"].actuators, [])
            self.assertIsNone(record.run())
            self.assertTrue(all(len(sample[1]) == 13 for sample in record.samples))

            labels = [sample[3] for sample in record.samples]
            latched = next(i for i, row in enumerate(labels) if row["press_latched"])
            unsealed = next(i for i, row in enumerate(labels) if not row["cap_sealed"])
            opened = next(i for i, row in enumerate(labels) if row["opened"])
            reset = next(i for i in range(opened, len(labels)) if not labels[i]["press_latched"])
            self.assertLess(latched, unsealed)
            self.assertLess(unsealed, opened)
            self.assertLess(opened, reset)
            self.assertTrue(labels[latched]["fixture_locked"])
            self.assertTrue(record.cap_dropped)
            self.assertTrue(s.v11_returned())
            self.assertTrue(s._check_success())

            model = s.sim.model._model
            reset_post = model.geom(V11_RESET_POST).id
            self.assertFalse(s.collision_monitor.forbidden(model.geom(s.release_lug).id, reset_post))
            self.assertTrue(s.collision_monitor.forbidden(model.geom(s.hook_tips[0]).id, reset_post))
            evaluation.reset_episode(s, 13)
            self.assertTrue(s.sim.data.eq_active[s.cap_seal])
            self.assertFalse(s.sim.data.eq_active[s.press_latch])
        finally:
            s.close()


class SimpleV11Tests(TestCase):
    def test_press_then_short_lift_opens_and_the_reset_post_releases_the_cap(self):
        s = evaluation.JointEvaluationStation(v11_simple=True, has_renderer=False,
                                              has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True)
        try:
            evaluation.reset_episode(s, 13)
            record = Recorder(s)
            self.assertIsNone(record.run())
            self.assertEqual(s.action_dim, 13)
            labels = [sample[3] for sample in record.samples]
            pressed = next(i for i, row in enumerate(labels) if row["pressed"])
            unsealed = next(i for i, row in enumerate(labels) if not row["cap_sealed"])
            opened = next(i for i, row in enumerate(labels) if row["opened"])
            self.assertLess(pressed, unsealed)
            self.assertLess(unsealed, opened)
            self.assertTrue(labels[pressed]["fixture_locked"])
            self.assertTrue(labels[pressed]["cap_sealed"])
            first_open = labels[opened]
            self.assertTrue(first_open["cap_held"])
            rotation = Rotation.from_quat(np.roll(first_open["bottle_quat"], -1))
            mouth = first_open["bottle_pos"] + rotation.apply(s.sim.model._model.site_pos[s.mouth_id])
            self.assertLess(np.linalg.norm(first_open["cap_pos"] - mouth), 0.030)
            self.assertTrue(record.cap_dropped)
            self.assertFalse(s.sim.data.eq_active[s.cap_hold])
            self.assertTrue(s._check_success())
        finally:
            s.close()


if __name__ == "__main__":
    main()
