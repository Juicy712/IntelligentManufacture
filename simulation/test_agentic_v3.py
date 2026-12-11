"""Check the v3 tool protocol and fixed-input waypoint trajectories in MuJoCo."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import httpx
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .agentic.planner import planner_stats
from .agentic_v2.episode import score_episode
from .agentic_v2.observation import PROPRIO_KEYS
from .agentic_v3.controller import SIDE_GRIP, StallWindow, WaypointController, parse_waypoints
from .agentic_v3.episode import ProcessCompleted, RobotUseEpisode
from .agentic_v3.observation import RENDER_SIZE, render_agent_observation
from .agentic_v3.planner import VisionPlanner
from .agentic_v3.runner import BASELINE, SUITE, case_episodes, load_baseline, load_suite, parse_args
from .collect_v11 import rgb_render_options
from .eval_v11_joint import reset_episode
from .probe_v11_stress import FaultInjectedStation
from .test_robot_use_hybrid import tool_turn


def point(position=None, preset=None, speed="normal", wait=8, **fields):
    if position is not None:
        fields["pos"] = list(position)
    if preset is not None:
        fields["orientation"] = {"preset": preset}
    return dict(speed=speed, wait_steps=wait, **fields)


class WaypointTests(TestCase):
    def test_relative_targets_and_world_frame_rotation(self):
        start = np.array([0., 0., 1.])
        points = parse_waypoints(0, [
            {"delta": [0.01, -0.02, 0]},
            {"pos": [0.10, 0., 1.12]},
            {"delta": [0., 0.03, 0.], "orientation": {
                "preset": "side_grip", "roll_deg": float(np.degrees(-2.16)),
            }},
            {"gripper": "open"},
        ], start, Rotation.identity())
        np.testing.assert_allclose([p.position for p in points],
                                   [[.01, -.02, 1.], [.10, 0, 1.12], [.10, .03, 1.12], [.10, .03, 1.12]])
        expected = Rotation.from_rotvec([-2.16, 0, 0]) * SIDE_GRIP
        np.testing.assert_allclose(points[-1].rotation.as_matrix(), expected.as_matrix())
        self.assertEqual(points[-1].gripper, -1.0)
        for malformed in (
            {"pos": [0, 0, 1.], "delta": [0, 0, 0]},
            {"delta": [0, 0, -0.3]},
            {"pos": [0.29, 0, 1.]},
            {"pos": [0., float("nan"), 1.]},
            {"wait_steps": True},
        ):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                parse_waypoints(0, [malformed], start, Rotation.identity())
        with self.assertRaises(ValueError):
            parse_waypoints(1, [{"pos": [0.028, 0.024, 0.950]}], start, Rotation.identity())
        self.assertEqual(len(parse_waypoints(1, [{"pos": [0.028, 0.024, 0.972]}], start, Rotation.identity())), 1)

    def test_stall_window_static_hover_and_pour_rotation(self):
        stall = StallWindow()
        measured = dict(zip(PROPRIO_KEYS, map(np.zeros, (3, 4, 2, 3, 4, 1))))
        measured["robot0_eef_quat"] = np.array([0.0, 0.0, 0.0, 1.0])
        measured["robot1_eef_quat"] = np.array([0.0, 0.0, 0.0, 1.0])
        # Normal pour: wrist rotates 120 deg then holds 45 steps -> must NOT stall
        for i in range(55):
            angle = np.radians(2.2 * i)
            measured["robot0_eef_quat"] = Rotation.from_rotvec([angle, 0.0, 0.0]).as_quat()
            self.assertFalse(stall.sample(measured)["stalled"])
        for _ in range(45):
            self.assertFalse(stall.sample(measured)["stalled"])
        # Static stall triggers at 100 stationary steps
        stall.reset()
        for _ in range(99):
            self.assertFalse(stall.sample(measured)["stalled"])
        res = stall.sample(measured)
        self.assertTrue(res["stalled"])
        self.assertEqual(res["stall_type"], "static")
        # Hover oscillation (+/-10 mm) avoids static stall but triggers hover stall at 150 steps
        stall.reset()
        for i in range(149):
            measured["robot1_eef_pos"] = np.array([0.028, 0.024, 0.985 + 0.010 * np.sin(i * 0.25)])
            self.assertFalse(stall.sample(measured)["stalled"])
        measured["robot1_eef_pos"] = np.array([0.028, 0.024, 0.985])
        res = stall.sample(measured)
        self.assertTrue(res["stalled"])
        self.assertEqual(res["stall_type"], "hover")

    def test_turn_limit_and_historical_pairing(self):
        self.assertEqual(parse_args(["--max-agent-turns", "1000"]).max_agent_turns, 1000)
        cases = load_suite(SUITE, [])
        trials = list(case_episodes(cases, None))
        baseline, initial = load_baseline(BASELINE if BASELINE.exists() else None, trials)
        if BASELINE.exists():
            self.assertEqual(len(initial), 20)
            self.assertEqual({row["horizon"] for row in baseline}, {1500})
            self.assertEqual(sum(row["process_success"] for row in baseline), 5)

    def test_api_schema(self):
        requested_limits = []

        def respond(request):
            body = json.loads(request.content)
            self.assertEqual({tool["function"]["name"] for tool in body["tools"]},
                             {"move_arm_waypoints", "run_dp_policy", "finish_episode"})
            requested_limits.append(body["max_tokens"])
            if len(requested_limits) == 1:
                return httpx.Response(200, json={"choices": [{
                    "finish_reason": "length", "message": {"content": None},
                }]})
            return httpx.Response(200, json={"choices": [{"message": tool_turn(
                "move_arm_waypoints", {"arm": 0, "waypoints": [{"delta": [0, .01, 0]}]},
            )}]})

        stats = planner_stats()
        with TemporaryDirectory() as directory:
            with (patch("simulation.agentic.planner.KEY_CONFIG", Path(directory) / "absent.toml"),
                  patch.dict("os.environ", TONGJI_API_KEY="v3-test-key"),
                  VisionPlanner(transport=httpx.MockTransport(respond)) as planner):
                message = planner.plan([], stats)
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "move_arm_waypoints")
        self.assertEqual(requested_limits, [6144, 8192])
        self.assertEqual(stats["output_limit_retries"], 1)

    def test_scored_success_ends_dp_without_another_planner_turn(self):
        station = Mock(bottle_pos=np.zeros(3))
        station._check_success.side_effect = [False, True]
        policy = Mock(return_value=np.zeros(13))
        planner = Mock()
        planner.plan.return_value = tool_turn("run_dp_policy", {})
        episode = RobotUseEpisode(station, policy, 2, horizon=11)
        module = "simulation.agentic_v3.episode"
        with (patch(f"{module}.released_in_bin", return_value=True),
              patch(f"{module}.observe", return_value={"stub": np.zeros(1)}),
              patch(f"{module}.proprioception", return_value={}),
              patch(f"{module}.render_agent_observation", return_value=b""),
              patch(f"{module}.append_observation", return_value={}),
              patch.object(episode.stall_window, "sample", return_value={"stalled": False})):
            reason = episode.control(planner, 2, None, None, None, None)
        self.assertEqual(reason, "process_complete")
        self.assertEqual(station.step.call_count, 11)
        planner.plan.assert_called_once()
        self.assertEqual(episode.scorer.events[0]["status"], "process_complete")


class PhysicsTests(TestCase):
    def episode(self, scenario="nominal", seed=113, offset=None):
        station = FaultInjectedStation(
            scenario=scenario, seed=seed, jitter=0.004, offset_xy=offset,
            v11=True, v11_concurrent=True, has_renderer=False, has_offscreen_renderer=False,
            use_camera_obs=False, ignore_done=True,
        )
        self.addCleanup(station.close)
        reset_episode(station, seed)
        return RobotUseEpisode(station, None, 2)

    def move(self, episode, arm, *points):
        result = episode.move_arm_waypoints(arm, list(points))
        self.assertEqual(result["status"], "waypoints_completed", result)

    def feed(self, episode, x=-.050, y=-.130):
        self.move(episode, 1, point((.230, .230, 1.13), "opener_down", wait=4))
        self.move(episode, 0, point((x, y, 1.055), "hand_down", gripper="open"),
                  point((x, y, .934)), point(gripper="close", wait=30))
        self.move(episode, 0, point((x, y, 1.12)), point((.028, .024, 1.12)),
                  point((.028, .024, .952), speed="slow", wait=12), point(gripper="open", wait=16))
        self.move(episode, 0, point((.028, .024, 1.12)), point((-.190, -.235, 1.13), "hand_down"))
        self.assertTrue(episode.station.fixture_loaded)

    def test_outside_infeed_load_and_dp_handoff(self):
        episode = self.episode(offset=(.018, .018))
        self.feed(episode, -.032, -.112)
        pose_hold = WaypointController(episode.station, None, -1.0).action()

        class PoseHold:
            starts = 0

            def start_episode(self):
                self.starts += 1

            def __call__(self, _):
                return pose_hold

        episode.policy = PoseHold()
        with patch("simulation.agentic_v3.episode.observe", return_value={"stub": np.zeros(1)}):
            self.assertEqual(episode.run_dp_segment(80, None, None)["status"], "dp_steps_completed")
            result = episode.run_dp_segment(1500, None, None)
            self.assertEqual(result["status"], "dp_stalled_static")
            self.assertEqual(result["steps_used"], 20)
            # Stall window must reset after firing so a resumed DP call does not fire on step 1
            again = episode.run_dp_segment(1500, None, None)
            self.assertEqual(again["status"], "dp_stalled_static")
            self.assertEqual(again["steps_used"], 100)
        self.assertEqual(episode.policy.starts, 1)

    def test_sticky_cap_retry_with_fixed_points(self):
        episode = self.episode("sticky_cap_cycle")
        self.feed(episode)
        for opened in (False, True):
            self.move(episode, 1, point((.028, .024, 1.06), "opener_down"),
                      point((.028, .024, .972), speed="slow"),
                      point((.028, .024, 1.06), speed="slow"))
            self.assertEqual(episode.station.opened, opened)
        self.move(episode, 1, point((.230, .230, 1.13), "opener_down"))
        self.assertTrue(episode.station.v11_returned())

    def test_no_cap_retrieval_drain_and_bin(self):
        episode = self.episode("no_cap")
        self.feed(episode)
        self.move(episode, 0, point((-.052, .024, 1.12), "side_grip"),
                  point((-.052, .024, .890)), point((.028, .024, .890), speed="slow", wait=10),
                  point(gripper="close", wait=32))
        self.move(episode, 0, point((.028, .024, 1.12)), point((-.145, .128, 1.04)),
                  point((-.145, .128, 1.04), wait=50, orientation={"preset": "side_grip", "roll_deg": -124}),
                  point((-.145, .128, 1.05), "side_grip", wait=10))
        with self.assertRaises(ProcessCompleted):
            self.move(episode, 0, point((.094, -.135, 1.10), "side_grip"),
                      point((.094, -.135, .878), speed="slow", wait=10), point(gripper="open", wait=12),
                      point((.094, -.135, .945)), point((.019, -.135, .945)))
        result = score_episode(episode.scorer, "process_complete", None)
        self.assertEqual(result["bin_stable_steps"], 10)
        self.assertGreaterEqual(result["collected"], .95)
        self.assertTrue(result["process_success"])
        self.assertEqual(result["other_contacts"], [])

    def test_lying_bottle_delta_grasp_and_upright(self):
        episode = self.episode(seed=115)
        station = episode.station
        pose = Rotation.from_euler("z", 12, degrees=True) * Rotation.from_euler("y", 90, degrees=True)
        center = np.array([-.059, -.149, .8255])
        base = center - pose.apply([0, 0, .045])
        quat = np.roll(pose.as_quat(), 1)
        station.sim.data.set_joint_qpos(station.bottle.joints[0], np.r_[base, quat])
        station.sim.data.set_joint_qpos(station.cap.joints[0], np.r_[base + pose.apply([0, 0, .148]), quat])
        station.sim.forward()
        self.move(episode, 1, point((.23, .23, 1.13), "opener_down", wait=6))
        self.move(episode, 0, point((-.050, -.130, 1.05), wait=6, gripper="open",
                                   orientation={"preset": "hand_down", "yaw_deg": -78}),
                  point(delta=[-.009, -.019, 0.0]), point((-.059, -.149, .835), speed="slow"))
        self.move(episode, 0, point(gripper="close", wait=40),
                  point(delta=[0, 0, .21], speed="slow", wait=12))
        self.move(episode, 0, point((-.052, -.020, 1.12), wait=12))
        self.move(episode, 0, point((-.052, .024, 1.12), "side_grip", wait=30))
        self.assertTrue(station.sim.data.eq_active[station.arm_hold])
        self.assertGreater(station.upright, .96)

    def test_four_view_montage_size_and_physics_state(self):
        station = self.episode(offset=(.018, .018)).station
        model = station.sim.model._model
        before = station.sim.get_state().flatten().copy()
        options = rgb_render_options(model)
        width, height = RENDER_SIZE
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            jpeg = render_agent_observation(station, renderer, options)
        self.assertEqual(Image.open(BytesIO(jpeg)).size, (800, 640))
        np.testing.assert_array_equal(station.sim.get_state().flatten(), before)
