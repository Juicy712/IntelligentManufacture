"""Protocol and physics checks for the observation-driven Hybrid."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import PropertyMock, patch

import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from .agentic.planner import planner_stats
from .agentic_v2.episode import RobotUseEpisode, score_episode
from .agentic_v2.observation import IMAGE_OMITTED, PROPRIO_KEYS, append_observation
from .agentic_v2.planner import VisionPlanner
from .agentic_v2.primitives import RobotUseScript
from .agentic_v2.runner import SUITE, case_episodes, load_suite
from .eval_v11_joint import reset_episode
from .probe_v11_stress import FaultInjectedStation
from .test_agentic_hybrid import FrozenPolicy


def tool_turn(name, arguments=None):
    return dict(role="assistant", content="Visual inspection",
                tool_calls=[dict(id=name, type="function",
                                 function=dict(name=name, arguments=json.dumps(arguments or {})))])


class RobotUseProtocolTests(TestCase):
    def test_observation_window_and_vision_payload(self):
        observed = dict(zip(PROPRIO_KEYS, map(np.zeros, (3, 4, 2, 3, 4, 1))))
        messages = []
        with patch("simulation.agentic_v2.observation.proprioception", return_value=observed):
            for step in (0, 50, 100):
                append_observation(messages, None, step, 1500, b"camera")
        self.assertEqual(messages[0]["content"][1], IMAGE_OMITTED)
        for i, message in enumerate(messages):
            state = json.loads(message["content"][0]["text"])
            self.assertEqual(set(state), {*PROPRIO_KEYS, "step", "steps_remaining"})
            self.assertEqual(sum(len(state[k]) for k in PROPRIO_KEYS), 17)
            self.assertEqual(state["step"], i * 50)

        def respond(request):
            body = json.loads(request.content)
            self.assertEqual(body["messages"], messages)
            self.assertEqual(len([part for m in body["messages"] for part in m["content"]
                                  if part["type"] == "image_url"]), 2)
            self.assertEqual(body["tool_choice"], "auto")
            names = {tool["function"]["name"] for tool in body["tools"]}
            self.assertEqual(len(names), 8)
            self.assertIn("park_arms", names)
            self.assertNotIn("get_station_state", names)
            return httpx.Response(200, json={"choices": [{"message": tool_turn("finish_episode")}]})

        with TemporaryDirectory() as directory:
            with (patch("simulation.agentic.planner.KEY_CONFIG", Path(directory) / "absent.toml"),
                  patch.dict("os.environ", TONGJI_API_KEY="mock-test-key"),
                  VisionPlanner(transport=httpx.MockTransport(respond)) as planner):
                message = planner.plan(messages, planner_stats())
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "finish_episode")

    def test_default_suite_has_twenty_paired_initial_states(self):
        cases = load_suite(SUITE, [])
        trials = list(case_episodes(cases, None))
        self.assertEqual(len(trials), 20)
        self.assertEqual(len(list(case_episodes(cases, 1))), 4)
        offsets = {tuple(offset) for case, _, offset in trials if case["name"] == "ood_edge_18mm"}
        self.assertEqual(offsets, {(0.018, 0.018), (-0.018, -0.018), (0.018, -0.018),
                                   (-0.018, 0.018), (0.018, 0.0)})


class RobotUsePhysicsTests(TestCase):
    def station(self, seed=113):
        station = FaultInjectedStation(
            scenario="nominal", v11=True, v11_concurrent=True, jitter=0.004, seed=seed,
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True,
        )
        self.addCleanup(station.close)
        reset_episode(station, seed)
        return station

    def test_first_turn_at_reset_and_dp_restarts_with_no_watchdog(self):
        station = self.station()
        policy = FrozenPolicy(station)
        episode = RobotUseEpisode(station, policy, 2, horizon=120)
        calls = iter((tool_turn("run_dp_policy", {"steps": 50}),
                      tool_turn("run_dp_policy", {"steps": 50}), tool_turn("finish_episode")))
        seen = []
        test = self

        class Planner:
            def plan(self, messages, stats):
                state = json.loads(messages[-1]["content"][0]["text"])
                test.assertEqual(set(state), {*PROPRIO_KEYS, "step", "steps_remaining"})
                test.assertEqual(messages[-1]["content"][1]["type"], "image_url")
                test.assertTrue(all(m["content"] == "dp_steps_completed" for m in messages
                                    if m["role"] == "tool"))
                seen.append(state["step"])
                return next(calls)

        with (patch.object(RobotUseEpisode, "placed", new_callable=PropertyMock, return_value=True),
              patch("simulation.agentic_v2.episode.render_agent_observation", return_value=b"frame"),
              patch("simulation.agentic_v2.episode.observe", side_effect=lambda s, *_: {"step": int(s.timestep)})):
            reason = episode.control(Planner(), 15, None, None, None, None)
            self.assertEqual(reason, "agent_finished")
            self.assertEqual(seen, [0, 50, 100])
            self.assertEqual(policy.starts, 2)
            self.assertEqual(policy.observations[50], [50, 50])
            episode.run_dp_segment(450, None, None)
        self.assertEqual(episode.steps, 120)
        self.assertEqual(station.timestep, 120)

    def test_place_from_tilted_grasp_without_extra_contacts(self):
        station = self.station(115)
        episode = RobotUseEpisode(station, None, 2)
        for name, expected in (("load_bottle_to_fixture", "loaded"), ("uncap_bottle", "opened"),
                               ("side_grasp_bottle", "retrieved"), ("drain_bottle", "drained")):
            self.assertEqual(getattr(RobotUseScript(station, episode.step), name)(), expected)
        script = RobotUseScript(station, episode.step)
        tilted = Rotation.from_rotvec([-2.15, 0, 0]) * script.orientations[0]
        script.move(0, script.positions[0] + [-0.006, -0.055, 0.09], rotation=tilted, settle=6)
        self.assertLess(station.upright, 0.85)

        self.assertEqual(RobotUseScript(station, episode.step).place_in_bin(), "placed")
        self.assertTrue(episode.placed)
        self.assertGreater(station.upright, 0.98)
        result = score_episode(episode, "agent_finished", None)
        self.assertTrue(result["process_success"])
        self.assertEqual(result["other_contacts"], [])
