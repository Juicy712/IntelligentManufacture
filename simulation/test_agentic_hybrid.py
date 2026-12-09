"""Offline protocol and MuJoCo checks for the two-mode V11 benchmark."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import httpx
import numpy as np

from .agentic.episode import Episode
from .agentic.planner import DeepSeekPlanner, MockPlanner, PlannerError, planner_stats
from .agentic.primitives import RecoveryScript
from .agentic.state import holding_bottle
from .eval_v11_joint import reset_episode
from .probe_v11_stress import FaultInjectedStation
from .station import RECOVERY


class DeepSeekTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.config = Path(directory) / "tongji.local.toml"
        self.enterContext(patch("simulation.agentic.planner.KEY_CONFIG", self.config))

    def test_retry_tool_call_and_usage(self):
        statuses = iter((429, 503, 200))
        messages = [{"role": "user", "content": "瓶子已锁定在夹具中，尚未开盖。"}]
        call = dict(id="test-call", type="function",
                    function=dict(name="uncap_bottle", arguments="{}"))

        def respond(request):
            self.assertEqual(str(request.url), "https://agi.tongji.edu.cn/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-api-key")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "DeepSeek-V4.1-Flash")
            self.assertEqual(body["messages"], messages)
            self.assertEqual(body["tool_choice"], "auto")
            self.assertEqual(body["temperature"], 0.0)
            self.assertIs(body["stream"], False)
            self.assertNotIn("thinking", body)
            self.assertIn("uncap_bottle", [tool["function"]["name"] for tool in body["tools"]])
            return httpx.Response(next(statuses), json=dict(
                choices=[dict(message=dict(content="diagnosis", tool_calls=[call]))],
                usage=dict(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            ))

        stats = planner_stats()
        with (patch.dict("os.environ", TONGJI_API_KEY="test-api-key"),
              patch("simulation.agentic.planner.time.sleep") as sleep,
              DeepSeekPlanner(transport=httpx.MockTransport(respond)) as planner):
            message = planner.plan(messages, {}, stats)
        self.assertEqual(message["tool_calls"], [call])
        self.assertEqual(message["content"], "diagnosis")
        self.assertEqual(stats["llm_calls"], 1)
        self.assertEqual(stats["api_requests"], 3)
        self.assertEqual(stats["total_tokens"], 30)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])

    def test_use_local_key_when_configured(self):
        self.config.write_text('TONGJI_API_KEY = "local-test-key"\n')
        with (patch.dict("os.environ", TONGJI_API_KEY="old-test-key"),
              DeepSeekPlanner() as planner):
            self.assertEqual(planner.client.headers["Authorization"], "Bearer local-test-key")

    def test_malformed_config_error_excludes_key(self):
        self.config.write_text('TONGJI_API_KEY = "unclosed-test-key\n')
        with self.assertRaises(PlannerError) as error:
            DeepSeekPlanner()
        self.assertIn(self.config.name, str(error.exception))
        self.assertNotIn("unclosed-test-key", str(error.exception))


class FrozenPolicy:
    def __init__(self, station):
        self.station = station
        self.starts = 0
        self.observations = []

    def start_episode(self):
        self.starts += 1
        script = RecoveryScript(self.station, None)
        self.action = script.action()

    def __call__(self, obs):
        self.observations.append(obs["step"].tolist())
        return self.action


class HybridPhysicsTests(TestCase):
    def station(self, scenario, **kwargs):
        station = FaultInjectedStation(
            scenario=scenario, v11=True, v11_concurrent=True, jitter=0.004, seed=113,
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
            ignore_done=True, **kwargs,
        )
        self.addCleanup(station.close)
        reset_episode(station, 113)
        return station

    def start_without_cameras(self):
        patches = {
            "rgb_render_options": lambda *args: None,
            "rgb_renderer": lambda *args: nullcontext(),
            "observe": lambda station, *args: {"step": int(station.timestep)},
        }
        for name, replacement in patches.items():
            patcher = patch(f"simulation.agentic.episode.{name}", replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_stall_recovery_from_initial_corner(self):
        station = self.station("nominal", offset_xy=(0.018, 0.018))
        self.start_without_cameras()
        episode = Episode(station, FrozenPolicy(station), history_size=2)
        result = episode.run(MockPlanner())
        self.assertTrue(result["process_success"], result["recovery_trace"])
        self.assertEqual(result["watchdog_events"][0]["reason"], "milestone_stall")
        self.assertEqual(result["llm_calls"], 0)
        self.assertGreater(result["collisions"]["physics_samples"], result["steps"])

    def test_real_fault_recovery_primitives(self):
        for scenario in ("no_cap", "sticky_cap_cycle", "drain_stall"):
            with self.subTest(scenario=scenario):
                station = self.station(scenario)
                episode = Episode(station, None, history_size=2)
                self.assertTrue(episode.recover(MockPlanner(), 12))
                self.assertTrue(episode.state()["process_success"], episode.events)
                tool = {"sticky_cap_cycle": "uncap_bottle", "drain_stall": "drain_bottle",
                        "no_cap": "uncap_bottle"}[scenario]
                attempts = [event for event in episode.events if event["tool"] == tool]
                self.assertEqual(len(attempts), 0 if scenario == "no_cap" else 2)

    def test_budget_and_refresh_after_held_bottle_handoff(self):
        station = self.station("nominal")
        self.start_without_cameras()
        policy = FrozenPolicy(station)
        episode = Episode(station, policy, history_size=2, horizon=100)
        episode.run_dp(4, guarded=False)
        script = RecoveryScript(station, episode.step)
        self.assertTrue(script.grasp_neck())
        self.assertTrue(holding_bottle(station))
        script = RecoveryScript(station, episode.step)
        self.assertGreater(script.grips[0], 0)
        for arm in range(2):
            np.testing.assert_allclose(script.orientations[arm].as_matrix(),
                                       station.hand_rotation(arm).as_matrix())
        step = episode.steps
        episode.run_dp(150, guarded=False)
        self.assertEqual(policy.starts, 2)
        self.assertEqual(policy.observations[4], [step, step])
        self.assertTrue(holding_bottle(station))
        self.assertEqual(episode.steps, 100)
        self.assertEqual(station.timestep, 100)

    def test_recover_a_partially_full_bottle_from_bin(self):
        station = self.station("no_cap")
        station.sim.data.set_joint_qpos(
            station.bottle.joints[0], np.r_[RECOVERY + [0, 0, 0.003], [1, 0, 0, 0]],
        )
        station.sim.forward()
        station.fixture_loaded = station.retrieved = True
        station.collected, station.remaining = 0.45, 0.55
        episode = Episode(station, None, history_size=2)
        script = RecoveryScript(station, episode.step)
        script.wait(15)
        self.assertTrue(episode.state()["bin_success"])
        episode.recover(MockPlanner(), 12)
        self.assertTrue(episode.state()["process_success"], episode.events)
        self.assertEqual(episode.events[0]["tool"], "recover_bottle_from_bin")
