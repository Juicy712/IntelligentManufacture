"""Drive one v3 episode and keep the task scorer outside the agent loop."""

from collections import deque
from contextlib import ExitStack
import json

import mujoco
import numpy as np

from ..agentic.episode import BudgetExhausted
from ..agentic.planner import PlannerError, planner_stats
from ..agentic_v2.episode import score_episode
from ..collect_v11 import proprioception, rgb_render_options, rgb_renderer
from ..dual_arm_station import V11_RGB_CAMERAS
from ..eval_v11 import observe
from ..eval_v11_joint import released_in_bin
from .controller import StallWindow, WaypointController
from .observation import RENDER_SIZE, append_observation, render_agent_observation
from .planner import SYSTEM_PROMPT


DEFAULT_DP_MAX_STEPS = 1500
MIN_DP_STEPS = 80
MAX_DP_STEPS = 2500


class ProcessCompleted(Exception):
    """Stop the current tool at the first step that passes the private scorer."""


class EpisodeScorer:
    def __init__(self, station):
        self.station = station
        self.initial_bottle_xyz = station.bottle_pos.tolist()
        self.stable_steps = 0
        self.steps = 0
        self.events = []
        self.stats = planner_stats()

    @property
    def placed(self):
        return self.stable_steps >= 10

    def sample(self, action):
        self.steps += 1
        self.stable_steps = self.stable_steps + 1 if released_in_bin(self.station, action) else 0


class RobotUseEpisode:
    def __init__(self, station, policy, history_size, horizon=2500, video=None):
        self.station = station
        self.policy = policy
        self.history_size = history_size
        self.horizon = horizon
        self.video = video
        self.steps = 0
        self.grip_command = -1.0
        self.dp_history = None
        self.stall_window = StallWindow()
        self.scorer = EpisodeScorer(station)

    def step(self, action):
        if self.steps >= self.horizon:
            raise BudgetExhausted
        self.station.step(action)
        self.steps += 1
        self.grip_command = float(action[6])
        self.scorer.sample(action)
        if self.video:
            self.video.capture()
        if self.scorer.placed and self.station._check_success():
            raise ProcessCompleted

    def run_dp_segment(self, max_steps, renderers, options):
        start = self.steps
        if start >= self.horizon:
            return dict(status="step_budget", steps_used=0)
        if self.dp_history is None:
            self.policy.start_episode()
            frame = observe(self.station, renderers, options)
            self.dp_history = deque([frame] * self.history_size, maxlen=self.history_size)
        status = "dp_steps_completed"
        motion = {}
        for _ in range(min(max_steps, self.horizon - start)):
            batch = {key: np.stack([frame[key] for frame in self.dp_history]) for key in self.dp_history[0]}
            self.step(np.asarray(self.policy(batch), dtype=float))
            motion = self.stall_window.sample(proprioception(self.station))
            if self.steps == self.horizon:
                status = "step_budget"
                break
            self.dp_history.append(observe(self.station, renderers, options))
            if motion["stalled"]:
                status = f"dp_stalled_{motion['stall_type']}"
                self.stall_window.reset()
                break
        motion.pop("stalled", None)
        motion.pop("stall_type", None)
        return dict(status=status, steps_used=self.steps - start, **motion)

    def move_arm_waypoints(self, arm, specs):
        start = self.steps
        controller = WaypointController(self.station, self.step, self.grip_command)
        status = "waypoints_completed"
        try:
            controller.move_arm_waypoints(arm, specs)
        except BudgetExhausted:
            status = "step_budget"
        finally:
            if self.steps != start:
                self.dp_history = None
                self.stall_window.reset()
        if self.steps == self.horizon:
            status = "step_budget"
        return dict(status=status, steps_used=self.steps - start,
                    final_eef_pos=self.station.hand_pos(arm).round(5).tolist())

    def execute(self, name, arguments, renderers, options):
        try:
            args = json.loads(arguments)
        except (TypeError, ValueError):
            return dict(status="invalid_tool_arguments", error="arguments must be a JSON object")
        if not isinstance(args, dict):
            return dict(status="invalid_tool_arguments", error="arguments must be a JSON object")
        if name == "run_dp_policy":
            if not (args.keys() <= {"max_steps"}):
                return dict(status="invalid_tool_arguments", error="only optional max_steps is accepted")
            max_steps = args.get("max_steps", DEFAULT_DP_MAX_STEPS)
            if type(max_steps) is int and MIN_DP_STEPS <= max_steps <= MAX_DP_STEPS:
                return self.run_dp_segment(max_steps, renderers, options)
            return dict(
                status="invalid_tool_arguments",
                error=f"max_steps must be an integer in [{MIN_DP_STEPS}, {MAX_DP_STEPS}]",
            )
        if name == "move_arm_waypoints" and args.keys() == {"arm", "waypoints"}:
            try:
                return self.move_arm_waypoints(args["arm"], args["waypoints"])
            except ValueError as error:
                return dict(status="invalid_tool_arguments", error=str(error))
        if name == "finish_episode" and args.keys() == {"reason"} and isinstance(args["reason"], str):
            if args["reason"].strip():
                return dict(status="agent_finished", reason=args["reason"])
        return dict(status="invalid_tool_call", error="use one of the three tools with its declared arguments")

    def run_agent(self, planner, max_turns, image_dir):
        if self.video:
            self.video.capture()
        model = self.station.sim.model._model
        old_size = model.vis.global_.offwidth, model.vis.global_.offheight
        error = None
        with ExitStack() as stack:
            try:
                options = rgb_render_options(model)
                dp_renderers = {size: stack.enter_context(rgb_renderer(model, size))
                                for size in set(V11_RGB_CAMERAS.values())}
                width, height = RENDER_SIZE
                model.vis.global_.offwidth, model.vis.global_.offheight = width, height
                camera = stack.enter_context(mujoco.Renderer(model, height=height, width=width))
                camera.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            finally:
                model.vis.global_.offwidth, model.vis.global_.offheight = old_size
            try:
                reason = self.control(planner, max_turns, image_dir, camera, dp_renderers, options)
            except PlannerError as exc:
                reason, error = "planner_error", str(exc)
        return score_episode(self.scorer, reason, error)

    def control(self, planner, max_turns, image_dir, camera, dp_renderers, options):
        messages = [dict(role="system", content=SYSTEM_PROMPT)]
        if image_dir is not None:
            image_dir.mkdir(parents=True, exist_ok=True)
        for turn in range(1, max_turns + 1):
            jpeg = render_agent_observation(self.station, camera, options)
            if image_dir is not None:
                (image_dir / f"turn{turn:04d}_step{self.steps:04d}.jpg").write_bytes(jpeg)
            measured = append_observation(messages, self.station, self.steps, self.horizon, jpeg)
            message = planner.plan(messages, self.scorer.stats)
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list) or any(
                not isinstance(call, dict) or not isinstance(call.get("id"), str) for call in calls
            ):
                raise PlannerError("Invalid tool-call envelope")
            start = self.steps
            name, arguments = None, None
            result = dict(status="no_tool_requested")
            if calls:
                messages.append(message)
                function = calls[0].get("function")
                if isinstance(function, dict):
                    name, arguments = function.get("name"), function.get("arguments")
                try:
                    result = self.execute(name, arguments, dp_renderers, options)
                except ProcessCompleted:
                    result = dict(status="process_complete", steps_used=self.steps - start)
                else:
                    for index, call in enumerate(calls):
                        feedback = result if index == 0 else dict(status="use_one_tool_per_turn")
                        messages.append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(feedback)))
            else:
                if message.get("content"):
                    messages.append(message)
                messages.append(dict(role="user", content="Call exactly one tool now with minimal explanation."))
            status = result["status"]
            self.scorer.events.append(dict(turn=turn, tool=name, arguments=arguments, start_step=start,
                                           end_step=self.steps, proprioception=measured, status=status,
                                           feedback=result, diagnosis=message.get("content")))
            print(f"Agent turn {turn}: {name or 'no tool'} [{start} → {self.steps}] {status}", flush=True)
            if status in ("agent_finished", "process_complete"):
                return status
            if self.steps >= self.horizon:
                return "step_budget"
        return "agent_turn_limit"
