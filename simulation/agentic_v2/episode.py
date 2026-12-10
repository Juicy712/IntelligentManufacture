"""Observation, tool execution and private episode scoring."""

from collections import deque
from contextlib import ExitStack
import json

import mujoco
import numpy as np

from ..agentic.episode import BudgetExhausted, Episode
from ..agentic.planner import PlannerError
from ..collect_v11 import rgb_render_options, rgb_renderer
from ..dual_arm_station import V11_RGB_CAMERAS
from ..eval_v11 import observe
from ..probe_v11_stress import summarize_expert_exemptions
from .observation import RENDER_SIZE, append_observation, render_agent_observation
from .planner import SYSTEM_PROMPT, TOOL_DESCRIPTIONS
from .primitives import RobotUseScript


class RobotUseEpisode(Episode):
    """Reuse the step counter, bin settling counter and collision sampling."""

    def run_dp_segment(self, steps, renderers, options):
        self.policy.start_episode()
        end = min(self.steps + steps, self.horizon)
        frame = observe(self.station, renderers, options)
        history = deque([frame] * self.history_size, maxlen=self.history_size)
        while self.steps < end:
            batch = {key: np.stack([sample[key] for sample in history]) for key in frame}
            self.step(np.asarray(self.policy(batch), dtype=float))
            if self.steps < end:
                history.append(observe(self.station, renderers, options))
        return "dp_steps_completed"

    def execute_action(self, call, dp_renderers, options):
        try:
            function = call["function"]
            name = function["name"]
            args = json.loads(function["arguments"])
        except (KeyError, TypeError, ValueError):
            return "invalid_tool_call"
        if not isinstance(name, str) or name not in TOOL_DESCRIPTIONS or not isinstance(args, dict):
            return "invalid_tool_call"
        if name == "run_dp_policy":
            steps = args.get("steps", 250)
            if set(args) - {"steps"} or type(steps) is not int or not 50 <= steps <= 450:
                return "invalid_tool_arguments"
            return self.run_dp_segment(steps, dp_renderers, options)
        if args:
            return "invalid_tool_arguments"
        if name == "finish_episode":
            return "agent_finished"
        return motion_feedback(getattr(RobotUseScript(self.station, self.step), name)())

    def run_agent(self, planner, max_turns, image_dir):
        if self.video:
            self.video.capture()
        model = self.station.sim.model._model
        old_size = model.vis.global_.offwidth, model.vis.global_.offheight
        error = None
        with ExitStack() as stack:
            try:
                options = rgb_render_options(model)
                dp_renderers = {
                    size: stack.enter_context(rgb_renderer(model, size))
                    for size in set(V11_RGB_CAMERAS.values())
                }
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
        return score_episode(self, reason, error)

    def control(self, planner, max_turns, image_dir, camera, dp_renderers, options):
        messages = [dict(role="system", content=SYSTEM_PROMPT)]
        for turn in range(1, max_turns + 1):
            jpeg = render_agent_observation(self.station, camera, options)
            if image_dir is not None:
                image_dir.mkdir(parents=True, exist_ok=True)
                (image_dir / f"turn{turn:02d}_step{self.steps:04d}.jpg").write_bytes(jpeg)
            proprioception = append_observation(messages, self.station, self.steps, self.horizon, jpeg)
            message = planner.plan(messages, self.stats)
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list) or any(
                not isinstance(call, dict) or not isinstance(call.get("id"), str) for call in calls
            ):
                raise PlannerError("Invalid tool-call envelope")
            start = self.steps
            status = "no_tool_requested"
            name = arguments = None
            if calls:
                function = calls[0].get("function")
                if isinstance(function, dict):
                    name, arguments = function.get("name"), function.get("arguments")
                try:
                    status = self.execute_action(calls[0], dp_renderers, options)
                except BudgetExhausted:
                    status = "step_budget"
                for index, call in enumerate(calls):
                    messages.append(dict(role="tool", tool_call_id=call["id"],
                                         content=status if index == 0 else "use_one_tool_per_turn"))
            self.events.append(dict(turn=turn, tool=name, arguments=arguments, start_step=start, end_step=self.steps,
                                    proprioception=proprioception, status=status, diagnosis=message.get("content")))
            print(f"Agent turn {turn}: {name or 'no tool'} [{start} → {self.steps}] {status}", flush=True)
            if status == "agent_finished":
                return status
            if self.steps >= self.horizon:
                return "step_budget"
        return "agent_turn_limit"


def motion_feedback(status):
    if "alignment_failed" in status:
        return "alignment_timeout"
    if status.startswith("requires_"):
        return "motion_unavailable"
    if status in {"loaded", "opened", "retrieved", "drained", "placed", "parked", "bin_settle",
                  "already_loaded", "already_holding", "already_drained", "skipped_already_opened"}:
        return "motion_completed"
    return "motion_failed"


def score_episode(episode, reason, error):
    station = episode.station
    collisions = station.collision_monitor.report()
    result = dict(
        initial_bottle_xyz=episode.initial_bottle_xyz, final_bottle_xyz=station.bottle_pos.tolist(),
        process_success=bool(episode.placed and station._check_success()),
        fixture_loaded=bool(station.fixture_loaded), opened=bool(station.opened),
        retrieved=bool(station.retrieved), liquid_recovery_success=bool(station.collected >= 0.95),
        collected=float(station.collected), remaining=float(station.remaining),
        spilled=max(0.0, float(1 - station.remaining - station.collected)),
        bin_success=episode.placed, bin_stable_steps=episode.stable_steps, steps=episode.steps,
        collisions=collisions, collision_free=collisions["collision_free"],
        success=episode.placed and collisions["collision_free"], termination_reason=reason,
        planner_error=error, fault_events=list(station.fault_events),
        agent_turns=len(episode.events), agent_trace=episode.events,
        **episode.stats,
    )
    result.update(summarize_expert_exemptions(result))
    return result
