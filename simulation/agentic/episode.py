"""Run DP and recovery against one clock, settling rule and collision monitor."""

from collections import Counter, deque
from contextlib import ExitStack
import json

import numpy as np

from ..collect_v11 import rgb_render_options, rgb_renderer
from ..dual_arm_station import V11_RGB_CAMERAS
from ..eval_v11 import observe
from ..eval_v11_joint import released_in_bin
from ..probe_v11_stress import summarize_expert_exemptions
from .planner import PlannerError, SYSTEM_PROMPT, TOOL_DESCRIPTIONS, planner_stats
from .primitives import RecoveryScript
from .state import DPWatchdog, observe_station_state


class BudgetExhausted(Exception):
    pass


class Episode:
    def __init__(self, station, policy, history_size, horizon=1500, settle_steps=10, video=None):
        self.station = station
        self.policy = policy
        self.history_size = history_size
        self.horizon = horizon
        self.settle_steps = settle_steps
        self.video = video
        self.initial_bottle_xyz = station.bottle_pos.tolist()
        self.steps = self.stable_steps = 0
        self.last_fault = None
        self.triggers = []
        self.events = []
        self.stats = planner_stats()

    @property
    def placed(self):
        return self.stable_steps >= self.settle_steps

    def state(self):
        return observe_station_state(
            self.station, self.steps, self.horizon, self.placed, self.last_fault,
        )

    def step(self, action):
        if self.steps >= self.horizon:
            raise BudgetExhausted
        self.station.step(action)
        self.steps += 1
        self.stable_steps = self.stable_steps + 1 if released_in_bin(self.station, action) else 0
        if self.video:
            self.video.capture()

    def run_dp(self, max_steps, guarded=True):
        self.policy.start_episode()
        watchdog = DPWatchdog(self.station, self.steps) if guarded else None
        stop_at = min(self.steps + max_steps, self.horizon)
        with ExitStack() as stack:
            model = self.station.sim.model._model
            # Allocate RGB renderers without reducing the already-open video framebuffer.
            video_size = (model.vis.global_.offwidth, model.vis.global_.offheight)
            options = rgb_render_options(model)
            renderers = {size: stack.enter_context(rgb_renderer(model, size))
                         for size in set(V11_RGB_CAMERAS.values())}
            model.vis.global_.offwidth, model.vis.global_.offheight = video_size
            frame = observe(self.station, renderers, options)
            history = deque([frame] * self.history_size, maxlen=self.history_size)
            while self.steps < stop_at:
                batch = {key: np.stack([obs[key] for obs in history]) for key in frame}
                self.step(np.asarray(self.policy(batch), dtype=float))
                if self.placed and (not guarded or self.station._check_success()):
                    return "placed"
                if watchdog:
                    reason = watchdog.update(self.station, self.steps, self.horizon)
                    if reason:
                        self.last_fault = reason
                        self.triggers.append(dict(reason=reason, state=self.state()))
                        return reason
                if self.steps < stop_at:
                    history.append(observe(self.station, renderers, options))
        return "step_budget" if self.steps >= self.horizon else "dp_segment_limit"

    def execute_tool(self, call):
        try:
            function = call["function"]
            name = function["name"]
            args = json.loads(function["arguments"])
        except (KeyError, TypeError, ValueError):
            return "invalid_tool_call"
        if not isinstance(name, str) or name not in TOOL_DESCRIPTIONS or not isinstance(args, dict):
            return "invalid_tool_call"
        if name == "run_dp_policy":
            max_steps = args.get("max_steps", 1150)
            if set(args) - {"max_steps"} or type(max_steps) is not int or not 1 <= max_steps <= 1150:
                return "invalid_tool_arguments"
            return self.run_dp(max_steps)
        if args:
            return "invalid_tool_arguments"
        if name == "get_station_state":
            return "observed"
        if name == "finish_episode":
            return "planner_finished"
        return getattr(RecoveryScript(self.station, self.step), name)()

    def recover(self, planner, max_turns):
        messages = [dict(role="system", content=SYSTEM_PROMPT),
                    dict(role="user", content=json.dumps(self.state()))]
        no_progress = Counter()
        for _ in range(max_turns):
            if self.steps >= self.horizon:
                return "step_budget"
            message = planner.plan(messages, self.state(), self.stats)
            calls = message.get("tool_calls")
            if not calls:
                self.events.append(dict(step=self.steps, diagnosis=message.get("content")))
                no_progress["missing_tool"] += 1
                if no_progress["missing_tool"] >= 2:
                    return "planner_no_tool"
                messages.extend([message, dict(role="user", content="Select one registered tool now.")])
                continue
            if not isinstance(calls, list) or any(
                not isinstance(call, dict) or not isinstance(call.get("id"), str) for call in calls
            ):
                raise PlannerError("Invalid DeepSeek tool-call IDs")
            messages.append(message)
            before = self.state()
            for i, call in enumerate(calls):
                start = self.steps
                function = call.get("function")
                name = function.get("name") if isinstance(function, dict) else None
                try:
                    status = self.execute_tool(call) if i == 0 else "use_one_tool_per_turn"
                except BudgetExhausted:
                    status = "step_budget"
                after = self.state()
                messages.append(dict(role="tool", tool_call_id=call["id"],
                                     content=json.dumps(dict(status=status, state=after))))
                self.events.append(dict(tool=name, start_step=start, end_step=self.steps, status=status,
                                        diagnosis=message.get("content") if i == 0 else None, state=after))
                if after["process_success"] or status in ("planner_finished", "step_budget"):
                    return status
                if i == 0 and isinstance(name, str):
                    progress_keys = ("fixture_loaded", "opened", "cap_held", "arm0_holding_bottle",
                                     "liquid_collected", "in_trash")
                    if any(before[k] != after[k] for k in progress_keys):
                        no_progress.clear()
                    else:
                        no_progress[name] += 1
                        if no_progress[name] >= 3:
                            return "repeated_tool_without_progress"
        return "planner_turn_limit"

    def run(self, planner=None, max_turns=12):
        if self.video:
            self.video.capture()
        hybrid = planner is not None
        error = None
        reason = self.run_dp(self.horizon, guarded=hybrid)
        if hybrid and not self.state()["process_success"]:
            try:
                reason = self.recover(planner, max_turns)
            except PlannerError as exc:
                reason = "planner_error"
                error = str(exc)

        s = self.station
        collisions = s.collision_monitor.report()
        process_success = self.state()["process_success"]
        result = dict(
            initial_bottle_xyz=self.initial_bottle_xyz, final_bottle_xyz=s.bottle_pos.tolist(),
            process_success=process_success, fixture_loaded=bool(s.fixture_loaded), opened=bool(s.opened),
            retrieved=bool(s.retrieved), liquid_recovery_success=bool(s.collected >= 0.95),
            collected=float(s.collected), remaining=float(s.remaining),
            spilled=max(0.0, float(1 - s.remaining - s.collected)),
            bin_success=self.placed, bin_stable_steps=self.stable_steps, steps=self.steps,
            collisions=collisions, collision_free=collisions["collision_free"],
            success=self.placed and collisions["collision_free"],
            termination_reason=reason, planner_error=error, fault_events=list(s.fault_events),
            watchdog_triggers=len(self.triggers), watchdog_events=self.triggers, recovery_trace=self.events,
            **self.stats,
        )
        result.update(summarize_expert_exemptions(result))
        return result
