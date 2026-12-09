"""Stress-probe full-workflow V11 policies under OOD offsets and process faults."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

import numpy as np

from .eval_v11_joint import JointEvaluationStation, reset_episode, rollout, validate_policy
from .dual_arm_station import v11_opener_kwargs
from .pipeline import Video, positive_int
from .station import CAP_SEAT, INFEED

SCENARIOS = ("nominal", "sticky_cap", "infeed_bump", "no_cap", "drain_stall", "sticky_cap_cycle")
EXPERT_CONTACT_EXEMPTIONS = (
    frozenset(("drain_y_-1", "robot0_link7_collision")),
    frozenset(("robot0_link6_collision", "fixed_mount0_pedestal_col")),
)
OFFTABLE_CAP_XYZ = np.array([1.5, 1.5, 0.004])


class FaultInjectedStation(JointEvaluationStation):
    """Evaluate closed-loop recovery against deterministic spatial offsets and process faults."""

    def __init__(self, scenario="nominal", offset_xy=None, bump_xy=(0.015, 0.010),
                 bump_step=15, **kwargs):
        if scenario not in SCENARIOS:
            raise ValueError(f"unsupported stress scenario: {scenario}")
        self.scenario = scenario
        self.offset_xy = None if offset_xy is None else np.asarray(offset_xy, dtype=float)
        self.bump_xy = np.asarray(bump_xy, dtype=float)
        self.bump_step = int(bump_step)
        self.fault_events = []
        self._sticky_failures_left = 0
        self._sticky_waiting_for_clearance = False
        self._bump_applied = False
        self._drain_phase = "active"
        super().__init__(**kwargs)

    def _reset_internal(self):
        super()._reset_internal()
        self.fault_events = []
        self._sticky_failures_left = int(self.scenario in ("sticky_cap", "sticky_cap_cycle"))
        self._sticky_waiting_for_clearance = False
        self._bump_applied = False
        self._drain_phase = "active"
        if not self.deterministic_reset:
            if self.offset_xy is not None:
                initial = INFEED + np.r_[self.offset_xy, 0.002]
                self.sim.data.set_joint_qpos(self.bottle.joints[0], np.r_[initial, [1, 0, 0, 0]])
                self.sim.data.set_joint_qpos(self.cap.joints[0], np.r_[initial + CAP_SEAT, [1, 0, 0, 0]])
                self.sim.forward()
            if self.scenario == "no_cap":
                self.sim.data.set_joint_qpos(self.cap.joints[0], np.r_[OFFTABLE_CAP_XYZ, [1, 0, 0, 0]])
                self.sim.data.eq_active[self.cap_seal] = False
                self.opened = True
                self.cap_grasped = False
                self.fault_events.append(dict(step=0, event="no_cap_incoming"))
                self.sim.forward()

    def _update_simple_opening(self):
        if self._sticky_waiting_for_clearance:
            offset = self.hand_pos(self.cap_arm) - self.cap_pos
            if offset[2] < 0.04 and np.linalg.norm(offset[:2]) < 0.06:
                return
            self._sticky_waiting_for_clearance = False
            self._sticky_failures_left = 0
            self.previous_opener_height = self.press_height = None
            self.fault_events.append(dict(step=int(self.timestep), event="sticky_cap_cycle_cleared"))
            return
        if self._sticky_failures_left <= 0:
            super()._update_simple_opening()
            return
        was_sealed = bool(self.sim.data.eq_active[self.cap_seal])
        super()._update_simple_opening()
        if was_sealed and not bool(self.sim.data.eq_active[self.cap_seal]):
            self.sim.data.eq_active[self.cap_hold] = False
            self.sim.data.eq_active[self.cap_seal] = True
            self.cap_grasped = False
            self.opened = False
            self.press_height = None
            if self.scenario == "sticky_cap_cycle":
                self._sticky_waiting_for_clearance = True
                event = "sticky_cap_cycle_rejected_first_lift"
            else:
                self._sticky_failures_left -= 1
                event = "sticky_cap_rejected_first_lift"
            self.fault_events.append(dict(step=int(self.timestep), event=event))

    def _apply_infeed_bump(self):
        eq = self.sim.data.eq_active
        next_step = int(self.timestep) + 1
        if self._bump_applied or next_step != self.bump_step or eq[self.arm_hold] or self.fixture_loaded:
            return
        bottle_qpos = np.array(self.sim.data.get_joint_qpos(self.bottle.joints[0]), dtype=float)
        cap_qpos = np.array(self.sim.data.get_joint_qpos(self.cap.joints[0]), dtype=float)
        bottle_qpos[:2] += self.bump_xy
        cap_qpos[:2] += self.bump_xy
        self.sim.data.set_joint_qpos(self.bottle.joints[0], bottle_qpos)
        self.sim.data.set_joint_qpos(self.cap.joints[0], cap_qpos)
        self.sim.forward()
        self._bump_applied = True
        self.fault_events.append(dict(step=next_step, event="infeed_bump", delta_xy=self.bump_xy.tolist()))

    def step(self, action):
        if self.scenario == "infeed_bump":
            self._apply_infeed_bump()
        return super().step(action)

    def _post_action(self, action):
        if self.scenario != "drain_stall":
            return super()._post_action(action)
        prev_remaining, prev_collected = self.remaining, self.collected
        result = super()._post_action(action)
        if self._drain_phase == "active" and self.collected > 0.45:
            excess = self.collected - 0.45
            self.collected = 0.45
            self.remaining = min(1.0, self.remaining + excess)
            self._drain_phase = "stalled"
            self.fault_events.append(dict(step=int(self.timestep), event="drain_stalled_at_45pct"))
        elif self._drain_phase == "stalled":
            if self.upright >= 0.75:
                self._drain_phase = "cleared"
                self.fault_events.append(dict(step=int(self.timestep), event="drain_stall_cleared_on_upright"))
            else:
                self.remaining, self.collected = prev_remaining, prev_collected
        return result


def summarize_expert_exemptions(result):
    other_contacts = [
        pair for pair in result["collisions"]["pairs"]
        if frozenset(pair["geoms"]) not in EXPERT_CONTACT_EXEMPTIONS
    ]
    exempt_collision_free = not other_contacts
    return dict(
        expert_exempt_collision_free=exempt_collision_free,
        expert_exempt_success=bool(result["bin_success"] and exempt_collision_free),
        other_contacts=other_contacts,
    )


def resolve_video_paths(episodes, seed_start, video, video_dir):
    if video_dir is not None:
        return [video_dir / f"seed{seed}.mp4" for seed in range(seed_start, seed_start + episodes)]
    paths = [None] * episodes
    paths[0] = video
    return paths


def run_case(policy, checkpoint_path, opener, history_size, device, case_spec, output_path, video_paths):
    """Run one stress-test configuration and flush JSON results after each episode."""
    import torch

    scenario = case_spec.get("scenario", "nominal")
    episodes = int(case_spec.get("episodes", 3))
    horizon = int(case_spec.get("horizon", 1500))
    settle_steps = int(case_spec.get("settle_steps", 10))
    seed_start = int(case_spec.get("seed", 113))
    jitter = float(case_spec.get("jitter", 0.004))
    offset_xy = case_spec.get("offset_xy")
    bump_xy = tuple(case_spec.get("bump_xy", (0.015, 0.010)))
    bump_step = int(case_spec.get("bump_step", 15))

    if len(video_paths) != episodes:
        raise ValueError("video_paths length must match episodes")
    if output_path.exists() or any(path.exists() for path in video_paths if path is not None):
        raise ValueError(f"output paths already exist for {output_path}")

    report = dict(
        name=case_spec.get("name", scenario),
        checkpoint=str(checkpoint_path),
        device=str(device),
        opener=next(iter(opener), "v11"),
        scenario=scenario,
        jitter_m=jitter,
        offset_xy_m=list(offset_xy) if offset_xy is not None else None,
        bump_xy_m=list(bump_xy) if scenario == "infeed_bump" else None,
        bump_step=bump_step if scenario == "infeed_bump" else None,
        horizon=horizon,
        settle_steps=settle_steps,
        requested_episodes=episodes,
        completed=False,
        episodes=[],
        successes=0,
        bin_successes=0,
        process_successes=0,
        collision_free_episodes=0,
        expert_exempt_collision_free_episodes=0,
        expert_exempt_successes=0,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as output, torch.inference_mode():
        for i, video_path in enumerate(video_paths):
            seed = seed_start + i
            torch.manual_seed(seed)
            station = FaultInjectedStation(
                scenario=scenario,
                offset_xy=offset_xy,
                bump_xy=bump_xy,
                bump_step=bump_step,
                v11=True,
                seed=seed,
                jitter=jitter,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                ignore_done=True,
                **opener,
            )
            try:
                reset_episode(station, seed)
                started = time.monotonic()
                with ExitStack() as stack:
                    video = stack.enter_context(Video(video_path, station)) if video_path else None
                    result = rollout(station, policy, horizon, history_size, settle_steps, video)
                elapsed_s = round(time.monotonic() - started, 2)
                result = dict(
                    seed=seed,
                    elapsed_s=elapsed_s,
                    fault_events=list(station.fault_events),
                    **result,
                    **summarize_expert_exemptions(result),
                )
                report["episodes"].append(result)
                report["successes"] += int(result["success"])
                report["bin_successes"] += int(result["bin_success"])
                report["process_successes"] += int(result["process_success"])
                report["collision_free_episodes"] += int(result["collision_free"])
                report["expert_exempt_collision_free_episodes"] += int(result["expert_exempt_collision_free"])
                report["expert_exempt_successes"] += int(result["expert_exempt_success"])
                report["completed"] = len(report["episodes"]) == episodes
                output.seek(0)
                json.dump(report, output, indent=2)
                output.write("\n")
                output.truncate()
                output.flush()
                print(json.dumps(dict(case=report["name"], **result)), flush=True)
            finally:
                station.close()
    return report


def summarize_case_report(report):
    episodes = report["episodes"]
    return dict(
        name=report["name"],
        scenario=report["scenario"],
        jitter_m=report["jitter_m"],
        offset_xy_m=report["offset_xy_m"],
        episodes=len(episodes),
        fixture_loaded=sum(int(ep["fixture_loaded"]) for ep in episodes),
        opened=sum(int(ep["opened"]) for ep in episodes),
        liquid_recovery_success=sum(int(ep["collected"] >= 0.95) for ep in episodes),
        bin_successes=report["bin_successes"],
        process_successes=report["process_successes"],
        expert_exempt_successes=report["expert_exempt_successes"],
        collision_free_episodes=report["collision_free_episodes"],
        expert_exempt_collision_free_episodes=report["expert_exempt_collision_free_episodes"],
        total_elapsed_s=round(sum(ep["elapsed_s"] for ep in episodes), 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="JSON output for single-case runs")
    parser.add_argument("--suite", type=Path, help="JSON list of case definitions for batch stress runs")
    parser.add_argument("--suite-dir", type=Path, help="output directory for --suite results")
    videos = parser.add_mutually_exclusive_group()
    videos.add_argument("--video", type=Path, help="record the first episode (single-case mode)")
    videos.add_argument("--video-dir", type=Path, help="record every episode as seed<seed>.mp4 (single-case mode)")
    parser.add_argument("--record-first", action="store_true",
                        help="in --suite mode, record seed<first>.mp4 for each case")
    parser.add_argument("--scenario", choices=SCENARIOS, default="nominal")
    parser.add_argument("--episodes", type=positive_int, default=3)
    parser.add_argument("--horizon", type=positive_int, default=1500)
    parser.add_argument("--settle-steps", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--jitter", type=float, default=0.004)
    parser.add_argument("--offset-xy", nargs=2, type=float, metavar=("DX", "DY"),
                        help="override random jitter with fixed initial XY offset from infeed center (m)")
    parser.add_argument("--bump-xy", nargs=2, type=float, default=(0.015, 0.010), metavar=("DX", "DY"),
                        help="horizontal displacement applied during infeed_bump scenario (m)")
    parser.add_argument("--bump-step", type=positive_int, default=15)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.suite is not None:
        if args.suite_dir is None:
            parser.error("--suite requires --suite-dir")
        if args.output is not None or args.video is not None or args.video_dir is not None:
            parser.error("--suite cannot be combined with --output, --video, or --video-dir")
        cases = json.loads(args.suite.read_text())
        if not isinstance(cases, list) or not cases:
            parser.error("--suite JSON must be a non-empty list")
        summary_path = args.suite_dir / "suite_summary.json"
        if summary_path.exists():
            parser.error(f"suite summary already exists: {summary_path}")
    else:
        if args.output is None:
            parser.error("--output is required unless --suite is passed")
        if not np.isfinite(args.jitter) or args.jitter < 0:
            parser.error("--jitter must be finite and nonnegative")
        if args.offset_xy is not None and not np.all(np.isfinite(args.offset_xy)):
            parser.error("--offset-xy must be finite")
        if args.settle_steps > args.horizon:
            parser.error("--settle-steps must not exceed --horizon")
        single_videos = resolve_video_paths(args.episodes, args.seed, args.video, args.video_dir)
        if args.output.exists() or any(path.exists() for path in single_videos if path is not None):
            parser.error("output paths must be new")
        if any(path.resolve() == args.output.resolve() for path in single_videos if path is not None):
            parser.error("JSON and video paths must differ")

    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from robomimic.utils.file_utils import policy_from_checkpoint

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run with GPU access or pass --device cpu")
    torch.set_num_threads(2)
    checkpoint_path = args.checkpoint.resolve(strict=True)
    policy, checkpoint = policy_from_checkpoint(ckpt_path=str(checkpoint_path), device=device)
    opener = v11_opener_kwargs(checkpoint["env_metadata"]["env_kwargs"])
    try:
        history_size = validate_policy(policy, bool(opener))
    except ValueError as error:
        parser.error(str(error))

    if args.suite is None:
        case_spec = dict(
            name=args.scenario,
            scenario=args.scenario,
            episodes=args.episodes,
            horizon=args.horizon,
            settle_steps=args.settle_steps,
            seed=args.seed,
            jitter=args.jitter,
            offset_xy=list(args.offset_xy) if args.offset_xy is not None else None,
            bump_xy=list(args.bump_xy),
            bump_step=args.bump_step,
        )
        run_case(policy, checkpoint_path, opener, history_size, device, case_spec, args.output, single_videos)
        return

    args.suite_dir.mkdir(parents=True, exist_ok=True)
    suite_report = dict(
        checkpoint=str(checkpoint_path),
        device=str(device),
        opener=next(iter(opener), "v11"),
        completed=False,
        cases=[],
    )
    for case_spec in cases:
        name = case_spec["name"]
        case_dir = args.suite_dir / name
        output_path = case_dir / "result.json"
        video = (case_dir / f"seed{int(case_spec.get('seed', 113))}.mp4") if args.record_first else None
        video_paths = resolve_video_paths(int(case_spec.get("episodes", 3)), int(case_spec.get("seed", 113)), video, None)
        report = run_case(policy, checkpoint_path, opener, history_size, device, case_spec, output_path, video_paths)
        suite_report["cases"].append(summarize_case_report(report))
        suite_report["completed"] = len(suite_report["cases"]) == len(cases)
        summary_path.write_text(json.dumps(suite_report, indent=2) + "\n")


if __name__ == "__main__":
    main()
