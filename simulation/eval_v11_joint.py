"""Evaluate a full-workflow V11 policy without scripted robot motions.

Success means no forbidden robot contacts and a released bottle resting in the
green bin for a continuous settling window. Opening and liquid recovery are
reported separately and do not gate this simplified endpoint criterion.
"""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path

import numpy as np

from .collect_v11 import rgb_render_options, rgb_renderer
from .dual_arm_station import DualArmBottleStation, V11_RESET_POST, V11_RGB_CAMERAS, v11_opener_kwargs
from .eval_v11 import observe
from .pipeline import Video, positive_int


class CollisionMonitor:
    """Inspect MuJoCo collision contacts, including internal physics substeps.

    Only intentional gripper/workpiece, opener/cap, opener reset and internal tool contacts are
    exempt. Collision-disabled visual geometry cannot be checked by this test.
    Counts refer to physics samples, not distinct impacts.
    """

    def __init__(self, station):
        self.station = station
        model = station.sim.model._model
        self.owners = {}
        self.tools = {}
        roots = [model.body(r.robot_model.root_body).id for r in station.robots]
        tool_roots = [model.body(r.gripper["right"].root_body).id for r in station.robots]
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            ancestors = set()
            while body:
                ancestors.add(body)
                body = int(model.body_parentid[body])
            for arm, root in enumerate(roots):
                if root in ancestors:
                    self.owners[geom] = arm
            for arm, root in enumerate(tool_roots):
                if root in ancestors:
                    self.tools[geom] = arm
        self.bottle = {model.geom(name).id for name in station.bottle.contact_geoms}
        self.cap = {model.geom(name).id for name in station.cap.contact_geoms}
        self.reset_contact = None
        if station.v11_passive and not station.v11_concurrent:
            self.reset_contact = (model.geom(station.release_lug).id, model.geom(V11_RESET_POST).id)
        self.events = {}
        self.samples = 0

    def forbidden(self, first, second):
        a, b = self.owners.get(first), self.owners.get(second)
        if a is None and b is None:
            return False
        if a is not None and b is not None:
            # Fingers and opener linkage have intentional internal contacts.
            return not (a == b and first in self.tools and second in self.tools)
        if a is None:
            first, second, a = second, first, b
        if a == 0 and self.tools.get(first) == 0 and second in self.bottle | self.cap:
            return False
        if a == 1 and self.tools.get(first) == 1 and second in self.cap:
            return False
        if (first, second) == self.reset_contact:
            return False
        return True

    def sample(self):
        station = self.station
        model, data = station.sim.model._model, station.sim.data._data
        self.samples += 1
        for contact in data.contact[:data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if contact.dist > 0 or contact.efc_address < 0 or not self.forbidden(first, second):
                continue
            pair = tuple(sorted((first, second)))
            if pair not in self.events:
                self.events[pair] = dict(
                    geoms=[model.geom(g).name or f"geom_{g}" for g in pair],
                    first_step=int(station.timestep), first_time_s=float(data.time),
                    contact_samples=0, max_penetration_m=0.0)
            event = self.events[pair]
            event["contact_samples"] += 1
            event["max_penetration_m"] = max(event["max_penetration_m"], float(-contact.dist))

    def report(self):
        return dict(collision_free=not self.events, physics_samples=self.samples,
                    pairs=list(self.events.values()))


class JointEvaluationStation(DualArmBottleStation):
    """Observe contacts after collision detection at each physics substep."""

    def __init__(self, **kwargs):
        self.collision_monitor = None
        super().__init__(**kwargs)

    def _pre_action(self, action, policy_step=False):
        if self.collision_monitor is not None:
            self.collision_monitor.sample()
        return super()._pre_action(action, policy_step)


def reset_episode(station, seed):
    # The parent robosuite constructor overwrites DualArmBottleStation.rng.
    # Seed immediately before reset instead of changing existing dataset code.
    station.collision_monitor = None
    station.rng = np.random.default_rng(seed)
    station.reset()
    station.collision_monitor = CollisionMonitor(station)
    station.collision_monitor.sample()


def released_in_bin(station, action):
    return bool(action[6] < 0 and station.in_trash()
                and not station.sim.data.eq_active[station.fixture_lock]
                and not station.check_contact(station.robots[0].gripper["right"], station.bottle))


def rollout(station, policy, horizon, history_size, settle_steps=10, video=None):
    initial = station.bottle_pos.tolist()
    policy.start_episode()
    stable_steps = 0
    placed = False
    with ExitStack() as stack:
        model = station.sim.model._model
        options = rgb_render_options(model)
        renderers = {size: stack.enter_context(rgb_renderer(model, size))
                     for size in set(V11_RGB_CAMERAS.values())}
        initial_obs = observe(station, renderers, options)
        history = deque([initial_obs] * history_size, maxlen=history_size)
        if video:
            video.capture()
        for step in range(1, horizon + 1):
            batch = {key: np.stack([obs[key] for obs in history]) for key in initial_obs}
            action = np.asarray(policy(batch), dtype=float)
            if action.shape != (station.action_dim,) or not np.all(np.isfinite(action)):
                raise ValueError(f"joint policy must return {station.action_dim} finite control values")
            station.step(action)
            if video:
                video.capture()
            stable_steps = stable_steps + 1 if released_in_bin(station, action) else 0
            if stable_steps >= settle_steps:
                placed = True
                break
            # Observe every control step, even while the policy consumes its
            # queued action chunk, so each replan sees the latest history.
            if step < horizon:
                history.append(observe(station, renderers, options))

    collisions = station.collision_monitor.report()
    success = placed and collisions["collision_free"]
    return dict(initial_bottle_xyz=initial, steps=step,
                bin_success=placed, bin_stable_steps=stable_steps,
                collision_free=collisions["collision_free"], collisions=collisions,
                success=success,
                failed_reason=None if success else ("robot_collision" if not collisions["collision_free"]
                                                    else "bin_placement_timeout"),
                fixture_loaded=bool(station.fixture_loaded), opened=bool(station.opened),
                collected=float(station.collected), remaining=float(station.remaining),
                spilled=max(0.0, float(1 - station.remaining - station.collected)),
                process_success=bool(station._check_success()),
                final_bottle_xyz=station.bottle_pos.tolist())


def validate_policy(policy, v11_passive=False):
    action_dim = 19 if v11_passive else 20
    if policy.policy.ac_dim != action_dim:
        raise ValueError(f"expected a --scope joint checkpoint with {action_dim} training dimensions")
    expected = ["arm0_position", "arm0_rotation", "arm0_tool", "arm1_position", "arm1_rotation"]
    if not v11_passive:
        expected.append("arm1_tool")
    if list(policy.policy.global_config.train.action_keys) != expected:
        raise ValueError(f"expected action keys in order: {expected}")
    return int(policy.policy.algo_config.horizon.observation_horizon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    videos = parser.add_mutually_exclusive_group()
    videos.add_argument("--video", type=Path, help="record the first episode")
    videos.add_argument("--video-dir", type=Path, help="record every episode as seed<seed>.mp4")
    parser.add_argument("--episodes", type=positive_int, default=10)
    parser.add_argument("--horizon", type=positive_int, default=1500)
    parser.add_argument("--settle-steps", type=positive_int, default=10,
                        help="continuous released and stable bin steps required (20 Hz)")
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--jitter", type=float, default=0.004)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not np.isfinite(args.jitter) or args.jitter < 0:
        parser.error("--jitter must be finite and nonnegative")
    if args.settle_steps > args.horizon:
        parser.error("--settle-steps must not exceed --horizon")
    video_paths = [None] * args.episodes
    if args.video_dir:
        video_paths = [args.video_dir / f"seed{seed}.mp4"
                       for seed in range(args.seed, args.seed + args.episodes)]
    else:
        video_paths[0] = args.video
    if args.output.exists() or any(path.exists() for path in video_paths if path is not None):
        parser.error("output paths must be new")
    if any(path.resolve() == args.output.resolve() for path in video_paths if path is not None):
        parser.error("JSON and video paths must differ")

    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from robomimic.utils.file_utils import policy_from_checkpoint

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run with GPU access or pass --device cpu")
    torch.set_num_threads(2)
    policy, checkpoint = policy_from_checkpoint(ckpt_path=str(args.checkpoint.resolve(strict=True)), device=device)
    opener = v11_opener_kwargs(checkpoint["env_metadata"]["env_kwargs"])
    try:
        history_size = validate_policy(policy, bool(opener))
    except ValueError as error:
        parser.error(str(error))
    report = dict(checkpoint=str(args.checkpoint.resolve()), device=str(device),
                  opener=next(iter(opener), "v11"),
                  jitter_m=args.jitter, horizon=args.horizon, settle_steps=args.settle_steps,
                  criteria=dict(success="collision_free AND bin_success",
                                bin="released, no gripper contact, touching bin floor, bottle base and mouth inside, "
                                    "linear speed < 0.035 m/s for settle_steps",
                                collision="active MuJoCo contacts with distance <= 0 at physics substeps; "
                                          "exclude gripper/workpiece, opener/cap, opener reset and internal tool contacts",
                                limitation="collision-disabled geometry is not checked; opening and drainage "
                                           "are diagnostic only"),
                  requested_episodes=args.episodes, completed=False,
                  episodes=[], successes=0, bin_successes=0, collision_free_episodes=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Persist after every episode, so interrupted long evaluations retain results.
    with args.output.open("x") as output, torch.inference_mode():
        for i, video_path in enumerate(video_paths):
            seed = args.seed + i
            torch.manual_seed(seed)
            station = JointEvaluationStation(v11=True, seed=seed, jitter=args.jitter,
                                             has_renderer=False, has_offscreen_renderer=False,
                                             use_camera_obs=False, ignore_done=True, **opener)
            try:
                reset_episode(station, seed)
                with ExitStack() as stack:
                    video = stack.enter_context(Video(video_path, station)) if video_path else None
                    result = dict(seed=seed, **rollout(station, policy, args.horizon, history_size,
                                                     args.settle_steps, video))
                report["episodes"].append(result)
                report["successes"] += result["success"]
                report["bin_successes"] += result["bin_success"]
                report["collision_free_episodes"] += result["collision_free"]
                report["completed"] = len(report["episodes"]) == args.episodes
                output.seek(0)
                json.dump(report, output, indent=2)
                output.write("\n")
                output.truncate()
                output.flush()
                print(json.dumps(result), flush=True)
            finally:
                station.close()


if __name__ == "__main__":
    main()
