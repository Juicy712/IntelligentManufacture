"""Evaluate the V11 feed policy in closed loop, then run the scripted handoff."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .collect_v11 import proprioception, rgb_render_options, rgb_renderer
from .dual_arm_demo import PARK1, StationScript
from .dual_arm_station import DualArmBottleStation, V11_RGB_CAMERAS, v11_opener_kwargs
from .pipeline import Video, positive_int

PARK_TOLERANCE = 0.04


def observe(station, renderers, options):
    model = station.sim.model._model
    data = station.sim.data._data
    obs = proprioception(station)
    # Synchronize the cameras and visual geometry to the sampled qpos.
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    for name, size in V11_RGB_CAMERAS.items():
        renderer = renderers[size]
        renderer.update_scene(data, camera=name, scene_option=options)
        obs[f"{name}_image"] = renderer.render()
    return obs


def rollout(station, policy, horizon, history_size, video=None):
    initial = station.bottle_pos.tolist()
    script = StationScript(station, video)
    if video:
        video.capture()
    script.start_feed()
    policy.start_episode()

    locked_at = None
    handoff = False
    data = station.sim.data
    with ExitStack() as stack:
        model = station.sim.model._model
        options = rgb_render_options(model)
        renderers = {size: stack.enter_context(rgb_renderer(model, size)) for size in set(V11_RGB_CAMERAS.values())}
        initial_obs = observe(station, renderers, options)
        history = deque([initial_obs] * history_size, maxlen=history_size)
        for step in range(1, horizon + 1):
            if not policy.policy.action_queue:
                # The last two pre-action observations condition each replan.
                batch = {key: np.stack([obs[key] for obs in history]) for key in initial_obs}
            action = policy(batch)
            script.positions[0] = action[:3]
            script.orientations[0] = Rotation.from_rotvec(action[3:6])
            script.grips[0] = action[6]
            script.tick()

            if data.eq_active[station.fixture_lock]:
                if locked_at is None:
                    locked_at = step
                if (not data.eq_active[station.arm_hold] and script.grips[0] < 0
                        and np.linalg.norm(station.hand_pos(0) - PARK1) <= PARK_TOLERANCE):
                    handoff = True
                    break
            if len(policy.policy.action_queue) < history_size and step < horizon:
                history.append(observe(station, renderers, options))

    park_distance = float(np.linalg.norm(station.hand_pos(0) - PARK1))
    if handoff:
        failed_stage = script.finish_after_feed()
    elif locked_at is not None:
        failed_stage = "feed_retreat_timeout"
    else:
        failed_stage = "fixture_lock_timeout"
    return dict(initial_bottle_xyz=initial, feed_steps=step, fixture_lock_step=locked_at,
                feed_success=locked_at is not None, handoff_success=handoff,
                arm1_park_error_m=round(park_distance, 4),
                opened=bool(station.opened), collected=round(float(station.collected), 4),
                full_success=failed_stage is None, failed_stage=failed_stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="record the first episode")
    parser.add_argument("--episodes", type=positive_int, default=10)
    parser.add_argument("--horizon", type=positive_int, default=300)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--jitter", type=float, default=0.004)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from robomimic.utils.file_utils import policy_from_checkpoint

    if not np.isfinite(args.jitter) or args.jitter < 0:
        parser.error("--jitter must be finite and nonnegative")
    if args.output.exists() or (args.video and args.video.exists()):
        parser.error("output paths must be new")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    policy, checkpoint = policy_from_checkpoint(ckpt_path=str(args.checkpoint.resolve(strict=True)), device=device)
    opener = v11_opener_kwargs(checkpoint["env_metadata"]["env_kwargs"])
    if policy.policy.ac_dim != 10:
        parser.error("expected a feed checkpoint with 10-dimensional training actions")
    history_size = policy.policy.algo_config.horizon.observation_horizon
    results = []
    with torch.inference_mode():
        for i in range(args.episodes):
            seed = args.seed + i
            torch.manual_seed(seed)
            station = DualArmBottleStation(seed=seed, jitter=args.jitter, v11=True,
                                           has_renderer=False, has_offscreen_renderer=False,
                                           use_camera_obs=False, ignore_done=True, **opener)
            try:
                station.reset()
                with ExitStack() as stack:
                    video = stack.enter_context(Video(args.video, station)) if args.video and i == 0 else None
                    result = dict(seed=seed, **rollout(station, policy, args.horizon, history_size, video))
                results.append(result)
                print(json.dumps(result), flush=True)
            finally:
                station.close()

    report = dict(checkpoint=str(args.checkpoint.resolve()), jitter_m=args.jitter, feed_horizon=args.horizon,
                  park_tolerance_m=PARK_TOLERANCE, episodes=results,
                  feed_successes=sum(r["feed_success"] for r in results),
                  handoff_successes=sum(r["handoff_success"] for r in results),
                  full_successes=sum(r["full_success"] for r in results))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
