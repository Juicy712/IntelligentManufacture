"""Collect bottle-delivery demos, train robomimic DP, and evaluate closed loop."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from .station import BeerBottleStation, OBS_KEYS
from .expert import deliver, finish


def make_env(seed, jitter=0.012):
    from robomimic.envs.env_robosuite import EnvRobosuite
    from robomimic.utils import obs_utils

    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": OBS_KEYS})
    return EnvRobosuite(env_name=BeerBottleStation.__name__, seed=seed, jitter=jitter)


class Video:
    def __init__(self, path, station, camera="station_view"):
        import imageio.v2 as imageio
        import mujoco

        path.parent.mkdir(parents=True, exist_ok=True)
        self.station = station
        self.camera = camera
        self.renderer = mujoco.Renderer(station.sim.model._model, height=480, width=640)
        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[0] = 0
        self.scene_option.sitegroup[1] = 0
        self.writer = imageio.get_writer(path, fps=20)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.writer.close()
        self.renderer.close()

    def capture(self):
        self.renderer.update_scene(self.station.sim.data._data, camera=self.camera, scene_option=self.scene_option)
        self.writer.append_data(self.renderer.render())


def station_result(station, delivery_steps):
    return dict(delivered=bool(station.delivered), delivery_steps=delivery_steps,
                opened=bool(station.opened), collected=round(station.collected, 4),
                remaining=round(station.remaining, 4),
                spilled=round(max(0.0, 1.0 - station.remaining - station.collected), 4),
                recovered=bool(station.recovered()),
                task_success=bool(station._check_success()))


def collect(args):
    env = make_env(args.seed, args.jitter)
    station = env.env
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".hdf5", delete=False) as temp:
        temp_path = Path(temp.name)
    total = full_successes = accepted = 0
    try:
        with h5py.File(temp_path, "w") as dataset:
            data = dataset.create_group("data")
            metadata = env.serialize()
            metadata["env_kwargs"]["delivery_only"] = True
            data.attrs["env_args"] = json.dumps(metadata)
            for i in range(2 * args.demos):
                obs = env.reset()
                initial = env.get_state()
                steps = []
                delivery_steps = None
                with Video(args.video, station) if args.video and i == 0 else nullcontext() as video:
                    if video:
                        video.capture()
                    for action in deliver(station, obs):
                        state = station.sim.get_state().flatten()
                        next_obs, _, _, _ = env.step(action)
                        steps.append((state, action, obs, next_obs))
                        obs = next_obs
                        if video:
                            video.capture()
                        if station.delivered and delivery_steps is None:
                            delivery_steps = len(steps)
                    if delivery_steps is None or not station.grasped:
                        print(json.dumps({"attempt": i, "accepted": False, "delivery_steps": delivery_steps}),
                              flush=True)
                        continue
                    for action in finish(station):
                        obs, _, _, _ = env.step(action)
                        if video:
                            video.capture()
                result = station_result(station, delivery_steps)
                print(json.dumps({"attempt": i, "demo": accepted, **result}), flush=True)
                full_successes += result["task_success"]
                group = data.create_group(f"demo_{accepted}")
                group.attrs["num_samples"] = len(steps)
                group.attrs["model_file"] = initial["model"]
                group.attrs["ep_meta"] = initial["ep_meta"]
                group.create_dataset("states", data=np.stack([s[0] for s in steps]))
                group.create_dataset("actions", data=np.asarray([s[1] for s in steps], dtype=np.float32))
                for name, column in (("obs", 2), ("next_obs", 3)):
                    for key in OBS_KEYS:
                        group.create_dataset(f"{name}/{key}", data=np.asarray([s[column][key] for s in steps],
                                                                          dtype=np.float32))
                terminal = np.zeros(len(steps), dtype=np.uint8)
                terminal[-1] = 1
                group.create_dataset("dones", data=terminal)
                rewards = np.zeros(len(steps), dtype=np.float32)
                rewards[delivery_steps - 1:] = 1
                group.create_dataset("rewards", data=rewards)
                total += len(steps)
                accepted += 1
                if accepted == args.demos:
                    break
            if accepted != args.demos:
                raise RuntimeError(f"Collected {accepted} of {args.demos} requested demonstrations")
            data.attrs["total"] = total
        os.link(temp_path, args.output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(json.dumps(dict(attempts=i + 1, demos=accepted, samples=total, full_successes=full_successes)))


def train_dp(args):
    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from robomimic.config import config_factory
    from robomimic.scripts.train import train

    config = config_factory("diffusion_policy")
    config.train.data = [{"path": str(args.dataset.resolve()), "lang": None}]
    config.train.output_dir = str(args.output.resolve())
    config.train.cuda = False
    config.train.num_epochs = args.epochs
    config.train.batch_size = 32
    config.train.num_data_workers = 0
    config.train.seed = args.seed
    config.train.seq_length = 8
    config.train.frame_stack = 2
    config.train.hdf5_normalize_obs = True
    config.train.action_config["actions"]["normalization"] = "min_max"
    config.experiment.name = "beer_dp"
    config.experiment.epoch_every_n_steps = args.steps
    config.experiment.rollout.enabled = False
    config.experiment.render_video = False
    config.experiment.logging.terminal_output_to_txt = False
    config.experiment.logging.log_tb = False
    config.experiment.save.every_n_epochs = args.epochs
    config.observation.modalities.obs.low_dim = list(OBS_KEYS)
    config.observation.modalities.obs.rgb = []
    config.algo.horizon.action_horizon = 2
    config.algo.horizon.prediction_horizon = 8
    config.algo.unet.diffusion_step_embed_dim = 32
    config.algo.unet.down_dims = [32, 64]
    config.algo.optim_params.policy.learning_rate.initial = 5e-4
    config.algo.optim_params.policy.learning_rate.warmup_steps = min(50, args.epochs * args.steps // 10)
    config.algo.ddpm.enabled = False
    config.algo.ddim.enabled = True
    config.algo.ddim.num_train_timesteps = 50
    config.algo.ddim.num_inference_timesteps = 25
    config.lock()
    train(config, device=torch.device("cpu"))


def evaluate(args):
    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from robomimic.utils.env_utils import wrap_env_from_config
    from robomimic.utils.file_utils import config_from_checkpoint, policy_from_checkpoint

    env = make_env(args.seed, args.jitter)
    station = env.env
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    policy, checkpoint = policy_from_checkpoint(ckpt_path=str(args.checkpoint), device=torch.device("cpu"))
    config, _ = config_from_checkpoint(ckpt_dict=checkpoint)
    env = wrap_env_from_config(env, config=config)
    results = []
    for i in range(args.episodes):
        obs = env.reset()
        policy.start_episode()
        with Video(args.video, station) if args.video and i == 0 else nullcontext() as video:
            if video:
                video.capture()
            for step in range(1, args.horizon + 1):
                action = policy(obs)
                action[3] = 0.0  # The delivery subtask uses an upright bottle.
                obs, _, _, _ = env.step(action)
                if video:
                    video.capture()
                if station.delivered:
                    break
            if station.delivered:
                for action in finish(station):
                    obs, _, _, _ = env.step(action)
                    if video:
                        video.capture()
        result = station_result(station, step)
        results.append(result)
        print(json.dumps({"episode": i, **result}), flush=True)
    report = dict(seed=args.seed, jitter=args.jitter, checkpoint=str(args.checkpoint), episodes=results,
                  delivery_successes=sum(r["delivered"] for r in results),
                  full_successes=sum(r["task_success"] for r in results))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(report, output, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    collection = subcommands.add_parser("collect")
    collection.set_defaults(run=collect)
    collection.add_argument("--output", type=Path, required=True)
    collection.add_argument("--demos", type=positive_int, default=24)
    collection.add_argument("--seed", type=int, default=13)
    collection.add_argument("--jitter", type=float, default=0.012)
    collection.add_argument("--video", type=Path)
    training = subcommands.add_parser("train")
    training.set_defaults(run=train_dp)
    training.add_argument("--dataset", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--epochs", type=positive_int, default=20)
    training.add_argument("--steps", type=positive_int, default=50)
    training.add_argument("--seed", type=int, default=13)
    evaluation = subcommands.add_parser("eval")
    evaluation.set_defaults(run=evaluate)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--episodes", type=positive_int, default=10)
    evaluation.add_argument("--horizon", type=positive_int, default=120)
    evaluation.add_argument("--seed", type=int, default=113)
    evaluation.add_argument("--jitter", type=float, default=0.012)
    evaluation.add_argument("--video", type=Path)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
