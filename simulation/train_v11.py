"""Train a visual Diffusion Policy from V11 dual-arm demonstrations."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp

# Set runtime defaults before NumPy / robosuite initialize their thread pools.
# Explicit environment settings still take precedence.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("USE_FLAX", "0")

import h5py
import numpy as np

from .dual_arm_station import V11_RGB_CAMERAS, v11_opener_kwargs
from .pipeline import positive_int
from .v11_policy_config import PROFILES, configure_policy

RGB_KEYS = tuple(f"{name}_image" for name in V11_RGB_CAMERAS)
PROPRIO_KEYS = (
    "robot0_joint_pos", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
    "robot1_joint_pos", "robot1_eef_pos", "robot1_eef_quat", "robot1_press_qpos",
)


def prepare_dataset(source, destination, scope, valid_demos, seed, rgb_cache=None):
    """Keep images as references to the original file and encode action labels."""
    import torch
    from robomimic.utils.torch_utils import axis_angle_to_rot_6d

    arms = (0,) if scope == "feed" else (0, 1)
    with ExitStack() as stack:
        original = stack.enter_context(h5py.File(source, "r"))
        dataset = stack.enter_context(h5py.File(destination, "x"))
        data = original["data"]
        cached = stack.enter_context(h5py.File(rgb_cache, "r")) if rgb_cache is not None else None
        if cached is not None:
            cached_source = cached["data"].attrs.get("source_dataset") or cached.attrs.get("rgb_cache_source")
            if (not cached.attrs.get("rgb_cache_complete", False)
                    or not cached_source
                    or Path(cached_source).resolve() != source.resolve()
                    or cached["data"].attrs["env_args"] != data.attrs["env_args"]
                    or set(cached["data"]) != set(data)):
                raise ValueError("RGB cache must be verified and belong to this exact source dataset")
        passive = bool(v11_opener_kwargs(json.loads(data.attrs["env_args"])["env_kwargs"]))
        action_dim = 13 if passive else 14
        action_config = {}
        for arm in arms:
            action_config.update({
                f"arm{arm}_position": {"normalization": "min_max"},
                f"arm{arm}_rotation": {"normalization": None, "format": "rot_6d", "convert_at_runtime": "rot_axis_angle"},
            })
            if arm == 0 or not passive:
                action_config[f"arm{arm}_tool"] = {"normalization": None}
        names = sorted(data, key=lambda name: int(name.split("_")[-1]))
        if not 0 < valid_demos < len(names):
            raise ValueError(f"validation needs between 1 and {len(names) - 1} complete episodes")
        valid = set(np.random.default_rng(seed).choice(names, size=valid_demos, replace=False))
        output = dataset.create_group("data")
        output.attrs["env_args"] = data.attrs["env_args"]
        output.attrs["scope"] = scope
        output.attrs["source_dataset"] = str(source)
        if rgb_cache is not None:
            output.attrs["rgb_cache"] = str(rgb_cache)
        feed_phase = json.loads(data.attrs["phases"])["feed"] if scope == "feed" else None
        total = 0
        for name in names:
            demo = data[name]
            first, stop = 0, demo["actions"].shape[0]
            if feed_phase is not None:
                frames = np.flatnonzero(demo["labels/phase"][:] == feed_phase)
                if not frames.size or np.any(np.diff(frames) != 1):
                    raise ValueError(f"{name} needs one contiguous feed segment")
                first, stop = int(frames[0]), int(frames[-1]) + 1
            count = stop - first
            actions = demo["actions"][first:stop]
            if actions.shape != (count, action_dim) or not np.isfinite(actions).all():
                raise ValueError(f"{name} needs {action_dim} finite action values per step for its V11 opener")
            group = output.create_group(name)
            group.attrs.update(num_samples=count, source_start=first, source_stop=stop)
            for arm in arms:
                position = arm * 7
                group.create_dataset(f"arm{arm}_position", data=actions[:, position:position + 3])
                rotation = torch.from_numpy(actions[:, position + 3:position + 6])
                group.create_dataset(f"arm{arm}_rotation", data=axis_angle_to_rot_6d(rotation).numpy())
                tool_key = f"arm{arm}_tool"
                if tool_key in action_config:
                    group.create_dataset(tool_key, data=actions[:, position + 6:position + 7])
            obs = group.create_group("obs")
            for key in PROPRIO_KEYS:
                obs.create_dataset(key, data=demo["obs"][key][first:stop])
            for key in RGB_KEYS:
                image = demo["obs"][key]
                if image.ndim != 4 or image.shape[-1] != 3 or image.dtype != np.uint8:
                    raise ValueError(f"{image.name} must contain uint8 RGB frames in THWC format")
                if cached is not None:
                    stored = cached["data"][name]["obs"][key]
                    if stored.shape != image.shape or stored.dtype != image.dtype:
                        raise ValueError(f"RGB cache shape mismatch: {name}/{key}")
                    for index in sorted({first, (first + stop - 1) // 2, stop - 1}):
                        if not np.array_equal(stored[index], image[index]):
                            raise ValueError(f"RGB cache pixel mismatch: {name}/{key}/{index}")
                    image = stored
                layout = h5py.VirtualLayout(shape=(count, *image.shape[1:]), dtype=image.dtype)
                layout[:] = h5py.VirtualSource(image)[first:stop]
                obs.create_virtual_dataset(key, layout)
            total += count

        output.attrs["total"] = total
        dataset.create_dataset("mask/train", data=np.asarray([name for name in names if name not in valid], dtype="S"))
        dataset.create_dataset("mask/valid", data=np.asarray([name for name in names if name in valid], dtype="S"))
    print(f"{len(names) - valid_demos} training episodes, {valid_demos} validation episodes, {total} steps")
    return action_config


def train(args):
    import torch
    from robomimic.config import config_factory
    from robomimic.scripts.train import train as train_robomimic

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a GPU-enabled environment or pass --device cpu.")
    torch.backends.cudnn.benchmark = device.type == "cuda"
    torch.set_float32_matmul_precision("high" if args.math_mode == "tf32" else "highest")

    source = args.dataset.resolve(strict=True)
    rgb_cache = args.rgb_cache.resolve(strict=True) if args.rgb_cache else None
    with h5py.File(source, "r") as original:
        env_kwargs = json.loads(original["data"].attrs["env_args"])["env_kwargs"]
        opener = next(iter(v11_opener_kwargs(env_kwargs)), "v11")
        if args.expect_opener and opener != args.expect_opener:
            raise ValueError(f"expected {args.expect_opener} demonstrations, got {opener}")
        camera_shapes = {key: list(original["data/demo_0/obs"][key].shape[1:]) for key in RGB_KEYS}
    print(f"Training source: {source}; opener: {opener}; profile: {args.profile}; initialization: random", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{args.scope}_{args.profile}_", dir=args.output.resolve()))
    dataset = run_dir / "dataset.hdf5"
    print(f"V11 run directory: {run_dir}", flush=True)
    action_config = prepare_dataset(source, dataset, args.scope, args.valid_demos, args.seed, rgb_cache)
    if args.profile == "paper":
        for key in action_config:
            if key.endswith("position"):
                action_config[key]["normalization"] = "dp_range"

    config = config_factory("diffusion_policy")
    config.train.data = [{"path": str(dataset), "lang": None}]
    config.train.output_dir = str(run_dir)
    config.train.cuda = device.type == "cuda"
    config.train.seed = args.seed
    config.train.num_epochs = args.epochs
    config.train.num_data_workers = args.workers
    config.train.batch_size = args.batch_size
    config.train.hdf5_cache_mode = "low_dim"
    config.train.hdf5_load_next_obs = False
    config.train.hdf5_filter_key = "train"
    config.train.hdf5_validation_filter_key = "valid"
    config.train.dataset_keys = tuple(action_config)
    config.train.action_keys = list(action_config)
    config.train.action_config = action_config
    proprio_keys = [key for key in PROPRIO_KEYS if args.profile != "paper" or not key.endswith("joint_pos")]
    config.observation.modalities.obs.low_dim = proprio_keys
    config.observation.modalities.obs.rgb = list(RGB_KEYS)
    recipe = configure_policy(config, args.profile)
    config.train.matmul_precision = "high" if args.math_mode == "tf32" else "highest"
    config.train.cudnn_benchmark = device.type == "cuda"
    config.train.cudnn_allow_tf32 = args.math_mode == "tf32"
    if args.steps is None:
        with h5py.File(dataset, "r") as view:
            windows = sum(int(view["data"][name].attrs["num_samples"]) for name in view["mask/train"].asstr()[:])
        batches = (windows + args.batch_size - 1) // args.batch_size
    else:
        batches = args.steps
    if args.profile == "legacy":
        config.algo.optim_params.policy.learning_rate.warmup_steps = min(300, args.epochs * batches // 10)
    config.experiment.name = "v11_dp"
    config.experiment.validate = True
    config.experiment.epoch_every_n_steps = args.steps
    config.experiment.validation_epoch_every_n_steps = args.valid_steps
    config.experiment.rollout.enabled = False
    config.experiment.render_video = False
    config.experiment.logging.log_tb = True
    config.experiment.logging.terminal_output_to_txt = True
    config.experiment.save.every_n_epochs = recipe["checkpoint_every"]
    config.experiment.save.epochs = [args.epochs]
    config.experiment.save.on_best_validation = True
    if args.profile != "legacy":
        config.experiment.save.keep_best_validation = 5
        config.experiment.save.weights_only = True
    manifest = dict(profile=args.profile, source_dataset=str(source), rgb_cache=str(rgb_cache) if rgb_cache else None,
                    opener=opener, initialization="random", pretrained_weights=None, resume=False,
                    checkpoint_to_load=None, recipe=recipe, epochs=args.epochs, batch_size=args.batch_size,
                    seed=args.seed, valid_demos=args.valid_demos,
                    numerical_precision=dict(parameters="float32", matmul=args.math_mode,
                                             cudnn_benchmark=device.type == "cuda"),
                    task_adaptations=dict(cameras=V11_RGB_CAMERAS, camera_shapes_hwc=camera_shapes,
                                          image_resize=None, crop_fraction=recipe["crop_fraction"],
                                          crop_sizes_hw={key: [round(size * recipe["crop_fraction"]) for size in shape[:2]]
                                                         for key, shape in camera_shapes.items()}
                                                        if recipe["crop_fraction"] else None,
                                          proprioception=proprio_keys, action_keys=list(action_config),
                                          scope=args.scope, validation_selection="complete demonstrations",
                                          checkpoint_selection="validation loss; closed-loop evaluation separately"),
                    paper_differences=(dict(pooling="global average instead of SpatialSoftmax",
                                            observation_horizon="3 instead of 2",
                                            unet="[256,512,1024] instead of official [512,1024,2048]")
                                       if args.profile == "robotwin" else {}))
    reference = Path("/home/rm/RoboTwin[origin]/policy/DP/diffusion_policy/config/robot_dp_14.yaml")
    if args.profile == "robotwin" and reference.exists():
        manifest["reference_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
        (run_dir / "reference_robot_dp_14.yaml").write_bytes(reference.read_bytes())
    (run_dir / "recipe.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Architecture recipe: " + json.dumps(manifest), flush=True)
    config.lock()
    train_robomimic(config, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="paper",
                        help="explicit reference architecture; default is DP official robomimic image configuration")
    parser.add_argument("--rgb-cache", type=Path, help="verified, equivalent uncompressed RGB cache")
    parser.add_argument("--expect-opener", choices=("v11", "v11_passive", "v11_simple", "v11_concurrent"),
                        default="v11_concurrent",
                        help="reject data for another opener (default: v11_concurrent)")
    parser.add_argument("--scope", choices=("feed", "joint"), default="joint",
                        help="train arm 1 on feed clips, or train both arms on full demonstrations")
    parser.add_argument("--device", default="cuda", help="PyTorch device, such as cuda or cpu")
    parser.add_argument("--epochs", type=positive_int, help="default follows the reference profile (paper: 3050)")
    parser.add_argument("--steps", type=positive_int, help="override train batches per epoch (default: full pass)")
    parser.add_argument("--valid-steps", type=positive_int, help="override validation batches (default: full pass)")
    parser.add_argument("--valid-demos", type=positive_int, help="default: 2%% of episodes for reference profiles")
    parser.add_argument("--batch-size", type=positive_int, help="default: 128 for RoboTwin, 64 for paper")
    parser.add_argument("--workers", type=int, help="default follows the reference profile")
    parser.add_argument("--seed", type=int, help="default follows the reference profile (paper: 42)")
    parser.add_argument("--math-mode", choices=("fp32", "tf32"), default="tf32",
                        help="float32 parameters; allow TF32 Tensor Cores for matrix operations")
    args = parser.parse_args()
    for key in ("epochs", "seed", "workers"):
        if getattr(args, key) is None:
            setattr(args, key, PROFILES[args.profile][key])
    if args.batch_size is None:
        args.batch_size = PROFILES[args.profile]["batch_size"]
    if args.valid_demos is None:
        with h5py.File(args.dataset, "r") as original:
            count = len(original["data"])
        ratio = PROFILES[args.profile]["validation_ratio"]
        args.valid_demos = min(max(1, round(count * ratio)), count - 1) if ratio else 5
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
