"""Record successful V11 expert rollouts as robomimic HDF5 episodes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import mujoco
import numpy as np
import robosuite

from .dual_arm_demo import StationScript
from .dual_arm_station import DualArmBottleStation, V11_RGB_CAMERAS, v11_opener_kwargs
from .pipeline import positive_int

PHASES = {"setup": 0, "feed": 1, "open": 2, "recover": 3}
ACTIVE_ARM = {"setup": 1, "feed": 0, "open": 1, "recover": 0}


def proprioception(station):
    observation = {}
    for arm, robot in enumerate(station.robots):
        prefix = f"robot{arm}_"
        observation[prefix + "joint_pos"] = np.array([
            station.sim.data.get_joint_qpos(name) for name in robot.robot_arm_joints
        ])
        observation[prefix + "eef_pos"] = station.hand_pos(arm)
        observation[prefix + "eef_quat"] = station.hand_rotation(arm).as_quat()
    observation["robot0_gripper_qpos"] = np.array([
        station.sim.data.get_joint_qpos(name) for name in station.robots[0].gripper["right"].joints
    ])
    observation["robot1_press_qpos"] = np.array([station.sim.data.qpos[station.press_qpos]])
    return observation


class Recorder(StationScript):
    def __init__(self, station):
        super().__init__(station)
        self.samples = []

    def tick(self):
        s = self.station
        data = s.sim.data._data
        observation = proprioception(s)
        active = np.eye(2, dtype=np.uint8)[ACTIVE_ARM[self.phase]]
        labels = dict(phase=PHASES[self.phase], active_arm=active, fixture_locked=data.eq_active[s.fixture_lock],
                      bottle_pos=s.bottle_pos, bottle_quat=data.xquat[s.bottle_id].copy(),
                      cap_pos=s.cap_pos, cap_quat=data.xquat[s.cap_id].copy(),
                      opened=s.opened, remaining=s.remaining)
        if s.v11_simple:
            labels.update(pressed=s.press_height is not None, cap_sealed=data.eq_active[s.cap_seal],
                          cap_held=data.eq_active[s.cap_hold])
        else:
            labels["hook_angles"] = data.qpos[s.hook_qpos].copy()
        if s.v11_passive and not s.v11_simple:
            labels.update(press_latched=data.eq_active[s.press_latch], cap_sealed=data.eq_active[s.cap_seal])
        self.samples.append((s.sim.get_state().flatten(), self.action(), observation, labels))
        super().tick()


def rgb_render_options(model):
    model.vis.global_.offwidth = max(V11_RGB_CAMERAS.values())
    model.vis.global_.offheight = model.vis.global_.offwidth
    model.vis.quality.offsamples = 0
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[1] = 0
    return options


def rgb_renderer(model, size):
    renderer = mujoco.Renderer(model, height=size, width=size)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    return renderer


def render_images(station, states, group):
    """Render pre-action states, with one renderer per image size."""
    model = station.sim.model._model
    data = station.sim.data._data
    options = rgb_render_options(model)
    for size in sorted(set(V11_RGB_CAMERAS.values())):
        streams = {
            name: group.create_dataset(f"{name}_image", (len(states), size, size, 3), dtype=np.uint8,
                                       compression="lzf", chunks=(4, size, size, 3))
            for name, resolution in V11_RGB_CAMERAS.items() if resolution == size
        }
        with rgb_renderer(model, size) as renderer:
            pending = {name: [] for name in streams}
            for i, state in enumerate(states):
                station.sim.set_state_from_flattened(state)
                mujoco.mj_fwdPosition(model, data)
                for name in streams:
                    renderer.update_scene(data, camera=name, scene_option=options)
                    pending[name].append(renderer.render())
                if (i + 1) % 4 == 0 or i + 1 == len(states):
                    for name, frames in pending.items():
                        streams[name][i + 1 - len(frames):i + 1] = frames
                        frames.clear()


def collect_episode(job):
    seed, jitter, path, opener = job
    station = DualArmBottleStation(v11=True, seed=seed, jitter=jitter, has_renderer=False,
                                   has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True, **opener)
    try:
        station.reset()
        script = Recorder(station)
        failed_stage = script.run()
        if failed_stage:
            return dict(seed=seed, steps=script.steps, failed_stage=failed_stage)
        states, actions, observations, labels = zip(*script.samples)
        states = np.asarray(states)
        with h5py.File(path, "x") as shard:
            group = shard.create_group("episode")
            group.attrs["seed"] = seed
            group.attrs["jitter_m"] = jitter
            group.attrs["num_samples"] = len(states)
            group.attrs["model_file"] = station.sim.model.get_xml()
            group.attrs["initial_bottle_pos"] = labels[0]["bottle_pos"]
            group.create_dataset("states", data=states)
            group.create_dataset("actions", data=np.asarray(actions, dtype=np.float32))
            for name, samples in (("obs", observations), ("labels", labels)):
                for key in samples[0]:
                    array = np.stack([sample[key] for sample in samples])
                    if np.issubdtype(array.dtype, np.floating):
                        array = array.astype(np.float32)
                    group.create_dataset(f"{name}/{key}", data=array)
            terminal = np.zeros(len(states), dtype=np.uint8)
            terminal[-1] = 1
            group.create_dataset("dones", data=terminal)
            group.create_dataset("rewards", data=terminal.astype(np.float32))
            render_images(station, states, group["obs"])
        return dict(seed=seed, steps=len(states), path=path)
    finally:
        station.close()


def link_existing_demos(data, source_path, output, target_count):
    """Include the previous batch without duplicating its RGB payload."""
    with h5py.File(source_path, "r") as source:
        original = source["data"]
        names = [f"demo_{index}" for index in range(len(original))]
        camera_args = json.loads(original.attrs["env_args"])["env_kwargs"]
        target_args = json.loads(data.attrs["env_args"])["env_kwargs"]
        if v11_opener_kwargs(camera_args) != v11_opener_kwargs(target_args):
            raise ValueError("existing dataset uses a different V11 opener")
        sizes = list(V11_RGB_CAMERAS.values())
        if (set(names) != set(original) or json.loads(original.attrs["phases"]) != PHASES
                or camera_args["camera_names"] != list(V11_RGB_CAMERAS)
                or camera_args["camera_heights"] != sizes or camera_args["camera_widths"] != sizes):
            raise ValueError("existing dataset does not match the V11 observation and phase layout")
        if not 0 < len(names) < target_count:
            raise ValueError("existing dataset must contain fewer episodes than the requested total")
        relative_path = os.path.relpath(source_path, output.resolve().parent)
        for name in names:
            path = f"/data/{name}"
            link = data.get(name, getlink=True)
            if link is None:
                data[name] = h5py.ExternalLink(relative_path, path)
            elif not isinstance(link, h5py.ExternalLink) or (link.filename, link.path) != (relative_path, path):
                raise ValueError(f"partial dataset has a different source for {name}")
        data.attrs["existing_batch"] = json.dumps(dict(filename=relative_path, demos=len(names),
                                                       settings=json.loads(original.attrs["settings"])))
        return len(names), sum(int(original[name].attrs["num_samples"]) for name in names), max(
            int(original[name].attrs["seed"]) for name in names
        ) + 1


def collect(args):
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.hdf5")
    if output.exists():
        raise FileExistsError(output)
    opener = v11_opener_kwargs(vars(args))
    settings = dict(seed=args.seed, jitter=args.jitter, **opener)
    env_kwargs = dict(v11=True, seed=args.seed, jitter=args.jitter, camera_names=list(V11_RGB_CAMERAS),
                      camera_depths=False, camera_heights=list(V11_RGB_CAMERAS.values()),
                      camera_widths=list(V11_RGB_CAMERAS.values()), **opener)
    if args.from_dataset:
        settings["from_dataset"] = str(args.from_dataset.resolve(strict=True))
    settings_json = json.dumps(settings)
    with h5py.File(partial, "a") as target, TemporaryDirectory(dir=output.parent) as scratch:
        data = target.require_group("data")
        if data.attrs.setdefault("settings", settings_json) != settings_json:
            raise ValueError("settings differ from the partial collection")
        data.attrs["env_args"] = json.dumps(dict(
            type=1, env_name="DualArmBottleStation", env_version=robosuite.__version__,
            env_kwargs=env_kwargs,
        ))
        data.attrs["phases"] = json.dumps(PHASES)
        data.attrs["rgb_shadows"] = False
        if "pending" in target:
            del target["pending"]
        base_count, total, next_seed = 0, 0, args.seed
        if args.from_dataset:
            base_count, total, next_seed = link_existing_demos(
                data, Path(settings["from_dataset"]), output, args.demos
            )
        accepted = len(data)
        for index in range(base_count, accepted):
            episode = data[f"demo_{index}"]
            total += int(episode.attrs["num_samples"])
            next_seed = max(next_seed, int(episode.attrs["seed"]) + 1)
        start = max(args.seed, int(data.attrs.get("next_seed", args.seed)), next_seed)
        seed = start
        print(json.dumps(dict(existing=accepted, target=args.demos, next_seed=seed, jitter_m=args.jitter)), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            while accepted < args.demos and seed - start < args.demos * 4:
                count = min(args.workers, args.demos - accepted)
                jobs = [(i, args.jitter, str(Path(scratch) / f"{i}.hdf5"), opener)
                        for i in range(seed, seed + count)]
                for result in pool.map(collect_episode, jobs):
                    if "path" in result:
                        path = Path(result.pop("path"))
                        with h5py.File(path, "r") as shard:
                            shard.copy("episode", target, name="pending")
                        target.move("pending", f"data/demo_{accepted}")
                        path.unlink()
                        accepted += 1
                        total += result["steps"]
                    data.attrs["total"] = total
                    data.attrs["next_seed"] = result["seed"] + 1
                    target.flush()
                    print(json.dumps(dict(accepted=accepted, **result)), flush=True)
                seed += count
            if accepted != args.demos:
                raise RuntimeError(f"Collected {accepted} of {args.demos}; partial dataset: {partial}")
    partial.rename(output)
    print(json.dumps(dict(demos=accepted, steps=total, output=str(output))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demos", type=positive_int, default=50)
    parser.add_argument("--from-dataset", type=Path, help="include an existing V11 batch in the total demo count")
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--v11-passive", action="store_true", help="collect with the contact-triggered opener")
    tools.add_argument("--v11-simple", action="store_true", help="collect with the simplified sleeve opener")
    tools.add_argument("--v11-concurrent", action="store_true",
                       help="collect with post-free auto-drop opener and concurrent dual-arm motion")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--jitter", type=float, default=0.004)
    args = parser.parse_args()
    if not np.isfinite(args.jitter) or args.jitter < 0:
        parser.error("--jitter must be finite and nonnegative")
    collect(args)


if __name__ == "__main__":
    main()
