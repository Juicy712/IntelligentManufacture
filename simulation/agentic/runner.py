"""Compare epoch-317 DP and DP + Tongji AGI recovery on matched V11 episodes."""

import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import re
import sys
import time

from .planner import DEFAULT_API_BASE, DEFAULT_MODEL, DeepSeekPlanner, MockPlanner, PlannerError


PROJECT = Path(__file__).resolve().parents[2]
SUITE = Path(__file__).with_name("hybrid_benchmark.json")
CHECKPOINT = PROJECT / (
    "outputs/beer_station/v11_training/joint_paper_qip_y0pt/v11_dp/"
    "20261206203453/models/model_epoch_317.pth"
)
MODES = ("dp_only", "hybrid_dp_system2")
METRICS = (
    "process_success", "fixture_loaded", "opened", "liquid_recovery_success", "bin_success",
    "expert_exempt_success", "other_contacts", "steps", "elapsed_s", "watchdog_triggers",
    "llm_calls", "api_requests", "prompt_tokens", "completion_tokens", "total_tokens", "api_elapsed_s",
)


def load_suite(path, names):
    cases = json.loads(path.read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("suite must be a nonempty JSON array")
    seen = set()
    for case in cases:
        name = case["name"]
        seeds = case["seeds"]
        if (not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in seen
                or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("each case needs a unique path-safe name and distinct nonnegative seeds")
        seen.add(name)
    if set(names) - seen:
        raise ValueError("unknown --case: " + ", ".join(sorted(set(names) - seen)))
    return [case for case in cases if not names or case["name"] in names]


def write_results(output, report):
    json_path = output / "comparison_summary.json"
    temporary = json_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(json_path)
    csv_path = output / "comparison_summary.csv"
    temporary = csv_path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case", "seed", "mode", *METRICS))
        writer.writeheader()
        for episode in report["episodes"]:
            row = {field: episode[field] for field in writer.fieldnames}
            row["other_contacts"] = json.dumps(row["other_contacts"], separators=(",", ":"))
            writer.writerow(row)
    temporary.replace(csv_path)


def configure_rendering(device):
    if device == "cpu":
        os.environ.setdefault("MUJOCO_GL", "osmesa")
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")
    # PyOpenGL loads OSMesa by soname. Expose the project's local library on CPU hosts.
    if os.environ["MUJOCO_GL"] == "osmesa":
        libraries = PROJECT / ".venv/osmesa/usr/lib/x86_64-linux-gnu"
        ld_paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if libraries.is_dir() and str(libraries) not in ld_paths:
            os.environ["LD_LIBRARY_PATH"] = ":".join([str(libraries), *filter(None, ld_paths)])
            os.execv(sys.executable, [sys.executable, "-m", "simulation.agentic.runner", *sys.argv[1:]])


def evaluate(args, cases, modes, planner, device, checkpoint_path, torch):
    from robomimic.utils.file_utils import policy_from_checkpoint

    from ..dual_arm_station import v11_opener_kwargs
    from ..eval_v11_joint import reset_episode, validate_policy
    from ..pipeline import Video
    from ..probe_v11_stress import FaultInjectedStation
    from .episode import Episode

    torch.set_num_threads(2)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    opener = v11_opener_kwargs(checkpoint["env_metadata"]["env_kwargs"])
    if opener != {"v11_concurrent": True}:
        raise ValueError("this benchmark requires a V11 concurrent joint DP checkpoint")
    # The training archive also contains optimizer tensors that inference never uses.
    policy = policy_from_checkpoint(ckpt_dict=checkpoint, device=device)[0]
    del checkpoint
    history_size = validate_policy(policy, v11_passive=True)
    args.output.mkdir(parents=True, exist_ok=False)
    requested = sum(len(case["seeds"]) for case in cases) * len(modes)
    report = dict(checkpoint=str(checkpoint_path), device=str(device), renderer=os.environ["MUJOCO_GL"],
                  planner="mock" if args.mock else args.model if planner else None,
                  modes=modes, horizon=args.horizon, settle_steps=10, cases=cases,
                  requested_episodes=requested, completed=False, episodes=[])
    with torch.inference_mode():
        for case in cases:
            name = case["name"]
            fault = {key: case[key] for key in ("scenario", "offset_xy", "bump_xy", "bump_step") if key in case}
            for seed in case["seeds"]:
                initial = None
                for mode in modes:
                    print(f"{name} seed={seed} mode={mode} started", flush=True)
                    torch.manual_seed(seed)
                    station = FaultInjectedStation(
                        **fault, **opener, v11=True, seed=seed, jitter=case.get("jitter", 0.004),
                        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True,
                    )
                    try:
                        reset_episode(station, seed)
                        bottle_xyz = station.bottle_pos.tolist()
                        if initial is not None and initial != bottle_xyz:
                            raise RuntimeError("paired episodes must start at the same bottle position")
                        initial = bottle_xyz
                        started = time.monotonic()
                        with ExitStack() as stack:
                            path = args.output / name / mode / f"seed{seed}.mp4"
                            video = stack.enter_context(Video(path, station)) if not args.no_video else None
                            episode = Episode(station, policy, history_size, args.horizon, video=video)
                            result = episode.run(planner if mode == MODES[1] else None, args.max_llm_turns)
                    finally:
                        station.close()
                    result.update(case=name, seed=seed, mode=mode, elapsed_s=round(time.monotonic() - started, 3),
                                  video=str(path.relative_to(args.output)) if video is not None else None)
                    report["episodes"].append(result)
                    report["completed"] = len(report["episodes"]) == requested and not result["planner_error"]
                    write_results(args.output, report)
                    print(json.dumps({key: result[key] for key in ("case", "seed", "mode", *METRICS)}), flush=True)
                    if result["planner_error"]:
                        raise PlannerError(result["planner_error"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--case", action="append", default=[], help="run selected case(s)")
    parser.add_argument("--mode", choices=("both", *MODES), default="both")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / f"hybrid_{time.time_ns()}")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--max-llm-turns", type=int, default=12)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--mock", action="store_true", help="use offline recovery planner with real DP and physics")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE,
                        help=f"OpenAI-compatible base URL (default: {DEFAULT_API_BASE})")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Tongji AGI model ID (default: {DEFAULT_MODEL})")
    args = parser.parse_args()
    if args.horizon < 10 or not 1 <= args.max_llm_turns <= 12:
        parser.error("--horizon must be >= 10 and --max-llm-turns must be in 1..12")
    if args.output.exists():
        parser.error(f"use a new output directory: {args.output}")
    modes = MODES if args.mode == "both" else (args.mode,)
    try:
        cases = load_suite(args.suite, args.case)
        default_checkpoint = CHECKPOINT if CHECKPOINT.is_file() else PROJECT / "outputs/checkpoints/model_epoch_317.pth"
        checkpoint_path = (args.checkpoint or default_checkpoint).resolve(strict=True)
        with ExitStack() as stack:
            planner = None
            if MODES[1] in modes:
                planner = MockPlanner() if args.mock else stack.enter_context(
                    DeepSeekPlanner(args.api_base, args.model))
            os.environ.setdefault("USE_FLAX", "0")
            import torch

            device = args.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                parser.error("CUDA unavailable; use --device cpu or run with GPU access")
            configure_rendering(device)
            print(f"Results directory: {args.output}", flush=True)
            evaluate(args, cases, modes, planner, torch.device(device), checkpoint_path, torch)
    except (OSError, KeyError, TypeError, ValueError, PlannerError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
