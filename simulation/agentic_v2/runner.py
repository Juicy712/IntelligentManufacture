"""Run paired DP and observation-driven Robot-Use Hybrid simulations."""

import argparse
from contextlib import ExitStack
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

from ..agentic.planner import DEFAULT_API_BASE, DEFAULT_MODEL, PlannerError
from ..agentic.runner import CHECKPOINT, METRICS, PROJECT, load_suite
from .planner import VisionPlanner


SUITE = Path(__file__).with_name("hybrid_benchmark.json")
MODES = ("dp_only", "robot_use_hybrid")
FIELDS = ("case", "seed", "mode", *(k for k in METRICS if k != "watchdog_triggers"), "agent_turns")


def case_episodes(cases, per_case):
    for case in cases:
        seeds = case["seeds"]
        offsets = case.get("offsets_xy", [case.get("offset_xy")] * len(seeds))
        if len(offsets) != len(seeds) or any(
            xy is not None and (len(xy) != 2 or not all(math.isfinite(x) for x in xy))
            for xy in offsets
        ):
            raise ValueError(f"Expected one finite XY pair per seed for {case['name']}")
        for seed, offset in list(zip(seeds, offsets))[:per_case]:
            yield case, seed, offset


def write_results(output, report):
    report["case_summary"] = []
    for case in report["cases"]:
        for mode in report["modes"]:
            episodes = [e for e in report["episodes"] if e["case"] == case["name"] and e["mode"] == mode]
            if episodes:
                report["case_summary"].append(dict(
                    case=case["name"], mode=mode, completed=len(episodes),
                    process_successes=sum(e["process_success"] for e in episodes),
                    bin_successes=sum(e["bin_success"] for e in episodes),
                    process_without_extra_contacts=sum(
                        e["process_success"] and e["expert_exempt_collision_free"] for e in episodes),
                    llm_calls=sum(e["llm_calls"] for e in episodes),
                ))
    pending = output / "summary.json.tmp"
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(output / "comparison_summary.json")
    pending = output / "summary.csv.tmp"
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for episode in report["episodes"]:
            row = {field: episode[field] for field in FIELDS}
            row["other_contacts"] = json.dumps(row["other_contacts"], separators=(",", ":"))
            writer.writerow(row)
    pending.replace(output / "comparison_summary.csv")


def configure_rendering(device):
    os.environ.setdefault("MUJOCO_GL", "egl" if device == "cuda" else "osmesa")
    if os.environ["MUJOCO_GL"] == "osmesa":
        library = PROJECT / ".venv/osmesa/usr/lib/x86_64-linux-gnu"
        paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if library.is_dir() and str(library) not in paths:
            os.environ["LD_LIBRARY_PATH"] = ":".join([str(library), *filter(None, paths)])
            os.execv(sys.executable, [sys.executable, "-m", "simulation.agentic_v2.runner", *sys.argv[1:]])


def evaluate(args, cases, trials, modes, planner, device, checkpoint, torch):
    from robomimic.utils.file_utils import policy_from_checkpoint

    from ..agentic.episode import Episode
    from ..dual_arm_station import v11_opener_kwargs
    from ..eval_v11_joint import reset_episode, validate_policy
    from ..pipeline import Video
    from ..probe_v11_stress import FaultInjectedStation
    from .episode import RobotUseEpisode

    torch.set_num_threads(2)
    archive = torch.load(checkpoint, map_location="cpu", weights_only=False)
    opener = v11_opener_kwargs(archive["env_metadata"]["env_kwargs"])
    if opener != {"v11_concurrent": True}:
        raise ValueError("this benchmark requires a V11 concurrent joint DP checkpoint")
    policy = policy_from_checkpoint(ckpt_dict=archive, device=device)[0]
    del archive
    history = validate_policy(policy, v11_passive=True)
    args.output.mkdir(parents=True, exist_ok=False)

    report = dict(
        version="robot_use_v2.1", checkpoint=str(checkpoint), device=str(device), renderer=os.environ["MUJOCO_GL"],
        planner=args.model if planner else None, modes=modes, horizon=args.horizon, settle_steps=10,
        max_agent_turns=args.max_agent_turns, cases=cases, per_case=args.per_case,
        requested_episodes=len(trials) * len(modes), completed=False, episodes=[],
    )
    write_results(args.output, report)
    with torch.inference_mode():
        for case, seed, offset in trials:
            initial = None
            for mode in modes:
                name = case["name"]
                print(f"{name} seed={seed} mode={mode} started", flush=True)
                started = time.monotonic()
                torch.manual_seed(seed)
                station = FaultInjectedStation(
                    scenario=case["scenario"], offset_xy=offset, jitter=case.get("jitter", 0.004),
                    **opener, v11=True, seed=seed, has_renderer=False, has_offscreen_renderer=False,
                    use_camera_obs=False, ignore_done=True,
                )
                try:
                    reset_episode(station, seed)
                    bottle_xyz = station.bottle_pos.tolist()
                    if initial is not None and initial != bottle_xyz:
                        raise RuntimeError("paired episodes must start at the same bottle position")
                    initial = bottle_xyz
                    output = args.output / name / mode
                    video_path = output / f"seed{seed}.mp4"
                    image_dir = output / f"seed{seed}_observations"
                    with ExitStack() as stack:
                        video = None if args.no_video else stack.enter_context(Video(video_path, station))
                        if mode == MODES[0]:
                            result = Episode(station, policy, history, args.horizon, video=video).run()
                            result.update(agent_turns=0, agent_trace=[])
                        else:
                            episode = RobotUseEpisode(station, policy, history, args.horizon, video=video)
                            result = episode.run_agent(planner, args.max_agent_turns, image_dir)
                finally:
                    station.close()
                result.update(case=name, seed=seed, mode=mode, offset_xy=offset,
                              elapsed_s=round(time.monotonic() - started, 3),
                              video=None if args.no_video else str(video_path.relative_to(args.output)),
                              observations=str(image_dir.relative_to(args.output)) if image_dir.exists() else None)
                report["episodes"].append(result)
                report["completed"] = len(report["episodes"]) == report["requested_episodes"] and not result["planner_error"]
                write_results(args.output, report)
                print(json.dumps({key: result[key] for key in FIELDS}, ensure_ascii=False), flush=True)
                if result["planner_error"]:
                    raise PlannerError(result["planner_error"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--per-case", type=int, help="run only the first N seeds of each selected case")
    parser.add_argument("--mode", choices=("both", *MODES), default="both")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / f"robot_use_hybrid_{time.time_ns()}")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-agent-turns", type=int, default=15)
    parser.add_argument("--horizon", type=int, default=1500)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.horizon < 10 or not 1 <= args.max_agent_turns <= 15:
        parser.error("--horizon must be >= 10 and --max-agent-turns must be in 1..15")
    if args.per_case is not None and args.per_case < 1:
        parser.error("--per-case must be positive")
    if args.output.exists():
        parser.error(f"use a new output directory: {args.output}")
    try:
        cases = load_suite(args.suite, args.case)
        trials = list(case_episodes(cases, args.per_case))
        modes = MODES if args.mode == "both" else (args.mode,)
        default = CHECKPOINT if CHECKPOINT.is_file() else PROJECT / "outputs/checkpoints/model_epoch_317.pth"
        checkpoint = (args.checkpoint or default).resolve(strict=True)
        os.environ.setdefault("USE_FLAX", "0")
        import torch

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable; use --device cpu or run with GPU access")
        configure_rendering(device)
        print(f"Results directory: {args.output}", flush=True)
        with ExitStack() as stack:
            planner = stack.enter_context(VisionPlanner(args.api_base, args.model)) if MODES[1] in modes else None
            evaluate(args, cases, trials, modes, planner, torch.device(device), checkpoint, torch)
    except (OSError, KeyError, TypeError, ValueError, PlannerError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
