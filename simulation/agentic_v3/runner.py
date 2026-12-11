"""Evaluate Robot-Use v3.1 with fresh or historical matched pure DP trials."""

import argparse
from contextlib import nullcontext
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

from ..agentic.planner import DEFAULT_API_BASE, DEFAULT_MODEL, PlannerError
from ..agentic.runner import CHECKPOINT, PROJECT, load_suite
from ..agentic_v2.runner import FIELDS as V2_FIELDS, SUITE, case_episodes


MODE = "robot_use_hybrid"
DP_MODE = "dp_only"
BASELINE = PROJECT / "results/robot_use_hybrid_1796828109609681147/comparison_summary.csv"
FIELDS = (*V2_FIELDS, "horizon", "historical", "baseline_initial_xyz_verified", "termination_reason", "planner_error")
BOOLEAN_FIELDS = (
    "process_success", "fixture_loaded", "opened", "liquid_recovery_success", "bin_success",
    "expert_exempt_success",
)
INTEGER_FIELDS = ("seed", "steps", "llm_calls", "api_requests", "prompt_tokens",
                  "completion_tokens", "total_tokens", "agent_turns")


def load_baseline(path, trials):
    if path is None:
        return [], {}
    selected = {(case["name"], seed) for case, seed, _ in trials}
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    baseline, initial = [], {}
    expected_positions = {
        (row["case"], row["seed"]): row["initial_bottle_xyz"]
        for row in metadata.get("episodes", []) if row["mode"] == "dp_only"
    }
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["case"], int(row["seed"])
            if row["mode"] != "dp_only" or key not in selected:
                continue
            horizon = row.get("horizon") or metadata.get("horizon")
            if horizon is None:
                raise ValueError("baseline requires a horizon column or adjacent JSON with the original horizon")
            entry = {field: row[field] for field in V2_FIELDS}
            entry.update({field: row[field].lower() == "true" for field in BOOLEAN_FIELDS})
            entry.update({field: int(row[field]) for field in INTEGER_FIELDS})
            entry.update(elapsed_s=float(row["elapsed_s"]), api_elapsed_s=float(row["api_elapsed_s"]),
                         other_contacts=json.loads(row["other_contacts"]), horizon=int(horizon), historical=True)
            baseline.append(entry)
            if key in expected_positions:
                initial[key] = expected_positions[key]
    keys = [(row["case"], row["seed"]) for row in baseline]
    if len(set(keys)) != len(keys) or set(keys) != selected:
        raise ValueError("historical DP CSV must contain exactly one dp_only row for each selected case and seed")
    return baseline, initial


def write_results(output, report):
    rows = report["baseline_episodes"] + report["episodes"]
    report["case_summary"] = []
    for case in report["cases"]:
        for mode in (DP_MODE, MODE):
            group = [row for row in rows if row["case"] == case["name"] and row["mode"] == mode]
            if group:
                report["case_summary"].append(dict(
                    case=case["name"], mode=mode, horizons=sorted({row["horizon"] for row in group}),
                    completed=len(group), process_successes=sum(row["process_success"] for row in group),
                    bin_successes=sum(row["bin_success"] for row in group),
                    process_without_extra_contacts=sum(
                        row["process_success"] and not row["other_contacts"] for row in group),
                    llm_calls=sum(row["llm_calls"] for row in group),
                ))
    json_path = output / "comparison_summary.json"
    pending = json_path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(json_path)
    csv_path = output / "comparison_summary.csv"
    pending = csv_path.with_suffix(".csv.tmp")
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for episode in rows:
            row = {field: episode.get(field) for field in FIELDS}
            row["other_contacts"] = json.dumps(row["other_contacts"], separators=(",", ":"))
            writer.writerow(row)
    pending.replace(csv_path)


def configure_rendering(device):
    os.environ.setdefault("MUJOCO_GL", "egl" if device == "cuda" else "osmesa")
    if os.environ["MUJOCO_GL"] == "osmesa":
        library = PROJECT / ".venv/osmesa/usr/lib/x86_64-linux-gnu"
        paths = os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if library.is_dir() and str(library) not in paths:
            os.environ["LD_LIBRARY_PATH"] = ":".join([str(library), *filter(None, paths)])
            os.execv(sys.executable, [sys.executable, "-m", __spec__.name, *sys.argv[1:]])


def evaluate(args, cases, trials, planner, device, checkpoint, torch):
    from robomimic.utils.file_utils import policy_from_checkpoint

    from ..agentic.episode import Episode
    from ..dual_arm_station import v11_opener_kwargs
    from ..eval_v11_joint import reset_episode, validate_policy
    from ..pipeline import Video
    from ..probe_v11_stress import FaultInjectedStation
    from .episode import RobotUseEpisode

    baseline, expected_positions = load_baseline(args.baseline_csv, trials)
    modes = (DP_MODE, MODE) if args.mode == "both" else (args.mode,)
    torch.set_num_threads(2)
    archive = torch.load(checkpoint, map_location="cpu", weights_only=False)
    opener = v11_opener_kwargs(archive["env_metadata"]["env_kwargs"])
    if opener != {"v11_concurrent": True}:
        raise ValueError("this benchmark requires a V11 concurrent joint DP checkpoint")
    policy = policy_from_checkpoint(ckpt_dict=archive, device=device)[0]
    del archive
    history = validate_policy(policy, v11_passive=True)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(version="robot_use_v3.1", checkpoint=str(checkpoint), device=str(device),
                  renderer=os.environ["MUJOCO_GL"], planner=args.model if planner else None,
                  modes=modes, horizon=args.horizon,
                  settle_steps=10, hybrid_stop_on_process_success=MODE in modes,
                  max_agent_turns=args.max_agent_turns, cases=cases,
                  requested_episodes=len(trials) * len(modes), completed=False, episodes=[],
                  baseline_csv=str(args.baseline_csv) if args.baseline_csv else None,
                  baseline_episodes=baseline)
    write_results(args.output, report)
    with torch.inference_mode():
        for case, seed, offset in trials:
            name = case["name"]
            expected = expected_positions.get((name, seed))
            for mode in modes:
                progress = f'{len(report["episodes"]) + 1}/{report["requested_episodes"]}'
                print(f"[{progress}] {name} seed={seed} {mode} started", flush=True)
                started = time.monotonic()
                torch.manual_seed(seed)
                station = FaultInjectedStation(
                    scenario=case["scenario"], offset_xy=offset, jitter=case.get("jitter", 0.004),
                    **opener, v11=True, seed=seed, has_renderer=False, has_offscreen_renderer=False,
                    use_camera_obs=False, ignore_done=True,
                )
                out = args.output / name / mode
                video_path = out / f"seed{seed}.mp4"
                image_dir = out / f"seed{seed}_observations"
                try:
                    reset_episode(station, seed)
                    initial = station.bottle_pos.tolist()
                    verified = expected is not None
                    if verified and math.dist(initial, expected) > 1e-10:
                        raise ValueError(f"matched DP start position differs for {name} seed {seed}")
                    with (nullcontext() if args.no_video else Video(video_path, station)) as video:
                        if mode == DP_MODE:
                            result = Episode(station, policy, history, args.horizon, video=video).run()
                            result.update(agent_turns=0, agent_trace=[])
                            expected = initial
                        else:
                            episode = RobotUseEpisode(station, policy, history, args.horizon, video)
                            result = episode.run_agent(planner, args.max_agent_turns, image_dir)
                finally:
                    station.close()
                result.update(case=name, seed=seed, mode=mode, offset_xy=offset, horizon=args.horizon,
                              historical=False, baseline_initial_xyz_verified=verified,
                              elapsed_s=round(time.monotonic() - started, 3),
                              video=None if args.no_video else str(video_path.relative_to(args.output)),
                              observations=str(image_dir.relative_to(args.output)) if mode == MODE else None)
                report["episodes"].append(result)
                report["completed"] = (
                    len(report["episodes"]) == report["requested_episodes"]
                    and not any(row["planner_error"] for row in report["episodes"])
                )
                write_results(args.output, report)
                print(json.dumps({key: result[key] for key in FIELDS}, ensure_ascii=False), flush=True)
                if result["planner_error"]:
                    message = result["planner_error"]
                    if args.mode != "both" or message in (
                        "Tongji AGI HTTP 401", "Tongji AGI HTTP 403", "Tongji AGI HTTP 404",
                    ):
                        raise PlannerError(message)
                    print(f"{name} seed={seed} planner error: {message}", file=sys.stderr, flush=True)
    if not report["completed"]:
        raise PlannerError(f"Planner errors recorded in {args.output / 'comparison_summary.json'}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--seed", type=int, help="select this seed from the specified suite")
    parser.add_argument("--per-case", type=int, help="run only the first N seeds of each case")
    parser.add_argument("--mode", choices=(MODE, DP_MODE, "both"), default=MODE)
    parser.add_argument("--baseline-csv", type=Path, help="historical DP CSV for Hybrid-only runs")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / f"robot_use_v3_{time.time_ns()}")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-agent-turns", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=2500)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    if args.horizon < 10 or not 1 <= args.max_agent_turns <= 1000:
        parser.error("--horizon must be >= 10 and --max-agent-turns must be in 1..1000")
    if args.per_case is not None and args.per_case < 1:
        parser.error("--per-case must be positive")
    if args.seed is not None and (args.seed < 0 or args.per_case is not None):
        parser.error("--seed must be nonnegative and cannot be combined with --per-case")
    if args.mode == MODE and args.baseline_csv is None and BASELINE.is_file():
        args.baseline_csv = BASELINE
    if args.mode != MODE and args.baseline_csv is not None:
        parser.error("--baseline-csv is only used with --mode robot_use_hybrid")
    if args.output.exists():
        parser.error(f"use a new output directory: {args.output}")
    return args


def main():
    args = parse_args()
    try:
        cases = load_suite(args.suite, args.case)
        trials = [trial for trial in case_episodes(cases, args.per_case)
                  if args.seed is None or trial[1] == args.seed]
        if not trials:
            raise ValueError("no trial matches the selected cases and seed")
        default = CHECKPOINT if CHECKPOINT.is_file() else PROJECT / "outputs/checkpoints/model_epoch_317.pth"
        checkpoint = (args.checkpoint or default).resolve(strict=True)
        os.environ.setdefault("USE_FLAX", "0")
        import torch

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; use --device cpu or run with GPU access")
        configure_rendering(device)
        from .planner import VisionPlanner

        print(f"Results directory: {args.output}", flush=True)
        with (nullcontext() if args.mode == DP_MODE else VisionPlanner(args.api_base, args.model)) as planner:
            evaluate(args, cases, trials, planner, torch.device(device), checkpoint, torch)
    except (OSError, KeyError, TypeError, ValueError, PlannerError) as error:
        sys.exit(f"{error}")


if __name__ == "__main__":
    main()
