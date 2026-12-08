"""Compare V11 training step throughput on the same real demonstration windows.

Measures preprocessing plus an optimizer / EMA step; --end-to-end adds HDF5 loading.
The checkpoint and the running training process are not modified. Results from
a shared GPU are comparisons under contention, not full-epoch speed estimates.
"""

import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import time

import numpy as np


def legacy_process(model, batch):
    from robomimic.utils import tensor_utils as T

    observation_horizon = model.algo_config.horizon.observation_horizon
    prediction_horizon = model.algo_config.horizon.prediction_horizon
    filtered = dict(
        obs={key: value[:, :observation_horizon] for key, value in batch["obs"].items()},
        goal_obs=batch.get("goal_obs"),
        actions=batch["actions"][:, :prediction_horizon],
    )
    return T.to_device(T.to_float(filtered), model.device)


def legacy_backprop(net, optim, loss, max_grad_norm=None, retain_graph=False):
    import torch

    optim.zero_grad()
    loss.backward(retain_graph=retain_graph)
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
    norm = sum(p.grad.detach().norm(2).pow(2).item() for p in net.parameters() if p.grad is not None)
    optim.step()
    return norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="use an equivalent prepared dataset, e.g. a raw RGB cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--end-to-end", action="store_true", help="also measure the real shuffled DataLoader")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.batch_sizes) < 1 or args.steps < 1 or args.warmup < 0 or args.workers < 0:
        parser.error("batch sizes and steps must be positive; warmup must be nonnegative")
    if args.output.exists():
        parser.error("output must be a new path")

    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from torch.utils.data import DataLoader, default_collate
    from robomimic.algo import algo_factory
    from robomimic.config import config_factory
    from robomimic.utils import obs_utils as ObsUtils, train_utils as TrainUtils
    from robomimic.utils import tensor_utils as T, torch_utils as TorchUtils

    if not torch.cuda.is_available():
        parser.error("CUDA is required for this benchmark")
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_factory(checkpoint["algo_name"], dic=json.loads(checkpoint["config"]))
    torch.set_float32_matmul_precision(config.train.get("matmul_precision", "highest"))
    torch.backends.cudnn.benchmark = config.train.get("cudnn_benchmark", False)
    if config.train.get("cudnn_allow_tf32") is not None:
        torch.backends.cudnn.allow_tf32 = config.train.cudnn_allow_tf32
    if args.dataset:
        with config.values_unlocked():
            config.train.data = [{"path": str(args.dataset.resolve(strict=True)), "lang": None}]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        ObsUtils.initialize_obs_utils_with_config(config)
        dataset = TrainUtils.dataset_factory(config, checkpoint["shape_metadata"]["all_obs_keys"],
                                             filter_by_attribute=config.train.hdf5_filter_key)
    dataset.get_action_normalization_stats()
    obs_stats = dataset.get_obs_normalization_stats() if config.train.hdf5_normalize_obs else None
    examples = None
    if not args.end_to_end:
        indices = np.random.default_rng(13).choice(len(dataset), max(args.batch_sizes), replace=False)
        examples = [dataset[int(index)] for index in indices]
    dataset.close_and_delete_hdf5_handle()
    report = dict(
        checkpoint=str(args.checkpoint.resolve()), device=torch.cuda.get_device_name(),
        dataset=config.train.data[0]["path"],
        torch_version=torch.__version__, steps=args.steps, warmup=args.warmup,
        includes="real CPU batch preprocessing, GPU transfer, forward, backward, optimizer, EMA, metrics",
        excludes="validation, checkpoints" if args.end_to_end else "HDF5 loading, DataLoader workers, validation, checkpoints",
        end_to_end=args.end_to_end, workers=args.workers if args.end_to_end else None,
        note="shared GPU: concurrent training can affect timings; compare rows, not epoch estimates",
        variants=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    optimized_backprop = TorchUtils.backprop_for_loss

    for legacy, size in [(True, args.batch_sizes[0])] + [(False, size) for size in args.batch_sizes]:
        label = "legacy" if legacy else "optimized"
        print(f"benchmark {label}, batch {size}", flush=True)
        torch.manual_seed(13)
        with contextlib.redirect_stdout(io.StringIO()):
            model = algo_factory(config.algo_name, config,
                                 checkpoint["shape_metadata"]["all_shapes"],
                                 checkpoint["shape_metadata"]["ac_dim"], torch.device("cuda"))
            model.deserialize(checkpoint["model"], load_optimizers=True)
        model.set_train()
        loader = iterator = None
        if args.end_to_end:
            loader = DataLoader(dataset, batch_size=size, shuffle=True, num_workers=args.workers,
                                pin_memory=not legacy, persistent_workers=args.workers > 0,
                                generator=torch.Generator().manual_seed(13))
            iterator = iter(loader)
        else:
            batch = default_collate(examples[:size])
            if not legacy:
                batch = T.map_tensor(batch, lambda value: value.pin_memory())
        TorchUtils.backprop_for_loss = legacy_backprop if legacy else optimized_backprop
        times = []
        try:
            torch.cuda.reset_peak_memory_stats()
            for index in range(args.warmup + args.steps):
                torch.cuda.synchronize()
                start = time.perf_counter()
                if args.end_to_end:
                    batch = next(iterator)
                loaded = time.perf_counter()
                inputs = legacy_process(model, batch) if legacy else model.process_batch_for_training(batch)
                inputs = model.postprocess_batch_for_training(inputs, obs_normalization_stats=obs_stats)
                torch.cuda.synchronize()
                transferred = time.perf_counter()
                info = model.train_on_batch(inputs, epoch=1)
                model.on_gradient_step()
                metrics = model.log_info(info)
                torch.cuda.synchronize()
                end = time.perf_counter()
                if not np.isfinite(metrics["Loss"]):
                    raise RuntimeError("nonfinite training loss")
                if index >= args.warmup:
                    times.append([loaded - start, transferred - loaded, end - transferred, end - start])
            mean = np.mean(times, axis=0)
            result = dict(variant=label, batch_size=size, load_ms=mean[0] * 1000, process_ms=mean[1] * 1000,
                          train_ms=mean[2] * 1000, step_ms=mean[3] * 1000,
                          samples_per_s=size / mean[3],
                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                          loss=metrics["Loss"])
        except torch.cuda.OutOfMemoryError:
            result = dict(variant=label, batch_size=size, error="CUDA out of memory")
        finally:
            TorchUtils.backprop_for_loss = optimized_backprop
            del model, batch
            del iterator, loader
            if "inputs" in locals():
                del inputs
            gc.collect()
            torch.cuda.empty_cache()
        report["variants"].append(result)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
