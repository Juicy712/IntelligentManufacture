"""Materialize a prepared V11 training view as a verified, uncompressed cache.

Keeps every image pixel, action, split and environment attribute. Originals are
read-only. The destination is published only after all copied RGB blocks match.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np


def materialize(source, output, block_size=64):
    source, output = source.resolve(strict=True), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as original:
        required = sum(demo["obs"][key].size * demo["obs"][key].dtype.itemsize
                       for demo in original["data"].values() for key in demo["obs"]
                       if key.endswith("_image"))
        if shutil.disk_usage(output.parent).free < required * 1.1 + 2**30:
            raise RuntimeError(f"cache requires at least {required * 1.1 / 2**30 + 1:.1f} GiB free")
        partial = output.with_suffix(output.suffix + ".partial")
        start = time.perf_counter()
        checked = count = 0
        with h5py.File(partial, "x", libver="latest") as cached:
            cached.attrs.update(dict(original.attrs))
            cached.attrs.update(rgb_cache_source=str(source), rgb_cache_complete=False)
            for key in original:
                if key != "data":
                    original.copy(key, cached)
            data = cached.create_group("data")
            data.attrs.update(dict(original["data"].attrs))
            names = sorted(original["data"], key=lambda name: int(name.split("_")[-1]))
            for index, name in enumerate(names):
                demo = original["data"][name]
                target = data.create_group(name)
                target.attrs.update(dict(demo.attrs))
                for key in demo:
                    if key != "obs":
                        demo.copy(key, target)
                obs = target.create_group("obs")
                obs.attrs.update(dict(demo["obs"].attrs))
                for key in demo["obs"]:
                    if not key.endswith("_image"):
                        demo["obs"].copy(key, obs)
                        continue
                    image = demo["obs"][key]
                    if image.ndim != 4 or image.dtype != np.uint8 or image.shape[-1] != 3:
                        raise ValueError(f"expected uint8 RGB: {image.name}")
                    copy = obs.create_dataset(key, shape=image.shape, dtype=image.dtype)
                    copy.attrs.update(dict(image.attrs))
                    digest = hashlib.sha256()
                    for first in range(0, len(image), block_size):
                        stop = min(len(image), first + block_size)
                        pixels = image[first:stop]
                        copy[first:stop] = pixels
                        if not np.array_equal(copy[first:stop], pixels):
                            raise RuntimeError(f"RGB copy verification failed: {image.name}[{first}:{stop}]")
                        digest.update(pixels.tobytes())
                        checked += pixels.nbytes
                    copy.attrs["rgb_sha256"] = digest.hexdigest()
                    count += 1
                if (index + 1) % 10 == 0 or index + 1 == len(names):
                    print(f"cache {index + 1}/{len(names)} episodes, {checked / 2**30:.2f} GiB verified, "
                          f"{time.perf_counter() - start:.1f}s", flush=True)
            cached.attrs["rgb_cache_complete"] = True
    # Publish without replacing a destination created by another process.
    os.link(partial, output)
    partial.unlink()
    return dict(source=str(source), output=str(output), rgb_arrays=count,
                verified_bytes=checked, seconds=time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="prepared training dataset.hdf5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(materialize(args.source, args.output)), flush=True)


if __name__ == "__main__":
    main()
