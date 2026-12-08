"""Regression checks for transfer and logging optimizations in the local patch."""

import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import h5py
import numpy as np

from .benchmark_v11_training import legacy_backprop, legacy_process


class TrainingPerformanceTests(unittest.TestCase):
    def test_rgb_cache_preserves_virtual_images_actions_and_splits(self):
        from .cache_v11_rgb import materialize

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rgb = np.random.default_rng(13).integers(0, 256, (5, 8, 10, 3), dtype=np.uint8)
            actions = np.arange(15, dtype=np.float32).reshape(5, 3)
            with h5py.File(directory / "pixels.hdf5", "w") as pixels:
                pixels.create_dataset("rgb", data=rgb, compression="lzf")
            source, cached = directory / "view.hdf5", directory / "cache.hdf5"
            with h5py.File(source, "w") as view:
                view.create_dataset("mask/train", data=[b"demo_0"])
                view.create_group("data").attrs["env_args"] = '{"env_kwargs":{"v11_simple":true}}'
                view.create_dataset("data/demo_0/arm0_position", data=actions)
                layout = h5py.VirtualLayout(rgb.shape, dtype=rgb.dtype)
                layout[:] = h5py.VirtualSource(str(directory / "pixels.hdf5"), "rgb", rgb.shape)
                view.create_virtual_dataset("data/demo_0/obs/camera_image", layout)
            result = materialize(source, cached, block_size=2)
            self.assertEqual(result["verified_bytes"], rgb.nbytes)
            with h5py.File(cached, "r") as copy, h5py.File(source, "r") as original:
                image = copy["data/demo_0/obs/camera_image"]
                self.assertTrue(copy.attrs["rgb_cache_complete"])
                self.assertFalse(image.is_virtual)
                self.assertIsNone(image.compression)
                self.assertIsNone(image.chunks)
                self.assertTrue(np.array_equal(image[:], rgb))
                self.assertEqual(image.attrs["rgb_sha256"], hashlib.sha256(rgb.tobytes()).hexdigest())
                self.assertTrue(np.array_equal(copy["data/demo_0/arm0_position"][:], actions))
                self.assertTrue(np.array_equal(copy["mask/train"][:], original["mask/train"][:]))
                self.assertEqual(copy["data"].attrs["env_args"], original["data"].attrs["env_args"])
                self.assertTrue(original["data/demo_0/obs/camera_image"].is_virtual)
            with self.assertRaises(FileExistsError):
                materialize(source, cached)

    def test_logging_change_preserves_optimizer_updates(self):
        from robomimic.utils.torch_utils import backprop_for_loss

        for clipping in (None, 0.1):
            torch.manual_seed(13)
            model = torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.GELU(), torch.nn.Linear(16, 3))
            reference = copy.deepcopy(model)
            optimizer = torch.optim.AdamW(model.parameters())
            reference_optimizer = torch.optim.AdamW(reference.parameters())
            inputs, targets = torch.randn(8, 5), torch.randn(8, 3)
            for _ in range(3):
                actual = backprop_for_loss(model, optimizer,
                                          torch.nn.functional.mse_loss(model(inputs), targets), clipping)
                expected = legacy_backprop(reference, reference_optimizer,
                                           torch.nn.functional.mse_loss(reference(inputs), targets), clipping)
                self.assertAlmostEqual(actual, expected, places=6)
                for value, original in zip(model.parameters(), reference.parameters()):
                    self.assertTrue(torch.equal(value, original))

    def check_preprocessing(self, device):
        import os
        os.environ.setdefault("USE_FLAX", "0")
        from robomimic.algo.diffusion_policy import DiffusionPolicyUNet
        from robomimic.utils import tensor_utils as T

        torch.manual_seed(13)
        model = SimpleNamespace(
            algo_config=SimpleNamespace(horizon=SimpleNamespace(
                observation_horizon=2, prediction_horizon=16, action_horizon=8)),
            action_check_done=False, device=device)
        batch = dict(obs=dict(
            camera=torch.randint(0, 256, (3, 3, 8, 10, 3), dtype=torch.uint8),
            eef=torch.randn(3, 3, 3, dtype=torch.float64)),
            actions=torch.rand(3, 17, 19, dtype=torch.float64) * 2 - 1)
        original = copy.deepcopy(batch)
        if device.type == "cuda":
            batch = T.map_tensor(batch, lambda value: value.pin_memory())
        expected = legacy_process(model, batch)
        actual = DiffusionPolicyUNet.process_batch_for_training(model, batch)
        self.assertIsNone(actual["goal_obs"])
        for key in ("camera", "eef"):
            self.assertTrue(torch.equal(actual["obs"][key], expected["obs"][key]))
            self.assertEqual(actual["obs"][key].dtype, torch.float32)
            self.assertTrue(torch.equal(batch["obs"][key], original["obs"][key]))
        self.assertTrue(torch.equal(actual["actions"], expected["actions"]))
        self.assertEqual(actual["actions"].shape, (3, 16, 19))

    def test_preprocessing_cpu(self):
        self.check_preprocessing(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_preprocessing_cuda(self):
        self.check_preprocessing(torch.device("cuda"))


if __name__ == "__main__":
    unittest.main()
