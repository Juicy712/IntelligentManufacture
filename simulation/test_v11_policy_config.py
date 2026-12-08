"""Reference-conformance tests for the scratch-trained ResNet-18 profiles."""

import os
os.environ.setdefault("USE_FLAX", "0")

import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch
import torchvision
from torch.utils.data import default_collate

from robomimic.config import config_factory
from robomimic.models.obs_core import CropRandomizer, RelativeCropRandomizer, VisualCore
from robomimic.algo.diffusion_policy import DiffusionPolicyUNet, replace_bn_with_gn
from robomimic.algo.algo import Algo, RolloutPolicy
from robomimic.utils import obs_utils as ObsUtils, train_utils as TrainUtils

from .v11_policy_config import configure_policy


class ReferencePolicyTests(unittest.TestCase):
    def test_robotwin_resnet_matches_torchvision_reference(self):
        torch.set_num_threads(2)
        torch.manual_seed(13)
        constructor = torchvision.models.resnet18
        with patch("robomimic.models.base_nets.vision_models.resnet18", wraps=constructor) as create:
            encoder = VisualCore(
                input_shape=(3, 96, 96), backbone_class="ResNet18Conv",
                backbone_kwargs=dict(pretrained=False, imagenet_norm=True),
                pool_class="SpatialMeanPool", feature_dimension=None)
            self.assertIsNone(create.call_args.kwargs["weights"])
        encoder = replace_bn_with_gn(encoder).eval()
        reference = replace_bn_with_gn(constructor(weights=None)).eval()
        reference.fc = torch.nn.Identity()
        reference_body = torch.nn.Sequential(*list(reference.children())[:-2])
        reference_body.load_state_dict(encoder.backbone.nets.state_dict(), strict=True)
        image = torch.rand(2, 3, 96, 96)
        normalized = torchvision.transforms.functional.normalize(
            image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        with torch.no_grad():
            torch.testing.assert_close(encoder(image), reference(normalized), rtol=1e-6, atol=1e-7)
        self.assertEqual(encoder.output_shape((3, 96, 96)), [512])
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in encoder.modules()))
        self.assertTrue(any(isinstance(m, torch.nn.GroupNorm) for m in encoder.modules()))
        self.assertFalse(any(isinstance(m, torch.nn.Linear) for m in encoder.modules()))

    def test_robotwin_recipe_has_reference_dimensions_and_optimizer(self):
        config = config_factory("diffusion_policy")
        configure_policy(config, "robotwin")
        self.assertEqual(list(config.algo.unet.down_dims), [256, 512, 1024])
        self.assertEqual(config.algo.unet.diffusion_step_embed_dim, 128)
        self.assertEqual(config.algo.horizon.observation_horizon, 3)
        self.assertEqual(config.algo.horizon.prediction_horizon, 16)
        self.assertEqual(config.algo.horizon.action_horizon, 8)
        self.assertEqual(list(config.algo.optim_params.policy.betas), [0.95, 0.999])
        self.assertEqual(config.algo.optim_params.policy.learning_rate.warmup_steps, 500)
        self.assertTrue(config.algo.ddpm.enabled)
        self.assertFalse(config.algo.ddim.enabled)
        self.assertIsNone(config.experiment.ckpt_path)
        self.assertTrue(config.train.drop_last)
        self.assertFalse(config.train.hdf5_normalize_obs)

    def test_paper_profile_retains_spatial_softmax_and_official_unet(self):
        config = config_factory("diffusion_policy")
        configure_policy(config, "paper")
        self.assertEqual(config.observation.encoder.rgb.core_kwargs["pool_class"], "SpatialSoftmax")
        self.assertFalse(config.observation.encoder.rgb.core_kwargs["backbone_kwargs"]["pretrained"])
        self.assertFalse(config.observation.encoder.rgb.core_kwargs["backbone_kwargs"]["imagenet_norm"])
        self.assertEqual(list(config.algo.unet.down_dims), [512, 1024, 2048])
        self.assertEqual(config.algo.horizon.observation_horizon, 2)
        self.assertEqual(config.observation.encoder.rgb.obs_randomizer_class, "RelativeCropRandomizer")
        self.assertAlmostEqual(config.observation.encoder.rgb.obs_randomizer_kwargs["crop_fraction"], 76 / 84)

    def test_native_resolution_crops_preserve_pixels_in_training_and_inference(self):
        for size, crop_size in ((96, 87), (160, 145)):
            crop = RelativeCropRandomizer((3, size, size))
            reference = CropRandomizer((3, size, size), crop_size, crop_size)
            pixels = torch.arange(2 * 3 * size * size).reshape(2, 3, size, size).float()
            torch.manual_seed(42)
            actual = crop.forward_in(pixels)
            torch.manual_seed(42)
            expected = reference.forward_in(pixels)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            crop.eval()
            reference.eval()
            torch.testing.assert_close(crop.forward_in(pixels), reference.forward_in(pixels), rtol=0, atol=0)
            self.assertEqual(crop.output_shape_in(), [3, crop_size, crop_size])

    def test_reference_normalization_padding_and_rollout_are_consistent(self):
        config = config_factory("diffusion_policy")
        configure_policy(config, "paper")
        config.experiment.validate = True
        config.train.hdf5_cache_mode = "low_dim"
        config.train.hdf5_load_next_obs = False
        config.train.hdf5_filter_key = "train"
        config.train.hdf5_validation_filter_key = "valid"
        config.train.dataset_keys = ("position",)
        config.train.action_keys = ["position"]
        config.train.action_config = dict(position=dict(normalization="dp_range"))
        config.observation.modalities.obs.rgb = ["camera_image"]
        config.observation.modalities.obs.low_dim = ["eef_pos", "eef_quat", "gripper_qpos"]
        ObsUtils.initialize_obs_utils_with_config(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.hdf5"
            with h5py.File(path, "w") as file:
                for demo in range(2):
                    group = file.create_group(f"data/demo_{demo}")
                    group.attrs["num_samples"] = 24
                    positions = np.repeat(np.linspace(demo * 2, demo * 2 + 1, 24)[:, None], 3, axis=1)
                    group.create_dataset("position", data=positions)
                    group.create_dataset("obs/eef_pos", data=positions)
                    group.create_dataset("obs/eef_quat", data=np.tile([0., 0., 0., 1.], (24, 1)))
                    group.create_dataset("obs/gripper_qpos", data=np.zeros((24, 1)))
                    rgb = np.zeros((24, 8, 10, 3), np.uint8)
                    rgb[:, :, :, 0] = 255
                    group.create_dataset("obs/camera_image", data=rgb)
                file.create_dataset("mask/train", data=[b"demo_0"])
                file.create_dataset("mask/valid", data=[b"demo_1"])
            config.train.data = [dict(path=str(path), lang=None)]
            train, valid = TrainUtils.load_data_for_training(config, list(config.all_obs_keys))
            try:
                self.assertEqual(len(train), 17)  # Tp=16, left pad=1, right pad=7
                self.assertEqual(len(valid), 17)
                stats = train.get_obs_normalization_stats()
                valid_stats = valid.get_obs_normalization_stats()
                for key in stats:
                    for stat in ("offset", "scale"):
                        np.testing.assert_array_equal(stats[key][stat], valid_stats[key][stat])
                np.testing.assert_allclose(stats["eef_pos"]["offset"], 1.5)
                np.testing.assert_allclose(stats["eef_pos"]["scale"], 1.5)
                dummy = SimpleNamespace(algo_config=config.algo, global_config=config,
                                        action_check_done=False, device=torch.device("cpu"))
                sample = train[16]
                processed = DiffusionPolicyUNet.process_batch_for_training(dummy, default_collate([sample]))
                processed = Algo.postprocess_batch_for_training(dummy, processed, stats)
                indices = np.clip(np.arange(15, 31), 0, 23)
                expected_actions = (np.repeat((indices / 23)[:, None], 3, axis=1) - 1.5) / 1.5
                np.testing.assert_allclose(processed["actions"][0], expected_actions, atol=1e-7)
                self.assertEqual(tuple(processed["obs"]["camera_image"].shape), (1, 2, 3, 8, 10))
                self.assertTrue(torch.all(processed["obs"]["camera_image"][:, :, 0] == 1))
                self.assertTrue(torch.all(processed["obs"]["camera_image"][:, :, 1:] == -1))
                self.assertTrue(torch.all(processed["obs"]["gripper_qpos"] == 0))
                np.testing.assert_array_equal(processed["obs"]["eef_quat"][0, 0], [0, 0, 0, 1])
                raw = {key: value.copy() for key, value in sample["obs"].items()}
                rollout = RolloutPolicy(dummy, obs_normalization_stats=stats)
                prepared = rollout._prepare_observation(raw)
                for key in prepared:
                    torch.testing.assert_close(prepared[key], processed["obs"][key], rtol=0, atol=0)
                first = train[0]
                np.testing.assert_array_equal(first["obs"]["eef_pos"][0], first["obs"]["eef_pos"][1])
            finally:
                train.close_and_delete_hdf5_handle()
                valid.close_and_delete_hdf5_handle()

    def test_checkpoint_pruning_retains_best_periodic_and_final_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            files = {f"model_epoch_{epoch}_best_validation_{loss}.pth"
                     for epoch, loss in ((1, 9), (2, 8), (3, 7), (4, 6), (5, 5), (6, 4), (50, 10), (100, 11))}
            for name in files | {"last.pth", "model_epoch_7.pth"}:
                (path / name).touch()
            TrainUtils.prune_validation_checkpoints(path, 3, 50, [1])
            self.assertEqual({p.name for p in path.iterdir()}, {
                "model_epoch_1_best_validation_9.pth", "model_epoch_4_best_validation_6.pth",
                "model_epoch_5_best_validation_5.pth", "model_epoch_6_best_validation_4.pth",
                "model_epoch_50_best_validation_10.pth", "model_epoch_100_best_validation_11.pth",
                "last.pth", "model_epoch_7.pth"})


if __name__ == "__main__":
    unittest.main()
