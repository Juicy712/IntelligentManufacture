"""Explicit reference model profiles for V11 visual Diffusion Policy training."""

PROFILES = {
    "robotwin": dict(
        backbone="ResNet18Conv", pretrained=False, imagenet_norm=True,
        pooling="SpatialMeanPool", feature_dimension=None,
        observation_horizon=3, prediction_horizon=16, action_horizon=8,
        diffusion_step_embed_dim=128, down_dims=[256, 512, 1024],
        warmup_steps=500, batch_size=128, drop_last=True, crop_fraction=None,
        epochs=600, seed=42, workers=0, validation_ratio=0.02, checkpoint_every=200,
        reference="RoboTwin policy/DP/diffusion_policy/config/robot_dp_14.yaml",
    ),
    "paper": dict(
        backbone="ResNet18Conv", pretrained=False, imagenet_norm=False,
        pooling="SpatialSoftmax", feature_dimension=64,
        observation_horizon=2, prediction_horizon=16, action_horizon=8,
        diffusion_step_embed_dim=128, down_dims=[512, 1024, 2048],
        warmup_steps=500, batch_size=64, drop_last=False, crop_fraction=76 / 84,
        epochs=3050, seed=42, workers=8, validation_ratio=0.02, checkpoint_every=50,
        reference="https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/train_diffusion_unet_hybrid_workspace.yaml",
    ),
    "legacy": dict(
        backbone="ShallowConv", pretrained=False, imagenet_norm=False,
        pooling="SpatialSoftmax", feature_dimension=64,
        observation_horizon=2, prediction_horizon=16, action_horizon=8,
        diffusion_step_embed_dim=64, down_dims=[64, 128, 256],
        warmup_steps=300, batch_size=128, drop_last=False, crop_fraction=None,
        epochs=600, seed=13, workers=6, validation_ratio=None, checkpoint_every=100,
        reference="previous project lightweight baseline; not a paper reproduction",
    ),
}


def configure_policy(config, profile):
    """Set every architecture-sensitive option instead of inheriting small defaults."""
    recipe = PROFILES[profile]
    core = dict(backbone_class=recipe["backbone"], pool_class=recipe["pooling"],
                feature_dimension=recipe["feature_dimension"], flatten=True)
    if profile != "legacy":
        core["backbone_kwargs"] = dict(pretrained=False, input_coord_conv=False,
                                       imagenet_norm=recipe["imagenet_norm"])
    config.observation.encoder.rgb.core_kwargs = core
    config.observation.encoder.rgb.obs_randomizer_class = None
    config.observation.encoder.rgb.obs_randomizer_kwargs = {}
    if recipe["crop_fraction"] is not None:
        config.observation.encoder.rgb.obs_randomizer_class = "RelativeCropRandomizer"
        config.observation.encoder.rgb.obs_randomizer_kwargs = dict(
            crop_fraction=recipe["crop_fraction"], num_crops=1, pos_enc=False)
    config.algo.horizon.observation_horizon = recipe["observation_horizon"]
    config.algo.horizon.prediction_horizon = recipe["prediction_horizon"]
    config.algo.horizon.action_horizon = recipe["action_horizon"]
    config.train.frame_stack = recipe["observation_horizon"]
    config.train.seq_length = recipe["prediction_horizon"]
    config.train.drop_last = recipe["drop_last"]
    config.train.pad_seq_length_steps = None if profile == "legacy" else recipe["action_horizon"] - 1
    # RoboTwin's ResNet performs its own ImageNet normalization on [0,1] RGB.
    config.train.hdf5_normalize_obs = profile == "paper"
    config.train.obs_normalization_mode = "dp_range"
    config.algo.unet.diffusion_step_embed_dim = recipe["diffusion_step_embed_dim"]
    config.algo.unet.down_dims = list(recipe["down_dims"])
    config.algo.unet.kernel_size = 5
    config.algo.unet.n_groups = 8
    config.algo.ddpm.enabled = profile != "legacy"
    config.algo.ddim.enabled = profile == "legacy"
    config.algo.ddpm.num_train_timesteps = 100
    config.algo.ddpm.num_inference_timesteps = 100
    config.algo.ddpm.beta_schedule = "squaredcos_cap_v2"
    config.algo.ddpm.clip_sample = True
    config.algo.ddpm.prediction_type = "epsilon"
    config.algo.ema.enabled = True
    config.algo.ema.power = 0.75
    config.algo.optim_params.policy.optimizer_type = "adamw"
    config.algo.optim_params.policy.betas = [0.9, 0.999] if profile == "legacy" else [0.95, 0.999]
    config.algo.optim_params.policy.eps = 1e-8
    config.algo.optim_params.policy.learning_rate.initial = 1e-4
    config.algo.optim_params.policy.learning_rate.warmup_steps = recipe["warmup_steps"]
    config.algo.optim_params.policy.learning_rate.scheduler_type = "cosine"
    config.algo.optim_params.policy.regularization.L2 = 1e-6
    config.experiment.ckpt_path = None
    return dict(recipe)
