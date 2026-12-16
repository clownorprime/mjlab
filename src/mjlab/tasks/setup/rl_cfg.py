"""RL configuration for the Unitree G1 velocity-to-kick setup task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def unitree_setup_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create the runner configuration for the hybrid-action setup task."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            class_name="mjlab.tasks.setup.rl:SetupActorModel",
            hidden_dims=(256, 256),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "mjlab.tasks.setup.rl:SetupDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(256, 256),
            activation="elu",
            obs_normalization=True,
        ),
        obs_groups={"actor": ("setup",), "critic": ("setup", "setup_active")},
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            schedule="fixed",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="setup_velocity_kick",
        logger="tensorboard",
        upload_model=False,
        save_interval=50,
        num_steps_per_env=64,
        max_iterations=10000,
    )
