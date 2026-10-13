"""RL configuration for Unitree G1 velocity task."""

from dataclasses import dataclass, field
from pathlib import Path

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from .amp_env_cfgs import AMP_ANCHOR_NAME, AMP_BODY_NAMES


@dataclass
class G1AmpRunnerCfg(RslRlOnPolicyRunnerCfg):
    amp: dict = field(default_factory=dict)


def unitree_g1_amp_ppo_runner_cfg() -> G1AmpRunnerCfg:
    """Configure expert motion loading and AMP discriminator training."""
    base = unitree_g1_ppo_runner_cfg()
    base.algorithm.class_name = "mjlab.rl.amp:AMPPPO"
    base.experiment_name = "g1_amp_velocity"
    return G1AmpRunnerCfg(
        **{
            name: getattr(base, name)
            for name in RslRlOnPolicyRunnerCfg.__dataclass_fields__
        },
        amp={
            "motion_file": str(
                Path(__file__).resolve().parents[6] / "motions" / "mjlab-amp" / "npz"
            ),
            "body_names": AMP_BODY_NAMES,
            "anchor_name": AMP_ANCHOR_NAME,
            "hidden_dims": (1024, 512, 256),
            "reward_coef": 0.1,
            "task_reward_lerp": 0.75,
        },
    )


def unitree_g1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Create RL runner configuration for Unitree G1 velocity task."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="g1_velocity",
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=30_000,
    )
