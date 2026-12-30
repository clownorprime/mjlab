"""Small auxiliary rewards; kick rollout return remains the primary objective."""

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.setup.command import SetupCommand
from mjlab.tasks.tracking.mdp.observations import motion_anchor_pos_b
from mjlab.utils.lab_api.math import quat_error_magnitude


@dataclass
class PrepareRewardCfg:
    joint_position: float = 0.1
    joint_velocity: float = 0.05
    anchor: float = 0.1
    # Superseded by executed joint target continuity in env_cfg.py. Retained
    # for compatibility with saved configs and explicit CLI overrides.
    action_rate: float = 0.0
    torque: float = 1e-5
    joint_limit: float = 1.0
    time_cost: float = 0.1


def prepare_reward_terms(
    env: ManagerBasedRlEnv, cfg: PrepareRewardCfg
) -> dict[str, torch.Tensor]:
    command = env.command_manager.get_term("motion")
    assert isinstance(command, SetupCommand)
    data = env.scene["robot"].data
    q = (data.joint_pos - command.joint_pos).square().mean(-1)
    dq = (data.joint_vel - command.joint_vel).square().mean(-1)
    pos = motion_anchor_pos_b(env, "motion").square().sum(-1)
    ori = quat_error_magnitude(
        command.robot_anchor_quat_w, command.anchor_quat_w
    ).square()
    action_rate = (
        (env.action_manager.action - env.action_manager.prev_action).square().sum(-1)
    )
    limits = data.soft_joint_pos_limits
    limit_error = (limits[..., 0] - data.joint_pos).clamp_min(0)
    limit_error += (data.joint_pos - limits[..., 1]).clamp_min(0)
    terms = {
        "joint_position": cfg.joint_position * torch.exp(-q / 0.25),
        "joint_velocity": cfg.joint_velocity * torch.exp(-dq / 4),
        "anchor": cfg.anchor * torch.exp(-pos / 0.09 - ori / 0.16),
        "action_rate": -cfg.action_rate * action_rate,
        "torque": -cfg.torque * data.actuator_force.square().sum(-1),
        "joint_limit": -cfg.joint_limit * limit_error.sum(-1),
        "time_cost": torch.full_like(q, -cfg.time_cost),
    }
    return {name: value * env.step_dt for name, value in terms.items()}


def prepare_reward(env: ManagerBasedRlEnv, cfg: PrepareRewardCfg) -> torch.Tensor:
    return torch.stack(list(prepare_reward_terms(env, cfg).values())).sum(0)


def fallen(env: ManagerBasedRlEnv) -> torch.Tensor:
    data = env.scene["robot"].data
    height = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (height < 0.35) | (data.projected_gravity_b[:, 2] > -0.3)
