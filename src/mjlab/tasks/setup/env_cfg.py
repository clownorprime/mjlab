"""G1 velocity → setup → kick configuration with smooth handoff rewards."""

from dataclasses import fields
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.setup.command import SetupCommandCfg
from mjlab.tasks.setup.observations import approach_velocity, setup_time
from mjlab.tasks.setup.rewards import fallen
from mjlab.tasks.tracking.config.g1.soccer_flat_env_cfg import (
    unitree_g1_flat_soccer_stage_ii_tracking_env_cfg,
)
from mjlab.tasks.tracking.mdp import projected_gravity
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

REPO_ROOT = Path(__file__).resolve().parents[4]


def joint_target_continuity(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Squared executed target change, normalized by each joint's action scale."""
    delta = getattr(env, "setup_target_delta_normalized", None)
    mask = getattr(env, "walk_kick_smooth_mask", None)
    if delta is None or mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.where(mask, delta.square().mean(-1), 0.0)


def kick_handoff_matching(
    env: ManagerBasedRlEnv,
    joint_pos_std: float = 0.5,
    joint_vel_std: float = 2.0,
    pelvis_height_std: float = 0.1,
    pelvis_orientation_std: float = 0.4,
    pelvis_lin_vel_std: float = 0.5,
    pelvis_ang_vel_std: float = 1.0,
) -> torch.Tensor:
    """One-off cost of the pre-switch state relative to kick frame zero.

    Divide by dt here so RewardManager's dt scaling preserves the weight of
    this discrete decision. With scaling disabled, no compensation is needed.
    """
    errors = getattr(env, "kick_handoff_errors", None)
    if errors is None:
        return torch.zeros(env.num_envs, device=env.device)
    stds = (
        joint_pos_std,
        joint_vel_std,
        pelvis_height_std,
        pelvis_orientation_std,
        pelvis_lin_vel_std,
        pelvis_ang_vel_std,
    )
    if any(std <= 0 for std in stds):
        raise ValueError("Handoff matching standard deviations must be positive")
    names = (
        "joint_pos",
        "joint_vel",
        "pelvis_height",
        "pelvis_orientation",
        "pelvis_lin_vel",
        "pelvis_ang_vel",
    )
    cost = sum(errors[name] / std**2 for name, std in zip(names, stds, strict=True))
    scale = env.step_dt if env.cfg.scale_rewards_by_dt else 1.0
    return cost / scale


def walk_kick_reward(
    env: ManagerBasedRlEnv,
    joint_weight: float = 1.0,
    pelvis_weight: float = 1.0,
    joint_std: float = 0.02,
    pelvis_std: float = 0.002,
) -> torch.Tensor:
    """Position smoothness cost; use a negative reward weight.

    Compare the next position with constant-velocity extrapolation of the
    pre-step state. This penalizes abrupt changes in joint/pelvis motion while
    allowing steady movement. Std values are in radians/metres at 0.02 s;
    scale them with dt squared to measure acceleration at other control rates.
    SetupEnv snapshots state before physics, including at both handoffs and
    after cache restoration, so resets never enter the finite difference.
    """
    if joint_std <= 0 or pelvis_std <= 0:
        raise ValueError("Smoothness standard deviations must be positive")
    previous = getattr(env, "walk_kick_previous_state", None)
    mask = getattr(env, "walk_kick_smooth_mask", None)
    if previous is None or mask is None:
        return torch.zeros(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    data = robot.data
    pelvis_id = robot.body_names.index("pelvis")
    joint_error = data.joint_pos - previous["joint_pos"]
    joint_error = joint_error - previous["joint_vel"] * env.step_dt
    pelvis_error = data.body_link_pos_w[:, pelvis_id] - previous["pelvis_pos"]
    pelvis_error = pelvis_error - previous["pelvis_vel"] * env.step_dt
    dt_scale = (env.step_dt / 0.02) ** 2
    cost = joint_weight * (joint_error / (joint_std * dt_scale)).square().mean(-1)
    cost += pelvis_weight * (pelvis_error / (pelvis_std * dt_scale)).square().sum(-1)
    # The mask uses the phase BEFORE action routing: include the first kick
    # step, whose switch is chosen by setup, but exclude the frozen kick tail.
    return torch.where(mask, cost, 0.0)


def setup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_soccer_stage_ii_tracking_env_cfg(play=play)
    cfg.rewards["joint_target_continuity"] = RewardTermCfg(
        func=joint_target_continuity,
        weight=-0.1,
    )
    cfg.rewards["kick_handoff_matching"] = RewardTermCfg(
        func=kick_handoff_matching,
        weight=-0.1,
        params={
            "joint_pos_std": 0.5,
            "joint_vel_std": 2.0,
            "pelvis_height_std": 0.1,
            "pelvis_orientation_std": 0.4,
            "pelvis_lin_vel_std": 0.5,
            "pelvis_ang_vel_std": 1.0,
        },
    )
    cfg.rewards["walk_kick_smooth"] = RewardTermCfg(
        func=walk_kick_reward,
        weight=-0.1,
        params={
            "joint_weight": 1.0,
            "pelvis_weight": 1.0,
            "joint_std": 0.02,
            "pelvis_std": 0.002,
        },
    )
    source = cfg.commands["motion"]
    cfg.commands["motion"] = SetupCommandCfg(
        **{f.name: getattr(source, f.name) for f in fields(source)}
    )
    command = cfg.commands["motion"]
    assert isinstance(command, SetupCommandCfg)
    command.set_motion_files(
        [
            str(p)
            for p in sorted((REPO_ROOT / "motions/mjlab-soccer-standard").glob("*.npz"))
        ]
    )
    command.debug_vis = False
    cfg.scene.num_envs = 16
    cfg.episode_length_s = 60
    cfg.auto_reset = True
    cfg.events.pop("push_robot", None)
    cfg.events.pop("reset_ball", None)
    cfg.events.pop("reset_goal", None)
    cfg.curriculum = {}
    cfg.metrics = {}
    cfg.terminations = {"fallen": TerminationTermCfg(func=fallen)}
    cfg.observations["actor"].enable_corruption = False
    terms = dict(cfg.observations["actor"].terms)
    terms["gravity"] = ObservationTermCfg(func=projected_gravity)
    terms["setup_time"] = ObservationTermCfg(func=setup_time)
    cfg.observations["setup"] = ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=False,
    )
    velocity_cfg = unitree_g1_flat_env_cfg(play=True)
    velocity_terms = dict(velocity_cfg.observations["actor"].terms)
    velocity_terms["command"] = ObservationTermCfg(func=approach_velocity)
    cfg.observations["velocity"] = ObservationGroupCfg(
        terms=velocity_terms,
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
