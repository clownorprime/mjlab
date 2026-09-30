from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    subtract_frame_transforms,
)

from .commands import MotionCommand

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def motion_anchor_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_body_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)

def ball_mask(env: ManagerBasedRlEnv, has_ball: bool) -> torch.Tensor:
    return torch.full(
            (env.num_envs, 1),
            float(has_ball),
            device=env.device
            )

def ball_pos_b(env: ManagerBasedRlEnv, 
               has_ball: bool,
               ball_name: str = "ball",
               asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
               ) -> torch.Tensor :
    if not has_ball:
        return torch.zeros((env.num_envs, 3), device=env.device)
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]
    rel_pos_w = ball.data.root_link_pos_w - robot.data.root_link_pos_w
    return quat_apply_inverse(robot.data.root_link_quat_w, rel_pos_w)

def ball_lin_vel_b(env: ManagerBasedRlEnv,
                   has_ball: bool,
                   ball_name: str = "ball",
                   asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
                   ) -> torch.Tensor:
    if not has_ball:
        return torch.zeros((env.num_envs, 3), device=env.device)
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]

    rel_vel_w = ball.data.root_link_vel_w[:, 0:3] - robot.data.root_link_vel_w[:, 0:3]
    return quat_apply_inverse(robot.data.root_link_quat_w, rel_vel_w)


def goal_pos_b(
    env: ManagerBasedRlEnv,
    goal_name: str = "goal",
    has_goal: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    if not has_goal:
        return torch.zeros((env.num_envs, 3), device=env.device)
    """Return the goal position in the robot anchor frame."""
    robot: Entity = env.scene[asset_cfg.name]
    goal: Entity = env.scene[goal_name]
    rel_pos_w = goal.data.root_link_pos_w - robot.data.root_link_pos_w
    return quat_apply_inverse(robot.data.root_link_quat_w, rel_pos_w)
