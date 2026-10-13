from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    subtract_frame_transforms,
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_DEFAULT_AMP_ENTITY_CFG = SceneEntityCfg("robot", body_names=())

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def robot_body_pos_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
    body_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]

    anchor_pos_w = asset.data.body_link_pos_w[
        :, anchor_cfg.body_ids[0]
    ]  # (num_envs, 3)
    anchor_quat_w = asset.data.body_link_quat_w[
        :, anchor_cfg.body_ids[0]
    ]  # (num_envs, 4)

    body_pos_w = asset.data.body_link_pos_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 4)

    num_bodies = body_pos_w.shape[1]
    pos_b, _ = subtract_frame_transforms(
        anchor_pos_w[:, None, :].expand(-1, num_bodies, -1),
        anchor_quat_w[:, None, :].expand(-1, num_bodies, -1),
        body_pos_w,
        body_quat_w,
    )
    return pos_b.reshape(env.num_envs, -1)


def robot_body_ori_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
    body_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]

    anchor_pos_w = asset.data.body_link_pos_w[
        :, anchor_cfg.body_ids[0]
    ]  # (num_envs, 3)
    anchor_quat_w = asset.data.body_link_quat_w[
        :, anchor_cfg.body_ids[0]
    ]  # (num_envs, 4)

    body_pos_w = asset.data.body_link_pos_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 4)

    num_bodies = body_pos_w.shape[1]
    _, ori_b = subtract_frame_transforms(
        anchor_pos_w[:, None, :].expand(-1, num_bodies, -1),
        anchor_quat_w[:, None, :].expand(-1, num_bodies, -1),
        body_pos_w,
        body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    # AMPLoader uses the first two columns of each relative rotation matrix.
    return mat[..., :, :2].reshape(mat.shape[0], -1)


def robot_body_lin_vel_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
    body_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]

    body_lin_vel_w = asset.data.body_link_lin_vel_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 4)

    num_bodies = body_lin_vel_w.shape[1]

    body_lin_vel_b = quat_apply_inverse(
        body_quat_w.reshape(-1, 4),
        body_lin_vel_w.reshape(-1, 3),
    ).reshape(env.num_envs, num_bodies, 3)

    return body_lin_vel_b.reshape(env.num_envs, -1)


def robot_body_ang_vel_b(
    env: ManagerBasedRlEnv,
    anchor_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
    body_cfg: SceneEntityCfg = _DEFAULT_AMP_ENTITY_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[anchor_cfg.name]

    body_ang_vel_w = asset.data.body_link_ang_vel_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 3)
    body_quat_w = asset.data.body_link_quat_w[
        :, body_cfg.body_ids
    ]  # (num_envs, num_bodies, 4)

    num_bodies = body_ang_vel_w.shape[1]

    body_ang_vel_b = quat_apply_inverse(
        body_quat_w.reshape(-1, 4),
        body_ang_vel_w.reshape(-1, 3),
    ).reshape(env.num_envs, num_bodies, 3)
    return body_ang_vel_b.reshape(env.num_envs, -1)


def ball_mask(env: ManagerBasedRlEnv, has_ball: bool) -> torch.Tensor:
    return torch.full((env.num_envs, 1), float(has_ball), device=env.device)


def ball_pos_b(
    env: ManagerBasedRlEnv,
    has_ball: bool,
    ball_name: str = "ball",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    if not has_ball:
        return torch.zeros((env.num_envs, 3), device=env.device)
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]
    rel_pos_w = ball.data.root_link_pos_w - robot.data.root_link_pos_w
    return quat_apply_inverse(robot.data.root_link_quat_w, rel_pos_w)


def ball_lin_vel_b(
    env: ManagerBasedRlEnv,
    has_ball: bool,
    ball_name: str = "ball",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    if not has_ball:
        return torch.zeros((env.num_envs, 3), device=env.device)
    robot: Entity = env.scene[asset_cfg.name]
    ball: Entity = env.scene[ball_name]

    rel_vel_w = ball.data.root_link_vel_w[:, 0:3] - robot.data.root_link_vel_w[:, 0:3]
    return quat_apply_inverse(robot.data.root_link_quat_w, rel_vel_w)


def foot_height(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Per-foot vertical clearance above terrain.

    Returns:
      Tensor of shape [B, F] where F is the number of frames (feet).
    """
    sensor = env.scene[sensor_name]
    assert isinstance(sensor, TerrainHeightSensor), (
        f"foot_height requires a TerrainHeightSensor, got {type(sensor).__name__}"
    )
    return sensor.data.heights


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    current_air_time = sensor_data.current_air_time
    assert current_air_time is not None
    return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    assert sensor_data.found is not None
    return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    assert sensor_data.force is not None
    forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
    return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))
