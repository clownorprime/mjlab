from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def fallen(
    env: ManagerBasedRlEnv, min_height: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2] < min_height


def root_velocity_exceeded(
    env: ManagerBasedRlEnv, max_velocity: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    speed = torch.linalg.vector_norm(asset.data.root_link_lin_vel_b, dim=1)
    return speed > max_velocity


def root_height_out_of_bounds(
    env: ManagerBasedRlEnv,
    min_height: float,
    max_height: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    height = asset.data.root_link_pos_w[:, 2]
    return (height < min_height) | (height > max_height)
