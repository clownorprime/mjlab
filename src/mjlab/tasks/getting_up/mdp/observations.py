"""Proprioceptive observations used by the getting-up policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def roll_pitch(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the IMU-like roll/pitch representation (yaw is deliberately omitted)."""
    asset: Entity = env.scene[asset_cfg.name]
    gravity = asset.data.projected_gravity_b
    return gravity[:, :2]
