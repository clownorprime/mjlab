"""Rewards from the H UMAN UP getting-up formulation."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.actions.actions import BaseAction
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _asset(env: ManagerBasedRlEnv, cfg: SceneEntityCfg) -> Entity:
    return env.scene[cfg.name]


def base_height(
    env: ManagerBasedRlEnv, target: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    h = _asset(env, asset_cfg).data.root_link_pos_w[:, 2]
    del target
    return torch.exp(h) - 1.0


def head_height(
    env: ManagerBasedRlEnv, target: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    ids = asset_cfg.body_ids
    h = asset.data.body_link_pos_w[:, ids, 2].squeeze(-1)
    del target
    return torch.exp(h) - 1.0


def height_increase(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    current = asset.data.root_link_pos_w[:, 2]
    previous = getattr(env, "_getting_up_previous_height", current)
    reset = env.episode_length_buf == 0
    previous = torch.where(reset, current, previous)
    env.__dict__["_getting_up_previous_height"] = current.detach().clone()
    return (current > previous).float()


def uprightness(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    gravity = _asset(env, asset_cfg).data.projected_gravity_b
    return torch.exp(-gravity[:, 2])


def standing_on_feet(
    env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    feet_contact = sensor.data.found.reshape(env.num_envs, 2, -1).any(dim=-1)
    foot_height = _asset(env, asset_cfg).data.site_pos_w[:, asset_cfg.site_ids, 2]
    return ((feet_contact & (foot_height < 0.2)).all(dim=1)).float()


def feet_contact_force_increase(
    env: ManagerBasedRlEnv, sensor_name: str
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.force is not None
    force = torch.linalg.vector_norm(sensor.data.force, dim=-1).sum(dim=-1)
    previous = getattr(env, "_getting_up_previous_foot_force", force)
    previous = torch.where(env.episode_length_buf == 0, force, previous)
    env.__dict__["_getting_up_previous_foot_force"] = force.detach().clone()
    return (force > previous).float()


def soft_symmetry(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize mirrored-joint action differences without hard tying the joints."""
    asset = _asset(env, asset_cfg)
    action_term = cast(BaseAction, env.action_manager.get_term("joint_pos"))
    target_ids = action_term.target_ids
    names = [asset.joint_names[int(i)] for i in target_ids.tolist()]
    action = action_term.raw_action
    pair_errors = []
    for left_index, name in enumerate(names):
        if not name.startswith("left_"):
            continue
        right_name = "right_" + name[len("left_") :]
        if right_name in names:
            pair_errors.append(
                (action[:, left_index] - action[:, names.index(right_name)]).abs()
            )
    if not pair_errors:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.stack(pair_errors, dim=1).mean(dim=1)


def soft_waist_symmetry(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize waist roll action, which should remain near the symmetric plane."""
    asset: Entity = env.scene["robot"]
    term = cast(BaseAction, env.action_manager.get_term("joint_pos"))
    target_ids = term.target_ids.tolist()
    (joint_id,) = asset.find_joints("waist_roll_joint")[0]
    action_index = target_ids.index(joint_id)
    return term.raw_action[:, action_index].abs()


def joint_acceleration_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    del env
    return asset.data.joint_acc[:, asset_cfg.joint_ids].square().sum(dim=1)


def root_velocity_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    return asset.data.root_link_lin_vel_b.square().sum(
        dim=1
    ) + asset.data.root_link_ang_vel_b.square().sum(dim=1)


def base_linear_velocity_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    return _asset(env, asset_cfg).data.root_link_lin_vel_b.square().sum(dim=1)


def root_angular_velocity_l2(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    return _asset(env, asset_cfg).data.root_link_ang_vel_b.square().sum(dim=1)


def joint_position_error(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    height_gate = (asset.data.root_link_pos_w[:, 2] >= 0.8).float()
    default = asset.data.default_joint_pos
    assert default is not None
    error = (
        asset.data.joint_pos[:, asset_cfg.joint_ids] - default[:, asset_cfg.joint_ids]
    )
    return height_gate * torch.exp(-0.05 * error.square().sum(dim=1))


def feet_slip(
    env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.force is not None
    foot_force_z = sensor.data.force[..., 2].reshape(env.num_envs, 2, -1).sum(dim=-1)
    velocity_z = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2].abs()
    return (torch.sqrt(velocity_z) * (foot_force_z > 5.0).float()).sum(dim=1)


def feet_distance(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    min_distance: float,
    max_distance: float,
) -> torch.Tensor:
    feet = _asset(env, asset_cfg).data.site_pos_w[:, asset_cfg.site_ids]
    distance = torch.linalg.vector_norm(feet[:, 0, :2] - feet[:, 1, :2], dim=1)
    low = torch.exp(-100.0 * torch.abs(torch.clamp(distance - min_distance, min=-0.5)))
    high = torch.exp(-100.0 * torch.abs(torch.clamp(distance - max_distance, min=0.0)))
    return 0.5 * (low + high)


def feet_orientation(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    foot_quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
    gravity = asset.data.gravity_vec_w.expand(env.num_envs, -1)
    body_count = len(asset_cfg.body_ids) if isinstance(asset_cfg.body_ids, list) else 2
    projected = quat_apply_inverse(
        foot_quat.reshape(-1, 4),
        gravity.repeat_interleave(body_count, dim=0),
    )
    return projected[:, :2].square().sum(dim=1).reshape(env.num_envs, -1).sum(dim=1)


def feet_height(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, threshold: float = 0.2
) -> torch.Tensor:
    heights = _asset(env, asset_cfg).data.site_pos_w[:, asset_cfg.site_ids, 2]
    del threshold
    return torch.exp(-10.0 * heights).sum(dim=1)


def joint_position_limit_violations(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    positions = asset.data.joint_pos[:, asset_cfg.joint_ids]
    limits = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
    return (
        ((positions < limits[..., 0]) | (positions > limits[..., 1])).float().sum(dim=1)
    )


def energy(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    return (
        (
            asset.data.actuator_force[:, asset_cfg.actuator_ids]
            * asset.data.joint_vel[:, asset_cfg.joint_ids]
        )
        .abs()
        .sum(dim=1)
    )


def joint_torque_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    return asset.data.actuator_force[:, asset_cfg.actuator_ids].square().sum(dim=1)


def termination_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.termination_manager.terminated.float()


def torque_limit_violations(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    asset = _asset(env, asset_cfg)
    forces = asset.data.actuator_force[:, asset_cfg.actuator_ids]
    limits = torch.full(
        (forces.shape[1],), float("inf"), device=env.device, dtype=forces.dtype
    )
    articulation = asset.cfg.articulation
    if articulation is not None:
        actuator_ids = (
            asset_cfg.actuator_ids
            if isinstance(asset_cfg.actuator_ids, list)
            else list(range(len(asset.actuator_names)))
        )
        actuator_names = [asset.actuator_names[i] for i in actuator_ids]
        for actuator_cfg in articulation.actuators:
            effort_limit = actuator_cfg.effort_limit
            if effort_limit is None:
                continue
            _, names = asset.find_actuators(actuator_cfg.target_names_expr)
            for name in names:
                if name in actuator_names:
                    limits[actuator_names.index(name)] = effort_limit
    return (forces.abs() > limits).float().sum(dim=1)
