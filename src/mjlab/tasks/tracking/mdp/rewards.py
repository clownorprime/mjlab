from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.tracking.mdp.kick_detection import KickContactTracker

from .commands import MotionCommand
from .commands_multi_motion_soccer import MotionSoccerCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
    quat_inv,
)


def _get_body_indexes(
    command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
    return [
        i
        for i, name in enumerate(command.cfg.body_names)
        if (body_names is None) or (name in body_names)
    ]


def motion_global_anchor_position_error_exp(
    env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    error = torch.sum(
        torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1
    )
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(
    env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    error = (
        quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    )
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(
            command.body_pos_relative_w[:, body_indexes]
            - command.robot_body_pos_w[:, body_indexes]
        ),
        dim=-1,
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(
            command.body_quat_relative_w[:, body_indexes],
            command.robot_body_quat_w[:, body_indexes],
        )
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(
            command.body_lin_vel_w[:, body_indexes]
            - command.robot_body_lin_vel_w[:, body_indexes]
        ),
        dim=-1,
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(
            command.body_ang_vel_w[:, body_indexes]
            - command.robot_body_ang_vel_w[:, body_indexes]
        ),
        dim=-1,
    )
    return torch.exp(-error.mean(-1) / std**2)


def self_collision_cost(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_threshold: float = 10.0,
) -> torch.Tensor:
    """Penalize self-collisions.

    When the sensor provides force history (from ``history_length > 0``),
    counts substeps where any contact force exceeds *force_threshold*.
    Falls back to the instantaneous ``found`` count otherwise.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    if data.force_history is not None:
        # force_history: [B, N, H, 3]
        force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
        hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
        return hit.sum(dim=-1).float()  # [B]
    assert data.found is not None
    return data.found.squeeze(-1)


def undesired_contacts(
    env: ManagerBasedRlEnv, sensor_name: str, force_threshold: float = 1.0
) -> torch.Tensor:
    """Count non-foot bodies with contact forces above the threshold."""
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force
    assert force is not None
    return (torch.linalg.vector_norm(force, dim=-1) > force_threshold).sum(dim=-1)


def action_rate_l2_clip(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize action changes with the reference task's upper bound."""
    delta = env.action_manager.action - env.action_manager.prev_action
    return torch.square(delta).sum(dim=-1).clamp(max=100.0)


def foot_distance(
    env: ManagerBasedRlEnv, foot_cfg: SceneEntityCfg, threshold: float, std: float
) -> torch.Tensor:
    """Reward separation of the two ankle bodies."""
    robot = env.scene[foot_cfg.name]
    foot_pos = robot.data.body_link_pos_w[:, foot_cfg.body_ids]
    distance = torch.linalg.vector_norm(foot_pos[:, 0] - foot_pos[:, 1], dim=-1)
    return torch.exp(-(((distance / threshold - 1).clamp(max=0) / std) ** 2))


def waist_action_rate_l2_clip(
    env: ManagerBasedRlEnv, joint_names: tuple[str, ...]
) -> torch.Tensor:
    """Penalize changes in the raw waist joint actions."""
    action_term = env.action_manager.get_term("joint_pos")
    assert isinstance(action_term, JointPositionAction)
    action_names = action_term._target_names
    indices = [action_names.index(name) for name in joint_names]
    delta = (
        env.action_manager.action[:, indices]
        - env.action_manager.prev_action[:, indices]
    )
    return torch.square(delta).sum(dim=-1).clamp(max=100.0)


def pelvis_orientation(
    env: ManagerBasedRlEnv, pelvis_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize pelvis roll and pitch relative to gravity."""
    robot = env.scene[pelvis_cfg.name]
    body_ids = pelvis_cfg.body_ids
    if isinstance(body_ids, slice):
        assert pelvis_cfg.body_names is not None
        body_ids, _ = robot.find_bodies(pelvis_cfg.body_names)
    pelvis_quat_w = robot.data.body_link_quat_w[:, body_ids[0]]
    gravity_b = quat_apply_inverse(pelvis_quat_w, robot.data.gravity_vec_w)
    return torch.square(gravity_b[:, :2]).sum(dim=-1)


def _get_kick_tracker(command: MotionSoccerCommand) -> KickContactTracker:
    tracker = getattr(command, "kick_contact_tracker", None)
    if tracker is None:
        raise RuntimeError(
            "MotionCommand is missing kick_contact_tracker; ensure command setup is up to date."
        )
    return tracker


def target_point_contact(
    env: ManagerBasedRlEnv,
    horizontal_force_threshold: float = 0.0,
    command_name: str = "motion",
    ball_sensor_name: str = "soccer_ball_contact",
    foot_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    command = cast(MotionSoccerCommand, env.command_manager.get_term(command_name))
    tracker = _get_kick_tracker(command)
    event = tracker.detect(command, ball_sensor_name, horizontal_force_threshold)

    reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.any(event.new_contact):
        return reward

    # print(event.new_contact.to(reward.dtype))
    reward_scale = torch.zeros_like(reward)
    correct_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    if foot_cfg is not None:
        foot_info = tracker.resolve_contact_foot(command, foot_cfg, event.new_contact)
        if foot_info.env_ids.numel() > 0:
            valid_expectation = foot_info.expected >= 0
            correct = (foot_info.sides == foot_info.expected) & valid_expectation
            reward_scale[foot_info.env_ids] = correct.to(reward_scale.dtype)
            correct_mask[foot_info.env_ids] = correct

    tracker.record_expected_success(event.new_contact, correct_mask)
    return event.new_contact.to(reward.dtype) * reward_scale


def sideways_kick(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    ball_sensor_name: str = "soccer_ball_contact",
    horizontal_force_threshold: float = 0.0,
    foot_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward the expected foot swinging along its local lateral axis at contact.

    Left kicks favor local -Y velocity; right kicks favor local +Y velocity.
    """
    if foot_cfg is None:
        raise ValueError(
            "sideways_kick_reward requires foot_cfg to identify kicking feet."
        )

    command = cast(MotionSoccerCommand, env.command_manager.get_term(command_name))
    tracker = _get_kick_tracker(command)
    event = tracker.detect(command, ball_sensor_name, horizontal_force_threshold)

    reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.any(event.new_contact):
        return reward

    foot_info = tracker.resolve_contact_foot(command, foot_cfg, event.new_contact)
    if foot_info.env_ids.numel() == 0:
        return reward

    robot = command.robot
    foot_vel_w = robot.data.body_link_lin_vel_w[
        foot_info.env_ids, foot_info.body_indices
    ]
    foot_quat_w = robot.data.body_link_quat_w[foot_info.env_ids, foot_info.body_indices]

    vel_local = quat_apply(quat_inv(foot_quat_w), foot_vel_w)
    vel_norm = torch.norm(vel_local, dim=-1)

    expected_leg = foot_info.expected.to(device=env.device, dtype=torch.int8)
    desired_sign = torch.zeros(
        expected_leg.shape, device=env.device, dtype=torch.float32
    )
    desired_sign = torch.where(
        expected_leg == 0, torch.full_like(desired_sign, -1.0), desired_sign
    )
    desired_sign = torch.where(
        expected_leg == 1, torch.full_like(desired_sign, 1.0), desired_sign
    )

    directional_component = vel_local[:, 1] * desired_sign
    axis_component = torch.clamp(directional_component, min=0.0)

    alignment = torch.where(
        vel_norm > 1e-6, axis_component / vel_norm, torch.zeros_like(vel_norm)
    )
    reward[foot_info.env_ids] = alignment.to(reward.dtype)

    # Reward only when expected leg is valid and contact leg matches expectation.
    valid_expectation = expected_leg >= 0
    correct_foot = (foot_info.sides == foot_info.expected) & valid_expectation
    wrong_mask = ~correct_foot
    if torch.any(wrong_mask):
        reward[foot_info.env_ids[wrong_mask]] = 0.0
    return reward


def ball_z_speed_penalty_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    velocity_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize excessive vertical ball speed in a short post-activation window."""
    soccer_ball = env.scene["ball"]
    vel = soccer_ball.data.root_link_vel_w[:, 0:3]  # [num_envs, 3]
    z_speed = vel[:, 2]  # vertical speed
    speed = torch.norm(vel, dim=-1)

    valid_mask = speed > velocity_threshold

    timer_name = f"_{command_name}_z_speed_timer"
    prev_name = f"_{command_name}_z_speed_prev"

    timer = getattr(env, timer_name, None)
    if timer is None or timer.shape[0] != env.num_envs:
        timer = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    else:
        timer = timer.to(device=env.device, dtype=torch.int32)

    prev_valid = getattr(env, prev_name, None)
    if prev_valid is None or prev_valid.shape[0] != env.num_envs:
        prev_valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        prev_valid = prev_valid.to(device=env.device, dtype=torch.bool)

    rising_mask = valid_mask & (~prev_valid)
    timer[rising_mask] = 5
    active_mask = timer > 0

    reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if torch.any(active_mask):
        scale = std if std > 0 else 1.0
        reward[active_mask] = torch.tanh(
            torch.abs(z_speed[active_mask]) / (scale + 1e-8)
        )

    # Decrement active timers.
    timer = torch.where(timer > 0, timer - 1, timer)
    setattr(env, timer_name, timer)
    setattr(env, prev_name, valid_mask.to(dtype=torch.bool))
    return reward


def ball_speed_reward(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    velocity_threshold: float = 0.1,
    horizontal_force_threshold: float = 0.0,
    ball_sensor_name: str = "soccer_ball_contact",
    foot_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward ball speed within a short window after expected-foot contact."""
    command = cast(MotionSoccerCommand, env.command_manager.get_term(command_name))
    soccer_ball = env.scene["ball"]
    vel = soccer_ball.data.root_link_vel_w[:, 0:3]  # [num_envs, 3]
    speed_xy = torch.norm(vel[:, :2], dim=-1)  # x-y plane speed

    timer_name = f"_{command_name}_speed_timer"

    timer = getattr(env, timer_name, None)
    if timer is None or timer.shape[0] != env.num_envs:
        timer = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    else:
        timer = timer.to(device=env.device, dtype=torch.int32)

    # Trigger reward window on expected-foot contact.
    tracker = _get_kick_tracker(command)
    event = tracker.detect(command, ball_sensor_name, horizontal_force_threshold)

    if torch.any(event.new_contact) and foot_cfg is not None:
        foot_info = tracker.resolve_contact_foot(command, foot_cfg, event.new_contact)
        if foot_info.env_ids.numel() > 0:
            valid_expectation = foot_info.expected >= 0
            correct_foot = (foot_info.sides == foot_info.expected) & valid_expectation
            # Open the window only for correct-foot contacts.
            correct_env_ids = foot_info.env_ids[correct_foot]
            if correct_env_ids.numel() > 0:
                timer[correct_env_ids] = 5

    # Validate speed in active_mask to avoid division by zero.
    speed_valid = speed_xy > 1e-6
    active_mask = (timer > 0) & speed_valid

    reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if torch.any(active_mask):
        reward_active = 1.0 - torch.exp(-(speed_xy[active_mask] ** 2) / (std**2))
        reward[active_mask] = reward_active

    # Decrement active timers.
    timer = torch.where(timer > 0, timer - 1, timer)
    setattr(env, timer_name, timer)
    return reward


def ball_velocity_direction_alignment(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    velocity_threshold: float = 0.1,
    horizontal_force_threshold: float = 0.0,
    ball_sensor_name: str = "soccer_ball_contact",
    foot_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Reward alignment between ball velocity direction and pre-kick target-to-destination direction.

    Active only for a short window after contact with the expected foot.
    """
    command = cast(MotionSoccerCommand, env.command_manager.get_term(command_name))
    soccer_ball = env.scene["ball"]
    vel = soccer_ball.data.root_link_vel_w[:, 0:3]  # [num_envs, 3]
    vel_xy = vel[:, :2]  # x-y plane projection
    vel_xy_norm = torch.norm(vel_xy, dim=-1, keepdim=True)
    vel_norm = torch.norm(vel, dim=-1, keepdim=True)

    # Direction vector from pre-kick target point (ball) to destination.
    direction = (
        command.target_destination_pos - command.initial_target_point_pos
    )  # [num_envs, 3]
    direction_xy = direction[:, :2]
    dir_norm = torch.norm(direction_xy, dim=-1, keepdim=True)

    valid_mask = (
        (vel_norm.squeeze(-1) > velocity_threshold)
        & (vel_xy_norm.squeeze(-1) > 1e-6)
        & (dir_norm.squeeze(-1) > 1e-6)
    )

    # Track average angle based on initial direction vectors.
    avg_angle = torch.tensor(0.0, device=env.device, dtype=torch.float32)
    if torch.any(valid_mask):
        dir_unit_valid = direction_xy[valid_mask] / dir_norm[valid_mask]
        vel_unit_valid = vel_xy[valid_mask] / vel_xy_norm[valid_mask]
        cos_theta_valid = torch.sum(vel_unit_valid * dir_unit_valid, dim=-1).clamp(
            -1.0, 1.0
        )
        theta_valid = torch.acos(cos_theta_valid)
        avg_angle = theta_valid.mean()
    if hasattr(command, "metrics"):
        command.metrics["ball_velocity_dir_alignment_angle"] = torch.full(
            (env.num_envs,), avg_angle.item(), device=env.device, dtype=torch.float32
        )

    # Reward window.
    timer_name = f"_{command_name}_dir_align_timer"

    timer = getattr(env, timer_name, None)
    if timer is None or timer.shape[0] != env.num_envs:
        timer = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    else:
        timer = timer.to(device=env.device, dtype=torch.int32)

    # Trigger reward window on expected-foot contact.
    tracker = _get_kick_tracker(command)
    event = tracker.detect(command, ball_sensor_name, horizontal_force_threshold)

    if torch.any(event.new_contact) and foot_cfg is not None:
        foot_info = tracker.resolve_contact_foot(command, foot_cfg, event.new_contact)
        if foot_info.env_ids.numel() > 0:
            valid_expectation = foot_info.expected >= 0
            correct_foot = (foot_info.sides == foot_info.expected) & valid_expectation
            # Open the window only for correct-foot contacts.
            correct_env_ids = foot_info.env_ids[correct_foot]
            if correct_env_ids.numel() > 0:
                timer[correct_env_ids] = 5

    # Validate speeds in active_mask to avoid division by zero.
    speed_valid = (vel_xy_norm.squeeze(-1) > 1e-6) & (dir_norm.squeeze(-1) > 1e-6)
    active_mask = (timer > 0) & speed_valid

    reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if torch.any(active_mask):
        dir_unit = direction_xy[active_mask] / dir_norm[active_mask]
        vel_unit = vel_xy[active_mask] / vel_xy_norm[active_mask]
        cos_theta = torch.sum(vel_unit * dir_unit, dim=-1).clamp(-1.0, 1.0)
        error = torch.acos(cos_theta) ** 2
        reward[active_mask] = torch.exp(-error / (std**2))

    # Decrement active timers.
    timer = torch.where(timer > 0, timer - 1, timer)
    setattr(env, timer_name, timer)
    return reward


def get_target_point_world(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    command = cast(MotionSoccerCommand, env.command_manager.get_term(command_name))
    target_local = command.target_point_pos
    env_origins = getattr(env.scene, "env_origins", None)
    if env_origins is not None:
        return target_local + env_origins
    return target_local


def target_point_proximity(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "motion",
) -> torch.Tensor:
    """Reward proximity to the target point (ball) and freeze at first kick contact."""
    command = cast(MotionSoccerCommand, env.command_manager.get_term(command_name))
    tracker = _get_kick_tracker(command)

    # Compute current proximity reward.
    base_xy = command.robot_anchor_pos_w[..., :2]
    target = get_target_point_world(env, command_name).to(
        device=base_xy.device, dtype=base_xy.dtype
    )
    diff_xy = base_xy - target[..., :2]
    error = torch.sum(diff_xy * diff_xy, dim=-1)
    proximity_reward = torch.exp(-error / std**2)

    # Query kick-contact status.
    contact_awarded = tracker.get_contact_awarded()
    frozen_reward = tracker.get_frozen_proximity_reward()

    # Freeze reward for environments that just kicked this step.
    new_kick_mask = contact_awarded & (frozen_reward == 0.0)
    if torch.any(new_kick_mask):
        new_kick_ids = torch.nonzero(new_kick_mask, as_tuple=False).squeeze(-1)
        tracker.freeze_proximity_reward(new_kick_ids, proximity_reward[new_kick_ids])
        frozen_reward = tracker.get_frozen_proximity_reward()

    # Return frozen reward after contact; otherwise return current reward.
    reward = torch.where(contact_awarded, frozen_reward, proximity_reward)
    return reward


def goal_proximity(
    env: ManagerBasedRlEnv,
    std: float,
    ball_name: str = "ball",
    goal_name: str = "goal",
) -> torch.Tensor:
    """Reward the ball for staying close to the sampled goal center."""
    ball = env.scene[ball_name]
    goal = env.scene[goal_name]
    error = ball.data.root_link_pos_w[:, :2] - goal.data.root_link_pos_w[:, :2]
    return torch.exp(-torch.sum(error * error, dim=-1) / std**2)


def motion_relative_foot_position_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    foot_body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
    if foot_body_names is None:
        foot_body_names = ("left_ankle_roll_link", "right_ankle_roll_link")
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    body_indexes = _get_body_indexes(command, foot_body_names)
    error = torch.sum(
        torch.square(
            command.body_pos_relative_w[:, body_indexes]
            - command.robot_body_pos_w[:, body_indexes]
        ),
        dim=-1,
    )
    return torch.exp(-error.mean(-1) / std**2)
