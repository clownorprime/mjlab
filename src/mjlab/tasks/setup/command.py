"""Motion selection and reference placement without resetting at policy handoff."""

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.tracking.mdp.commands_multi_motion_soccer_and_goal import (
    MotionSoccerAndGoalCommand,
    MultiMotionSoccerAndGoalCommandCfg,
)
from mjlab.utils.lab_api.math import (
    euler_xyz_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
)

VELOCITY, SETUP, KICK = range(3)


def yaw(q: torch.Tensor) -> torch.Tensor:
    return euler_xyz_from_quat(q)[2]


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(angle.sin(), angle.cos())


def select_motion(
    first_pos,
    first_quat,
    foot_pos,
    foot_quat,
    ball,
    goal,
    robot_pos,
    robot_quat,
    contact_offset=0.0,
    translation_weight=1.0,
    rotation_weight=1.0,
):
    """Return minimum travel/turn cost motion and its world reference transform."""
    direction = goal[:, :2] - ball[:, :2]
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    angle = torch.atan2(direction[:, 1], direction[:, 0])[:, None]
    rotation_yaw = angle - yaw(foot_quat)[None, :]
    zeros = torch.zeros_like(rotation_yaw)
    rotation = quat_from_euler_xyz(zeros, zeros, rotation_yaw)
    contact = ball.clone()
    contact[:, :2] -= contact_offset * direction
    start = contact[:, None, :] - quat_apply(
        rotation, (foot_pos - first_pos)[None].expand(ball.shape[0], -1, -1)
    )
    start[..., 2] = first_pos[None, :, 2]
    heading = wrap(rotation_yaw + yaw(first_quat)[None])
    cost = translation_weight * (start[..., :2] - robot_pos[:, None, :2]).norm(dim=-1)
    cost += rotation_weight * wrap(heading - yaw(robot_quat)[:, None]).abs()
    selected = cost.argmin(dim=1)
    ids = torch.arange(ball.shape[0], device=ball.device)
    return selected, start[ids, selected], rotation[ids, selected]


class SetupCommand(MotionSoccerAndGoalCommand):
    def __init__(self, cfg: "SetupCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.setup_cfg = cfg
        self.phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.elapsed = torch.zeros(self.num_envs, device=self.device)
        self.approach_band_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.integral = torch.zeros(self.num_envs, 2, device=self.device)
        self.rotation = torch.zeros(self.num_envs, 4, device=self.device)
        self.rotation[:, 0] = 1
        self.translation = torch.zeros(self.num_envs, 3, device=self.device)
        self.target = torch.zeros_like(self.translation)

    @property
    def body_pos_w(self):
        raw = self.motion.body_pos_w[self.motion_idx, self.time_steps]
        return (
            quat_apply(self.rotation[:, None].expand(-1, raw.shape[1], -1), raw)
            + self.translation[:, None]
        )

    @property
    def body_quat_w(self):
        raw = self.motion.body_quat_w[self.motion_idx, self.time_steps]
        return quat_mul(self.rotation[:, None].expand(-1, raw.shape[1], -1), raw)

    @property
    def body_lin_vel_w(self):
        raw = self.motion.body_lin_vel_w[self.motion_idx, self.time_steps]
        return quat_apply(self.rotation[:, None].expand(-1, raw.shape[1], -1), raw)

    @property
    def body_ang_vel_w(self):
        raw = self.motion.body_ang_vel_w[self.motion_idx, self.time_steps]
        return quat_apply(self.rotation[:, None].expand(-1, raw.shape[1], -1), raw)

    @property
    def anchor_pos_w(self):
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w(self):
        return self.body_quat_w[:, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self):
        return self.body_lin_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self):
        return self.body_ang_vel_w[:, self.motion_anchor_body_index]

    def _resample_command(self, env_ids):
        # All writes here are episode initialization, never a policy handoff.
        n = len(env_ids)
        origins = self._env.scene.env_origins[env_ids]
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += origins
        root[:, :2] += torch.rand(n, 2, device=self.device) - 0.5
        angle = torch.rand(n, device=self.device) * 2 * torch.pi
        root[:, 3:7] = quat_from_euler_xyz(angle * 0, angle * 0, angle)
        self.robot.write_root_state_to_sim(root, env_ids)
        self.robot.write_joint_state_to_sim(
            self.robot.data.default_joint_pos[env_ids],
            torch.zeros_like(self.robot.data.default_joint_vel[env_ids]),
            env_ids=env_ids,
        )
        assert self.soccer_ball is not None
        ball = self.soccer_ball.data.default_root_state[env_ids].clone()
        offset = torch.zeros(n, 3, device=self.device)
        offset[:, 0] = 1 + torch.rand(n, device=self.device)
        offset[:, 1] = torch.rand(n, device=self.device) - 0.5
        ball[:, :3] = root[:, :3] + quat_apply(root[:, 3:7], offset)
        ball[:, 2] = origins[:, 2] + 0.11
        ball[:, 7:] = 0
        self.soccer_ball.write_root_state_to_sim(ball, env_ids)
        goal = ball.clone()
        offset[:, 0] = 5 + 5 * torch.rand(n, device=self.device)
        offset[:, 1] = 6 * torch.rand(n, device=self.device) - 3
        goal[:, :3] += quat_apply(root[:, 3:7], offset)
        goal[:, 2] = origins[:, 2] + 0.04
        self.goal.write_mocap_pose_to_sim(goal[:, :7], env_ids)
        anchor = self.motion_anchor_body_index
        first = self.motion.body_pos_w[:, 0, anchor]
        first_q = self.motion.body_quat_w[:, 0, anchor]
        last = self.motion.file_lengths - 1
        ids = torch.arange(self.motion.num_files, device=self.device)
        feet = [
            self.cfg.body_names.index(f"{leg}_ankle_roll_link")
            for leg in self.motion_kick_leg_names
        ]
        foot = torch.tensor(feet, device=self.device)
        selected, target, rotation = select_motion(
            first,
            first_q,
            self.motion.body_pos_w[ids, last, foot],
            self.motion.body_quat_w[ids, last, foot],
            ball[:, :3],
            goal[:, :3],
            root[:, :3],
            root[:, 3:7],
            self.setup_cfg.contact_offset,
            self.setup_cfg.translation_weight,
            self.setup_cfg.rotation_weight,
        )
        self.motion_idx[env_ids] = selected
        self.motion_length[env_ids] = self.motion.file_lengths[selected]
        self.time_steps[env_ids] = 0
        self.rotation[env_ids] = rotation
        self.target[env_ids] = target + torch.stack(
            (angle * 0, angle * 0, origins[:, 2]), -1
        )
        self.translation[env_ids] = self.target[env_ids] - quat_apply(
            rotation, first[selected]
        )
        self.phase[env_ids] = VELOCITY
        self.elapsed[env_ids] = 0
        self.approach_band_steps[env_ids] = 0
        self.integral[env_ids] = 0
        self.initial_target_point_pos[env_ids] = ball[:, :3] - origins
        self.score_goal_success[env_ids] = 0
        flags = getattr(self._env, "_motion_motion_resampled", None)
        if flags is None:
            flags = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            setattr(self._env, "_motion_motion_resampled", flags)  # noqa: B010
        flags[env_ids] = True
        self.kick_contact_tracker.begin_step(self)

    def _update_command(self, env_ids=None):
        # The environment advances kick frames explicitly after evaluating rewards.
        self.update_relative_body_poses()
        self._update_target_points_from_sim()
        self.kick_contact_tracker.begin_step(self)


@dataclass(kw_only=True)
class SetupCommandCfg(MultiMotionSoccerAndGoalCommandCfg):
    contact_offset: float = 0.0
    translation_weight: float = 1.0
    rotation_weight: float = 1.0

    def build(self, env: ManagerBasedRlEnv) -> SetupCommand:
        return SetupCommand(self, env)
