from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.tracking.mdp.commands_multi_motion_soccer import (
    MotionSoccerCommand,
    MultiMotionSoccerCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply, sample_uniform


class MotionSoccerAndGoalCommand(MotionSoccerCommand):
    """Soccer motion command with a randomly positioned goal."""

    cfg: MultiMotionSoccerAndGoalCommandCfg

    def __init__(self, cfg: MultiMotionSoccerAndGoalCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.goal = env.scene["goal"]
        self.goal_center = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )
        self.score_goal_success = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self.metrics["score_goal_success"] = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )

    def _update_metrics(self) -> None:
        super()._update_metrics()
        assert self.soccer_ball is not None
        ball_pos = self.soccer_ball.data.root_link_pos_w[:, :2]
        goal_pos = self.goal.data.root_link_pos_w[:, :2]
        distance = torch.linalg.vector_norm(ball_pos - goal_pos, dim=-1)
        reached = (distance <= self.cfg.goal_success_threshold).float()
        self.score_goal_success = torch.maximum(self.score_goal_success, reached)
        self.metrics["score_goal_success"] = self.score_goal_success

    def _update_target_points_from_sim(self) -> None:
        super()._update_target_points_from_sim()
        # Destination and ball positions use the same environment-local frame.
        # This also covers setup's custom goal placement and cached resets.
        if hasattr(self, "goal"):
            self.target_destination_pos[:] = (
                self.goal.data.root_link_pos_w - self._env.scene.env_origins
            )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if not env_ids.numel():
            return
        super()._resample_command(env_ids)

        # The parent wrote the robot state. Refresh before reading its new pose.
        self._env.sim.forward()

        ranges = self.cfg.goal_center_range
        lower = torch.tensor(
            [ranges[0][0], ranges[1][0]],
            device=self.device,
            dtype=self.goal_center.dtype,
        )
        upper = torch.tensor(
            [ranges[0][1], ranges[1][1]],
            device=self.device,
            dtype=self.goal_center.dtype,
        )
        local_xy = sample_uniform(lower, upper, (len(env_ids), 2), device=self.device)
        local_offset = torch.zeros(
            (len(env_ids), 3), dtype=local_xy.dtype, device=self.device
        )
        local_offset[:, :2] = local_xy
        self.goal_center[env_ids] = local_offset

        robot_pos_w = self.robot.data.root_link_pos_w[env_ids]
        robot_quat_w = self.robot.data.root_link_quat_w[env_ids]
        goal_pos_w = robot_pos_w + quat_apply(robot_quat_w, local_offset)
        goal_pos_w[:, 2] = (
            self._env.scene.env_origins[env_ids, 2]
            + self.goal.data.default_root_state[env_ids, 2]
        )

        goal_pose = self.goal.data.default_root_state[env_ids].clone()
        goal_pose[:, :3] = goal_pos_w
        self.goal.write_mocap_pose_to_sim(goal_pose, env_ids)
        self.target_destination_pos[env_ids] = (
            goal_pos_w - self._env.scene.env_origins[env_ids]
        )
        self.score_goal_success[env_ids] = 0.0


@dataclass(kw_only=True)
class MultiMotionSoccerAndGoalCommandCfg(MultiMotionSoccerCommandCfg):
    goal_center_range: tuple[tuple[float, float], tuple[float, float]] = (
        (5.0, 7.0),
        (-0.5, 0.5),
    )
    goal_success_threshold: float = 0.5

    def build(self, env: ManagerBasedRlEnv) -> MotionSoccerAndGoalCommand:
        return MotionSoccerAndGoalCommand(self, env)
