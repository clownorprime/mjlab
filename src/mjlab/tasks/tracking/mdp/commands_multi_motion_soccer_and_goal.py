from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.tracking.mdp.commands_multi_motion_soccer import (
    MotionSoccerCommand,
    MultiMotionSoccerCommandCfg,
)
from mjlab.utils.lab_api.math import sample_uniform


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
        ball_pos = self.soccer_ball.data.root_link_pos_w[:, :2]
        goal_pos = self.goal.data.root_link_pos_w[:, :2]
        distance = torch.linalg.vector_norm(ball_pos - goal_pos, dim=-1)
        reached = (distance <= self.cfg.goal_success_threshold).float()
        self.score_goal_success = torch.maximum(self.score_goal_success, reached)
        self.metrics["score_goal_success"] = self.score_goal_success

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)

        ball_pos = self.target_point_pos[env_ids, :2]
        ranges = self.cfg.goal_center_range
        lower = torch.tensor(
            [ranges[0][0], ranges[1][0]], device=self.device, dtype=ball_pos.dtype
        )
        upper = torch.tensor(
            [ranges[0][1], ranges[1][1]], device=self.device, dtype=ball_pos.dtype
        )
        offset = sample_uniform(lower, upper, (len(env_ids), 2), device=self.device)
        self.goal_center[env_ids, :2] = ball_pos + offset
        self.goal_center[env_ids, 2] = self.goal.data.default_root_state[env_ids, 2]

        root_state = self.goal.data.default_root_state[env_ids].clone()
        root_state[:, :3] = self.goal_center[env_ids] + self._env.scene.env_origins[env_ids]
        self.goal.write_root_state_to_sim(root_state, env_ids)
        self.score_goal_success[env_ids] = 0.0


@dataclass(kw_only=True)
class MultiMotionSoccerAndGoalCommandCfg(MultiMotionSoccerCommandCfg):
    goal_center_range: tuple[tuple[float, float], tuple[float, float]] = (
        (-2.0, 2.0),
        (3.0, 10.0),
    )
    goal_success_threshold: float = 0.5

    def build(self, env: ManagerBasedRlEnv) -> MotionSoccerAndGoalCommand:
        return MotionSoccerAndGoalCommand(self, env)


