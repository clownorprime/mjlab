from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from typing_extensions import override

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.tracking.mdp.commands_multi_motion import (
    MultiMotionCommand,
    MultiMotionCommandCfg,
    MultiMotionLoader,
)
from mjlab.tasks.tracking.mdp.kick_detection import KickContactTracker
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

_DESIRED_FRAME_COLORS = ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5), (0.5, 0.5, 1.0))


class MultiMotionSoccerLoader(MultiMotionLoader):
    def __init__(
        self, motion_files: list[str], body_indexes: torch.Tensor, device: str = "cpu"
    ):
        super().__init__(motion_files, body_indexes, device)
        kick_leg_labels = []
        for motion_file in motion_files:
            data = np.load(motion_file)
            label_value: str | None = None
            if "kick_leg" in data.files:
                raw_label = data["kick_leg"]
                try:
                    label_str = str(raw_label.item()).strip().lower()
                except Exception:
                    label_str = str(raw_label).strip().lower()
                if label_str in {"left", "right"}:
                    label_value = label_str
            kick_leg_labels.append(label_value)
            self._kick_leg_labels = tuple(kick_leg_labels)

    def get_last_frame_anchor_pos(
        self, motion_idx: int, anchor_body_idx: int, motion_length: int
    ) -> torch.Tensor:
        """Get the anchor position at the last frame of the specified motion."""
        last_frame_idx = motion_length - 1
        return self._body_pos_w[motion_idx, last_frame_idx, anchor_body_idx]

    def get_first_frame_anchor_pos(
        self, motion_idx: int, anchor_body_idx: int
    ) -> torch.Tensor:
        """Get the anchor position at the first frame of the specified motion."""
        return self._body_pos_w[motion_idx, 0, anchor_body_idx]

    def get_first_frame_anchor_quat(
        self, motion_idx: int, anchor_body_idx: int
    ) -> torch.Tensor:
        """Get the anchor orientation at the first frame of the specified motion."""
        return self._body_quat_w[motion_idx, 0, anchor_body_idx]

    @property
    def kick_leg_labels(self) -> tuple[str | None, ...]:
        return self._kick_leg_labels


class MotionSoccerCommand(MultiMotionCommand):
    def _create_motion_loader(self) -> MultiMotionSoccerLoader:
        return MultiMotionSoccerLoader(
            self.cfg.motion_files, self.body_indexes, device=self.device
        )

    def __init__(self, cfg: MultiMotionSoccerCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        try:
            self.soccer_ball = env.scene["ball"]
        except KeyError:
            self.soccer_ball = None

        self.motion = MultiMotionSoccerLoader(
            self.cfg.motion_files, self.body_indexes, device=self.device
        )
        self._env = env
        term_name = getattr(cfg, "term_name", None)
        if term_name is None:
            term_name = getattr(cfg, "name", None)
        if term_name is None:
            term_name = "motion"
            self._state_prefix = f"_{term_name}"
            self.kick_contact_tracker = KickContactTracker(env, self._state_prefix)

        kick_leg_to_id = {"left": 0, "right": 1}
        self._kick_leg_id_to_name = {v: k for k, v in kick_leg_to_id.items()}
        self._kick_leg_id_to_name[-1] = "unknown"
        self.motion_kick_leg = torch.full(
            (self.motion.num_files,), -1, dtype=torch.int8, device=self.device
        )
        self.motion_kick_leg_names = []
        for idx, label in enumerate(self.motion.kick_leg_labels):
            normalized = label.lower() if isinstance(label, str) else None
            if normalized in kick_leg_to_id:
                self.motion_kick_leg[idx] = kick_leg_to_id[normalized]
                self.motion_kick_leg_names.append(normalized)
            else:
                self.motion_kick_leg_names.append("unknown")

        # Target-point and soccer-ball generation logic.
        self.target_point_pos = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )
        self.soccer_ball_pos = torch.zeros_like(self.target_point_pos)
        self.target_destination_pos = torch.zeros_like(self.target_point_pos)
        # Save initial target position at resample for kick-direction computation.
        self.initial_target_point_pos = torch.zeros_like(self.target_point_pos)

        # Blind-zone logic: ball is invisible when robot-ball (x, y) distance is out of range.
        self.blind_distance_min = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self.blind_distance_max = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        # Target position at last visible frame (robot base frame).
        self.last_visible_target_point_base = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )
        # Whether currently in blind zone.
        self.is_in_blind_zone = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        # Height for target_destination.
        self.destination_height = 0.11

        # target_destination generation parameters (world-frame based).
        self.destination_center = torch.tensor(
            [0.0, -5.0, self.destination_height], device=self.device
        )  # Rectangle center (x, y, z).
        self.destination_length = 1.0  # Rectangle length (x-axis).
        self.destination_width = 0.5  # Rectangle width (y-axis).

        self.curve_radius_offset = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._radius_offset_min = None
        self._radius_offset_max = None
        curve_cfg = cfg.curve_offset_range or {}
        radius_range = curve_cfg.get("radius")
        if isinstance(radius_range, tuple):
            self._radius_offset_min = float(radius_range[0])
            self._radius_offset_max = float(radius_range[1])
        elif radius_range is not None:
            value = float(radius_range)
            self._radius_offset_min = value
            self._radius_offset_max = value
        arc_angle = curve_cfg.get("arc_angle", math.pi / 18.0)
        target_height = curve_cfg.get("height", 0.11)
        if isinstance(arc_angle, tuple) or isinstance(target_height, tuple):
            raise ValueError("arc_angle and height must be scalar values")
        self._target_arc_angle = float(arc_angle)
        self._target_height = float(target_height)

        # marker_cfg = cfg.target_point_marker_cfg
        # self.target_point_marker = VisualizationMarkers(marker_cfg) if marker_cfg is not None else None
        # dest_marker_cfg = getattr(cfg, "target_destination_marker_cfg", None)
        # self.target_destination_marker = VisualizationMarkers(dest_marker_cfg) if dest_marker_cfg is not None else None
        all_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._sample_soccer_offset(all_env_ids)
        self._compute_soccer_ball_positions(all_env_ids)
        self._update_soccer_ball(all_env_ids)
        self._update_target_points(all_env_ids)

    @property
    def current_kick_leg(self):
        return self.motion_kick_leg[self.motion_idx]

    def _update_target_points_from_sim(self):
        """Read soccer-ball position from simulation each step and update target_point_pos."""
        if self.soccer_ball is None:
            return
        if (
            hasattr(self.soccer_ball, "is_initialized")
            and not self.soccer_ball.is_initialized
        ):
            return

        env_origins = getattr(self._env.scene, "env_origins", None)
        if env_origins is None:
            return

        # Read world-space soccer-ball position from simulation.
        ball_world_pos = self.soccer_ball.data.geom_pos_w[:, 0, :]  # [num_envs, 3]
        # Convert to local position relative to env origin.
        self.soccer_ball_pos = ball_world_pos - env_origins
        self.target_point_pos = self.soccer_ball_pos.clone()

    def _resample_command(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return

        if env_ids.numel() == 0:
            return

        self._sample_soccer_offset(env_ids)
        sampling_strategy = str(self.cfg.sampling_mode).lower()
        if sampling_strategy == "adaptive":
            self._adaptive_sampling(env_ids)
        elif sampling_strategy == "uniform":
            self._uniform_sampling(env_ids)
        else:
            raise ValueError(f"Unsupported sampling_strategy: {self.cfg.sampling_mode}")
        self._compute_soccer_ball_positions(env_ids)
        self._update_soccer_ball(env_ids)
        self._update_target_points(env_ids)

        # Sample blind-zone min/max thresholds and reset blind-zone state.
        blind_min_low, blind_min_high = self.cfg.blind_distance_min_range
        blind_max_low, blind_max_high = self.cfg.blind_distance_max_range
        self.blind_distance_min[env_ids] = blind_min_low + torch.rand(
            env_ids.numel(), device=self.device
        ) * (blind_min_high - blind_min_low)
        self.blind_distance_max[env_ids] = blind_max_low + torch.rand(
            env_ids.numel(), device=self.device
        ) * (blind_max_high - blind_max_low)
        self.is_in_blind_zone[env_ids] = False
        self.last_visible_target_point_base[env_ids] = 0.0

        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        range_list = [
            self.cfg.pose_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
        )
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(
            rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
        )
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
        range_list = [
            self.cfg.velocity_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
        )
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        joint_pos += sample_uniform(
            *self.cfg.joint_position_range, joint_pos.shape, joint_pos.device
        )
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids],
            soft_joint_pos_limits[:, :, 0],
            soft_joint_pos_limits[:, :, 1],
        )
        self.robot.write_joint_state_to_sim(
            joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids
        )
        self.robot.write_root_state_to_sim(
            torch.cat(
                [
                    root_pos[env_ids],
                    root_ori[env_ids],
                    root_lin_vel[env_ids],
                    root_ang_vel[env_ids],
                ],
                dim=-1,
            ),
            env_ids=env_ids,
        )

        # Set resample flag so env can refresh observations on next step.
        flag_name = f"{self._state_prefix}_motion_resampled"
        resample_flags = getattr(self._env, flag_name, None)
        if resample_flags is None or resample_flags.shape[0] != self.num_envs:
            resample_flags = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        else:
            resample_flags = resample_flags.to(device=self.device, dtype=torch.bool)
        resample_flags[env_ids] = True
        setattr(self._env, flag_name, resample_flags)

    @override
    def _update_command(self, env_ids: torch.Tensor | None = None):
        self.kick_contact_tracker.begin_step(self)
        # Increment time_steps; if a sequence ends, resample based on failure statistics.

        if env_ids is None:
            self.time_steps += 1
        else:
            self.time_steps[env_ids] += 1

        wrap_ids = torch.where(self.time_steps >= self.motion_length)[0]
        if wrap_ids.numel() > 0:
            self._resample_command(wrap_ids)

        # _resample_command writes qpos/qvel but does not refresh derived
        # quantities; forward() so update_relative_body_poses reads the
        # post-teleport robot anchor instead of the stale pre-resample pose.
        # Covers both the wraparound above and a timer-expiry resample that ran
        # in compute before this call.
        if self._pending_forward:
            self._pending_forward = False
            self._env.sim.forward()

        self.update_relative_body_poses()

        # Update target point each step using current ball position.
        self._update_target_points_from_sim()

        # Continuously refresh pre-kick target until contact occurs; then keep it frozen.
        if hasattr(self, "kick_contact_tracker"):
            contact_awarded = self.kick_contact_tracker.get_contact_awarded()
            no_contact_mask = ~contact_awarded
            if torch.any(no_contact_mask):
                self.initial_target_point_pos[no_contact_mask] = self.target_point_pos[
                    no_contact_mask
                ]

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(
            1, len(self.cfg.body_names), 1
        )
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(
            1, len(self.cfg.body_names), 1
        )
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(
            1, len(self.cfg.body_names), 1
        )
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(
            1, len(self.cfg.body_names), 1
        )

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(
            quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat))
        )

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(
            delta_ori_w, self.body_pos_w - anchor_pos_w_repeat
        )

        self.bin_failed_count = (
            self.cfg.adaptive_alpha * self._current_bin_failed
            + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
        )
        self._current_bin_failed.zero_()

    def _update_target_points(self, env_ids: torch.Tensor):
        ids = env_ids
        if ids.numel() == 0:
            return

        self.target_point_pos[ids] = self.soccer_ball_pos[ids]
        # Also save initial target point for kick-direction computation.
        self.initial_target_point_pos[ids] = self.soccer_ball_pos[ids].clone()

        """
        if self.target_point_marker is not None:
            env_origins = getattr(self._env.scene, "env_origins", None)
            if env_origins is not None:
                world_positions = self.target_point_pos + env_origins
            else:
                world_positions = self.target_point_pos
            self.target_point_marker.visualize(world_positions)
            """

    def _update_soccer_ball(self, env_ids: torch.Tensor):
        if self.soccer_ball is None or not hasattr(
            self.soccer_ball, "write_root_state_to_sim"
        ):
            return
        if (
            hasattr(self.soccer_ball, "is_initialized")
            and not self.soccer_ball.is_initialized
        ):
            return
        ids = env_ids
        if ids.numel() == 0:
            return
        env_origins = getattr(self._env.scene, "env_origins", None)
        if env_origins is None:
            return

        ball_pos = self.soccer_ball_pos[ids] + env_origins[ids]
        ball_quat = ball_pos.new_zeros((ids.numel(), 4))
        ball_quat[:, 0] = 1.0

        # Sample initial linear velocity based on config.
        if self.cfg.enable_soccer_ball_init_vel:
            lin_vel_range = self.cfg.soccer_ball_init_lin_vel_range or {}
            lin_vel_ranges = torch.tensor(
                [lin_vel_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]],
                device=self.device,
            )  # [3, 2]
            ball_lin_vel = sample_uniform(
                lin_vel_ranges[:, 0],
                lin_vel_ranges[:, 1],
                (ids.numel(), 3),
                device=self.device,
            )
        else:
            ball_lin_vel = ball_pos.new_zeros((ids.numel(), 3))

        # Set angular velocity to zero.
        ball_ang_vel = ball_pos.new_zeros((ids.numel(), 3))

        ball_state = torch.cat(
            [ball_pos, ball_quat, ball_lin_vel, ball_ang_vel], dim=-1
        )
        self.soccer_ball.write_root_state_to_sim(ball_state, env_ids)

    def _sample_soccer_offset(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        if self._radius_offset_min is None or self._radius_offset_max is None:
            self.curve_radius_offset[env_ids] = 0.0
            return
        if abs(self._radius_offset_max - self._radius_offset_min) < 1e-6:
            self.curve_radius_offset[env_ids] = self._radius_offset_min
            return

        rand = torch.rand(env_ids.numel(), device=self.device)
        span = self._radius_offset_max - self._radius_offset_min
        self.curve_radius_offset[env_ids] = self._radius_offset_min + rand * span

    def _compute_soccer_ball_positions(self, env_ids: torch.Tensor):
        if isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)

        if ids.numel() == 0:
            return

        arc_limit = float(self._target_arc_angle)
        base_height = float(self._target_height)

        for env_id in ids:
            motion_idx = int(self.motion_idx[env_id].item())
            motion_len = max(1, int(self.motion_length[env_id].item()))

            first_anchor = self.motion.get_first_frame_anchor_pos(
                motion_idx,
                self.motion_anchor_body_index,
            )
            last_anchor = self.motion.get_last_frame_anchor_pos(
                motion_idx,
                self.motion_anchor_body_index,
                motion_len,
            )

            radius_vec = last_anchor[:2] - first_anchor[:2]
            radius_sq = torch.dot(radius_vec, radius_vec)
            target_xy = last_anchor[:2]

            radius = (
                torch.sqrt(radius_sq)
                if float(radius_sq) > 1e-12
                else torch.tensor(0.0, device=self.device)
            )
            if float(radius_sq) > 1e-12:
                base_direction = radius_vec / radius
            else:
                base_direction = torch.tensor([1.0, 0.0], device=self.device)

            if arc_limit > 0.0 and float(radius_sq) > 1e-12:
                base_angle = torch.atan2(radius_vec[1], radius_vec[0])
                angle_offset = sample_uniform(
                    -arc_limit, arc_limit, (1,), device=self.device
                ).squeeze(0)
                new_angle = base_angle + angle_offset
                direction = torch.stack((torch.cos(new_angle), torch.sin(new_angle)))
            else:
                direction = base_direction

            radius = torch.clamp(radius + self.curve_radius_offset[env_id], min=0.0)
            target_xy = first_anchor[:2] + radius * direction

            ball_pos = self.soccer_ball_pos.new_empty(3)
            ball_pos[:2] = target_xy
            ball_pos[2] = base_height
            self.soccer_ball_pos[env_id] = ball_pos


@dataclass(kw_only=True)
class MultiMotionSoccerCommandCfg(MultiMotionCommandCfg):
    # Offset configuration for arc distribution and destination height.
    curve_offset_range: dict[str, float | tuple[float, float]] | None = None

    # Initial soccer-ball velocity configuration
    enable_soccer_ball_init_vel: bool | None = None
    soccer_ball_init_lin_vel_range: dict[str, tuple[float, float]] | None = None
    # Blind-zone config: ball is invisiable when robot-ball(x, y) distance is outside [min, max]
    blind_distance_min_range: tuple[float, float] = (0.3, 0.5)
    blind_distance_max_range: tuple[float, float] = (1.5, 2.0)

    def build(self, env: ManagerBasedRlEnv) -> MotionSoccerCommand:
        return MotionSoccerCommand(self, env)
