from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)
from mjlab.viewer.debug_visualizer import DebugVisualizer

from collections.abc import Callable
from typing import Any

import viser

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv

_DESIRED_FRAME_COLORS = ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5), (0.5, 0.5, 1.0))


class MultiMotionLoader:
    def __init__(
        self, motion_files: list[str], body_indexes: torch.Tensor, device: str = "cpu"
    ):
        assert len(motion_files) > 0, "motion_files must not be empty"
        self.num_files = len(motion_files)
        self._body_indexes = body_indexes
        self.device = device
        joint_pos_list = []
        joint_vel_list = []
        body_pos_w_list = []
        body_quat_w_list = []
        body_lin_vel_w_list = []
        body_ang_vel_w_list = []
        self.fps_list = []
        max_T = 0

        for motion_file in motion_files:
            assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
            data = np.load(motion_file)

            self.fps_list.append(data["fps"])

            jp = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
            jv = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
            bp = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
            bq = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
            blv = torch.tensor(
                data["body_lin_vel_w"], dtype=torch.float32, device=device
            )
            bav = torch.tensor(
                data["body_ang_vel_w"], dtype=torch.float32, device=device
            )
            joint_pos_list.append(jp) 
            joint_vel_list.append(jv)
            body_pos_w_list.append(bp)
            body_quat_w_list.append(bq)
            body_lin_vel_w_list.append(blv)
            body_ang_vel_w_list.append(bav)

            max_T = max(max_T, jp.shape[0])

        # Pad all files to max_T and stack into tensors.
        def pad_tensor_list(tensor_list, pad_value=0.0):
            padded = []
            for t in tensor_list:
                T, *rest = t.shape
                pad_size = [max_T - T] + rest
                pad_tensor = torch.cat(
                    [t, torch.full([*pad_size], pad_value, device=self.device)], dim=0
                )
                # pad_tensor = torch.cat([t, torch.full([*pad_size], pad_value, device=self.device, dtype=t.dtype)], dim=0)
                padded.append(pad_tensor)
            return torch.stack(padded, dim=0)  # shape: (num_files, max_T, ...)

        self.joint_pos = pad_tensor_list(joint_pos_list)
        self.joint_vel = pad_tensor_list(joint_vel_list)
        self._body_pos_w = pad_tensor_list(body_pos_w_list)
        self._body_quat_w = pad_tensor_list(body_quat_w_list)
        self._body_lin_vel_w = pad_tensor_list(body_lin_vel_w_list)
        self._body_ang_vel_w = pad_tensor_list(body_ang_vel_w_list)

        self.time_step_total = max_T  # Maximum frame count.
        self.file_lengths = torch.tensor(
            [jp.shape[0] for jp in joint_pos_list], dtype=torch.long, device=self.device
        )

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, :, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, :, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, :, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, :, self._body_indexes]


class MultiMotionCommand(CommandTerm):
    cfg: MultiMotionCommandCfg
    env: ManagerBasedRlEnv

    def __init__(self, cfg: MultiMotionCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)

        self.robot: Entity = env.scene[cfg.entity_name]
        self.robot_anchor_body_index = self.robot.body_names.index(
            self.cfg.anchor_body_name
        )
        self.motion_anchor_body_index = self.cfg.body_names.index(
            self.cfg.anchor_body_name
        )
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )

        self.motion = MultiMotionLoader(
            self.cfg.motion_files, self.body_indexes, device=self.device
        )

        self.time_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.motion_idx = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.motion_length = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        # Randomly assign initial motions.
        if self.motion.num_files > 1:
            self.motion_idx = torch.randint(
                0,
                self.motion.num_files,
                (self.num_envs,),
                dtype=torch.long,
                device=self.device,
            )
        # Initialize per-environment motion lengths.
        self.motion_length[:] = self.motion.file_lengths[self.motion_idx]

        self.body_pos_relative_w = torch.zeros(
            self.num_envs, len(cfg.body_names), 3, device=self.device
        )
        self.body_quat_relative_w = torch.zeros(
            self.num_envs, len(cfg.body_names), 4, device=self.device
        )
        self.body_quat_relative_w[:, :, 0] = 1.0

        # Adaptive sampling settings.
        # Compute bin count: decimation * dt is one simulation step duration.
        # Thus each bin corresponds to ~1 second and bin_count is the total number of bins.
        self.bin_count = (
            int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.step_dt)))
            + 1
        )
        self.bin_failed_count = torch.zeros(
            (self.motion.num_files, self.bin_count),
            dtype=torch.float,
            device=self.device,
        )
        self._current_bin_failed = torch.zeros_like(self.bin_failed_count)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)],
            device=self.device,
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics["error_anchor_pos"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["error_anchor_rot"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["error_anchor_lin_vel"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["error_anchor_ang_vel"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["sampling_top1_prob"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["sampling_top1_bin"] = torch.zeros(
            self.num_envs, device=self.device
        )

        self._ghost_model = None
        self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)
        self._pending_forward = False

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.motion_idx, self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.motion_idx, self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return (
            self.motion.body_pos_w[self.motion_idx, self.time_steps]
            + self._env.scene.env_origins[:, None, :]
        )

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.motion_idx, self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.motion_idx, self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.motion_idx, self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return (
            self.motion.body_pos_w[
                self.motion_idx, self.time_steps, self.motion_anchor_body_index
            ]
            + self._env.scene.env_origins
        )

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[
            self.motion_idx, self.time_steps, self.motion_anchor_body_index
        ]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[
            self.motion_idx, self.time_steps, self.motion_anchor_body_index
        ]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[
            self.motion_idx, self.time_steps, self.motion_anchor_body_index
        ]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_body_index]

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(
            self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1
        )
        self.metrics["error_anchor_rot"] = quat_error_magnitude(
            self.anchor_quat_w, self.robot_anchor_quat_w
        )
        self.metrics["error_anchor_lin_vel"] = torch.norm(
            self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1
        )
        self.metrics["error_anchor_ang_vel"] = torch.norm(
            self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1
        )

        self.metrics["error_body_pos"] = torch.norm(
            self.body_pos_relative_w - self.robot_body_pos_w, dim=-1
        ).mean(dim=-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(
            self.body_quat_relative_w, self.robot_body_quat_w
        ).mean(dim=-1)

        self.metrics["error_body_lin_vel"] = torch.norm(
            self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1
        ).mean(dim=-1)
        self.metrics["error_body_ang_vel"] = torch.norm(
            self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1
        ).mean(dim=-1)

        self.metrics["error_joint_pos"] = torch.norm(
            self.joint_pos - self.robot_joint_pos, dim=-1
        )
        self.metrics["error_joint_vel"] = torch.norm(
            self.joint_vel - self.robot_joint_vel, dim=-1
        )

    def _adaptive_sampling(self, env_ids: torch.Tensor):
        episode_failed = self._env.termination_manager.terminated[env_ids]
        # Clear failure histogram for the current update.
        self._current_bin_failed.zero_()

        if torch.any(episode_failed):
            # For failed environments, count the corresponding motion bins.
            failed_env_mask = episode_failed
            failed_motion_idx = self.motion_idx[env_ids][failed_env_mask]  # [K]
            failed_lengths = (
                self.motion_length[env_ids][failed_env_mask].clamp(min=1).float()
            )  # [K]
            failed_steps = self.time_steps[env_ids][failed_env_mask].float()  # [K]
            # Map time_steps to normalized phase [0, 1], then to bins.
            failed_phase = failed_steps / (failed_lengths - 1.0 + 1e-6)
            failed_bins = torch.clamp(
                (failed_phase * self.bin_count).long(), 0, self.bin_count - 1
            )  # [K]
            # Accumulate into a 2D histogram via flattened indices.
            flat_idx = failed_motion_idx * self.bin_count + failed_bins  # [K]
            flat_size = int(self.motion.num_files * self.bin_count)

            # Accumulate safely on GPU to avoid CPU fallback and sync overhead.
            flat_counts = torch.zeros(
                flat_size, dtype=self._current_bin_failed.dtype, device=self.device
            )
            if flat_idx.numel() > 0:
                # Ensure indices are on the same device and in long dtype.
                flat_idx = flat_idx.to(self.device).long()
                ones = torch.ones_like(
                    flat_idx, dtype=flat_counts.dtype, device=self.device
                )
                flat_counts.index_add_(0, flat_idx, ones)

            flat_counts = flat_counts.float()
            # In-place write to keep dtype/device stable.
            self._current_bin_failed[:] = flat_counts.view(
                self.motion.num_files, self.bin_count
            )

        # Probability: EMA failure counts plus a uniform prior.
        # Add self.cfg.adaptive_uniform_ratio / (M * B) per element to keep total mass consistent.
        M = max(1, int(self.motion.num_files))
        B = max(1, int(self.bin_count))
        uniform_per_pair = self.cfg.adaptive_uniform_ratio / float(M * B)
        probs = self.bin_failed_count + uniform_per_pair  # [M, B]
        # Non-causal padding + convolution to smooth along bins per motion.
        probs = torch.nn.functional.pad(
            probs.unsqueeze(1),  # [M, 1, B]
            (0, self.cfg.adaptive_kernel_size - 1),
            mode="replicate",
        )
        probs = torch.nn.functional.conv1d(probs, self.kernel.view(1, 1, -1)).squeeze(
            1
        )  # [M, B]

        # Flatten and sample from joint (motion, bin) distribution.
        probs = probs.view(-1)  # [M*B]
        probs = probs / (probs.sum() + 1e-12)

        sampled_flat = torch.multinomial(probs, len(env_ids), replacement=True)  # [E]
        sampled_motion = sampled_flat // self.bin_count  # [E]
        sampled_bins = sampled_flat % self.bin_count  # [E]

        # Map sampled bins to per-motion time_steps with small random offsets.
        self.motion_idx[env_ids] = sampled_motion
        self.motion_length[env_ids] = self.motion.file_lengths[self.motion_idx[env_ids]]
        rand_offset = sample_uniform(
            0.0, 1.0, (len(env_ids),), device=self.device
        ).float()  # [E]
        sampled_phase = (sampled_bins.float() + rand_offset) / float(
            self.bin_count
        )  # [E]
        self.time_steps[env_ids] = (
            sampled_phase * (self.motion_length[env_ids].float() - 1)
        ).long()

        # Metrics for the joint distribution.
        H = -(probs * (probs + 1e-12).log()).sum()
        denom = math.log(self.bin_count * max(1, int(self.motion.num_files)))
        H_norm = H / denom if denom > 1e-12 else torch.tensor(0.0, device=probs.device)
        pmax, imax = probs.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = (
            imax % self.bin_count
        ).float() / self.bin_count

    def _uniform_sampling(self, env_ids: torch.Tensor):
        # Sample motion and time-step separately to avoid out-of-range issues.
        # First, sample motions.
        motion_indices = torch.randint(
            0, self.motion.num_files, (len(env_ids),), device=self.device
        )
        self.motion_idx[env_ids] = motion_indices
        self.motion_length[env_ids] = self.motion.file_lengths[motion_indices]

        # Then sample a time-step for each selected motion.
        # time_phase = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
        # Start each selected motion from frame 0.
        time_phase = torch.zeros(len(env_ids), device=self.device)

        self.time_steps[env_ids] = (
            time_phase * (self.motion_length[env_ids].float() - 1)
        ).long()
        self.metrics["sampling_entropy"][:] = 1.0
        self.metrics["sampling_top1_prob"][:] = 1.0 / self.bin_count
        self.metrics["sampling_top1_bin"][:] = 0.5

    def _write_reference_state_to_sim(
        self,
        env_ids: torch.Tensor,
        root_pos: torch.Tensor,
        root_ori: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> None:
        """Clip joint positions and write root + joint state to sim."""
        soft_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, soft_limits[:, :, 0], soft_limits[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.reset(env_ids=env_ids)

    def _resample_command(self, env_ids: torch.Tensor):
        if self.cfg.sampling_mode == "start":
            self.time_steps[env_ids] = 0
        elif self.cfg.sampling_mode == "uniform":
            self._uniform_sampling(env_ids)
        else:
            assert self.cfg.sampling_mode == "adaptive"
            self._adaptive_sampling(env_ids)

        root_pos = self.body_pos_w[env_ids, 0].clone()
        root_ori = self.body_quat_w[env_ids, 0].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
        root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

        range_list = [
            self.cfg.pose_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
        )
        root_pos += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(
            rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
        )
        root_ori = quat_mul(orientations_delta, root_ori)
        range_list = [
            self.cfg.velocity_range.get(key, (0.0, 0.0))
            for key in ["x", "y", "z", "roll", "pitch", "yaw"]
        ]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
        )
        root_lin_vel += rand_samples[:, :3]
        root_ang_vel += rand_samples[:, 3:]

        joint_pos = self.joint_pos[env_ids].clone()
        joint_vel = self.joint_vel[env_ids]

        joint_pos += sample_uniform(
            lower=self.cfg.joint_position_range[0],
            upper=self.cfg.joint_position_range[1],
            size=joint_pos.shape,
            device=joint_pos.device,  # type: ignore
        )

        self._write_reference_state_to_sim(
            env_ids,
            root_pos,
            root_ori,
            root_lin_vel,
            root_ang_vel,
            joint_pos,
            joint_vel,
        )
        self._pending_forward = True

    def update_relative_body_poses(self) -> None:
        """Recompute ``body_pos_relative_w`` and ``body_quat_relative_w``.

        Called after ``reset_to_frame`` so that termination checks that
        compare relative body positions see the correct state.
        """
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

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        extras = super().reset(env_ids)
        # Reset-path resamples are followed by the env's own forward(); only
        # compute-path resamples (wraparound or timer expiry) need our refresh.
        self._pending_forward = False
        return extras

    # Called every step in the mjlab main loop.
    def _update_command(self, env_ids: torch.Tensor | None = None):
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

        # Fold failure counts into the EMA only on the per-step update so
        # manual resets do not decay it faster.
        if env_ids is None and self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count = (
                self.cfg.adaptive_alpha * self._current_bin_failed
                + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
            )
        self._current_bin_failed.zero_()

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        """Draw ghost robot or frames based on visualization mode."""
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices:
            return

        if self.cfg.viz.mode == "ghost":
            if self._ghost_model is None:
                # Build a ghost model with only visual geoms visible. Collision geoms (nonzero
                # contype/conaffinity) get alpha=0 so the viewer's alpha filter excludes them.
                self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
                for gi in range(self._ghost_model.ngeom):
                    if (
                        self._ghost_model.geom_contype[gi] != 0
                        or self._ghost_model.geom_conaffinity[gi] != 0
                    ):
                        self._ghost_model.geom_rgba[gi, 3] = 0
                    else:
                        self._ghost_model.geom_rgba[gi] = self._ghost_color

            entity: Entity = self._env.scene[self.cfg.entity_name]
            indexing = entity.indexing
            free_joint_q_adr = indexing.free_joint_q_adr.cpu().numpy()
            joint_q_adr = indexing.joint_q_adr.cpu().numpy()

            for batch in env_indices:
                qpos = np.zeros(self._env.sim.mj_model.nq)
                qpos[free_joint_q_adr[0:3]] = self.body_pos_w[batch, 0].cpu().numpy()
                qpos[free_joint_q_adr[3:7]] = self.body_quat_w[batch, 0].cpu().numpy()
                qpos[joint_q_adr] = self.joint_pos[batch].cpu().numpy()

                visualizer.add_ghost_mesh(
                    qpos,
                    model=self._ghost_model,
                    label=f"ghost_{batch}",
                )

        elif self.cfg.viz.mode == "frames":
            for batch in env_indices:
                desired_body_pos = self.body_pos_w[batch].cpu().numpy()
                desired_body_quat = self.body_quat_w[batch]
                desired_body_rotm = matrix_from_quat(desired_body_quat).cpu().numpy()

                current_body_pos = self.robot_body_pos_w[batch].cpu().numpy()
                current_body_quat = self.robot_body_quat_w[batch]
                current_body_rotm = matrix_from_quat(current_body_quat).cpu().numpy()

                for i, body_name in enumerate(self.cfg.body_names):
                    visualizer.add_frame(
                        position=desired_body_pos[i],
                        rotation_matrix=desired_body_rotm[i],
                        scale=0.08,
                        label=f"desired_{body_name}_{batch}",
                        axis_colors=_DESIRED_FRAME_COLORS,
                    )
                    visualizer.add_frame(
                        position=current_body_pos[i],
                        rotation_matrix=current_body_rotm[i],
                        scale=0.12,
                        label=f"current_{body_name}_{batch}",
                    )

                desired_anchor_pos = self.anchor_pos_w[batch].cpu().numpy()
                desired_anchor_quat = self.anchor_quat_w[batch]
                desired_rotation_matrix = (
                    matrix_from_quat(desired_anchor_quat).cpu().numpy()
                )
                visualizer.add_frame(
                    position=desired_anchor_pos,
                    rotation_matrix=desired_rotation_matrix,
                    scale=0.1,
                    label=f"desired_anchor_{batch}",
                    axis_colors=_DESIRED_FRAME_COLORS,
                )

                current_anchor_pos = self.robot_anchor_pos_w[batch].cpu().numpy()
                current_anchor_quat = self.robot_anchor_quat_w[batch]
                current_rotation_matrix = (
                    matrix_from_quat(current_anchor_quat).cpu().numpy()
                )
                visualizer.add_frame(
                    position=current_anchor_pos,
                    rotation_matrix=current_rotation_matrix,
                    scale=0.15,
                    label=f"current_anchor_{batch}",
                )

    def create_gui(
        self,
        name: str,
        server: viser.ViserServer,
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        """Create motion scrubber controls in the Viser viewer."""
        max_frame = int(self.motion.time_step_total) - 1

        with server.gui.add_folder(name.capitalize()):
            scrubber = server.gui.add_slider(
                "Frame",
                min=0,
                max=max_frame,
                step=1,
                initial_value=0,
            )

            @scrubber.on_update
            def _(_) -> None:
                idx = get_env_idx()
                self.time_steps[idx] = int(scrubber.value)
                if on_change is not None:
                    on_change()

            all_envs_cb = server.gui.add_checkbox("All envs", initial_value=True)
            start_btn = server.gui.add_button("Start Here")

            @start_btn.on_click
            def _(_) -> None:
                if request_action is not None:
                    request_action(
                        "CUSTOM",
                        {"type": "gui_reset", "all_envs": all_envs_cb.value},
                    )

        self._scrubber_handles = (scrubber, all_envs_cb, start_btn)
        self._set_scrubber_disabled(True)

    def _set_scrubber_disabled(self, disabled: bool) -> None:
        """Enable or disable the motion scrubber GUI controls."""
        for handle in self._scrubber_handles:
            handle.disabled = disabled

    def on_viewer_pause(self, paused: bool) -> None:
        if hasattr(self, "_scrubber_handles"):
            self._set_scrubber_disabled(not paused)

    def apply_gui_reset(self, env_ids: torch.Tensor) -> bool:
        if not hasattr(self, "_scrubber_handles"):
            return False
        frame = int(self._scrubber_handles[0].value)
        self.reset_to_frame(env_ids, frame)
        # reset_to_frame writes qpos/qvel; forward so update_relative_body_poses
        # reads the scrubbed pose instead of the stale pre-scrub kinematics.
        self._env.sim.forward()
        self.update_relative_body_poses()
        return True

    def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
        """Reset to exact reference state at a specific frame.

        Like ``_resample_command`` but deterministic: no random
        perturbations to pose, velocity, or joint positions.
        """
        self.time_steps[env_ids] = frame
        self._write_reference_state_to_sim(
            env_ids,
            self.body_pos_w[env_ids, 0],
            self.body_quat_w[env_ids, 0],
            self.body_lin_vel_w[env_ids, 0],
            self.body_ang_vel_w[env_ids, 0],
            self.joint_pos[env_ids],
            self.joint_vel[env_ids],
        )


@dataclass(kw_only=True)
class MultiMotionCommandCfg(CommandTermCfg):
    motion_files: list[str]
    anchor_body_name: str
    body_names: tuple[str, ...]
    entity_name: str
    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001
    sampling_mode: Literal["adaptive", "uniform", "start"] = "adaptive"

    @dataclass
    class VizCfg:
        mode: Literal["ghost", "frames"] = "ghost"
        ghost_color: tuple[float, float, float, float] = (0.5, 0.7, 0.5, 0.5)

    viz: VizCfg = field(default_factory=VizCfg)

    def build(self, env: ManagerBasedRlEnv) -> MultiMotionCommand:
        return MultiMotionCommand(self, env)
