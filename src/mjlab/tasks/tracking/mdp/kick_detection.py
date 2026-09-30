from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .commands_multi_motion import MultiMotionCommand

    MotionCommand = MultiMotionCommand
else:
    MotionCommand = Any


@dataclass
class KickContactEvent:
    """Contact detection results produced once per policy step."""

    new_contact: torch.Tensor
    kick_detected: torch.Tensor
    peak_force: torch.Tensor
    force_norm: Optional[torch.Tensor] = None


@dataclass
class ContactFootInfo:
    """Foot metadata resolved for environments with an active contact."""

    env_ids: torch.Tensor
    body_indices: torch.Tensor
    sides: torch.Tensor
    expected: torch.Tensor


class KickContactTracker:
    """Shared kick-contact detection state used by rewards and metrics.

    The tracker follows the IsaacLab implementation, while using mjlab's
    ``ContactSensor.data.force`` and ``force_history`` interfaces.
    """

    def __init__(self, env: ManagerBasedRlEnv, state_prefix: str):
        self._env = env
        self._state_prefix = state_prefix
        self._device = env.device
        self._num_envs = env.num_envs
        self._cache_valid = False
        self._cached_event: Optional[KickContactEvent] = None
        self._foot_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def begin_step(self, command: MotionCommand) -> None:
        """Clear the per-step cache and process pending motion resamples."""
        self._cache_valid = False
        self._cached_event = None
        self._handle_resample(command)

    def detect(
        self,
        command: MotionCommand,
        ball_sensor_name: str,
        horizontal_force_threshold: float,
    ) -> KickContactEvent:
        """Detect the first sufficiently strong ball contact per environment."""
        del command  # Kept in the API for parity with the IsaacLab tracker.

        if self._cache_valid and self._cached_event is not None:
            return self._cached_event

        sensor = self._get_contact_sensor(ball_sensor_name)
        if sensor is None:
            event = self._empty_event()
            self._cached_event = event
            self._cache_valid = True
            return event

        data = sensor.data
        forces = data.force_history
        if forces is None:
            forces = data.force

        if forces is None or forces.numel() == 0:
            event = self._empty_event()
            self._cached_event = event
            self._cache_valid = True
            return event

        forces = forces.to(device=self._device)
        if forces.ndim < 2 or forces.shape[-1] != 3:
            raise ValueError(
                f"Expected contact forces with a final dimension of 3, got {tuple(forces.shape)}"
            )
        # ``force_history`` is [B, N, H, 3], while instantaneous force is
        # [B, N, 3]. Flatten all non-batch dimensions after taking the norm.
        force_norm = torch.linalg.norm(forces, dim=-1)
        peak_force = force_norm.reshape(self._num_envs, -1).amax(dim=-1)
        kick_detected = peak_force > horizontal_force_threshold

        contact_awarded = self._get_or_init_bool_tensor(
            "target_contact_awarded", default=False
        )
        new_contact = (~contact_awarded) & kick_detected
        if torch.any(new_contact):
            contact_awarded[new_contact] = True
        self._update_detection_state(new_contact)

        event = KickContactEvent(
            new_contact=new_contact,
            kick_detected=kick_detected,
            peak_force=peak_force,
            force_norm=force_norm,
        )
        self._cached_event = event
        self._cache_valid = True
        return event

    def record_expected_success(
        self, mask: torch.Tensor, expected_mask: torch.Tensor
    ) -> None:
        """Store whether detected contacts used the expected foot."""
        expected_mask = expected_mask.to(device=self._device, dtype=torch.bool)
        expected_state = self._get_or_init_bool_tensor(
            "expected_kick_success", default=False
        )
        expected_state[mask] = expected_mask[mask]

    def get_contact_awarded(self) -> torch.Tensor:
        """Return whether each environment has already produced a kick."""
        return self._get_or_init_bool_tensor("target_contact_awarded", default=False)

    def freeze_proximity_reward(
        self, env_ids: torch.Tensor, reward_values: torch.Tensor
    ) -> None:
        """Freeze proximity rewards at the kick-contact moment."""
        frozen = self._get_or_init_float_tensor(
            "frozen_proximity_reward", default=0.0
        )
        frozen[env_ids] = reward_values.to(device=self._device, dtype=torch.float32)

    def get_frozen_proximity_reward(self) -> torch.Tensor:
        """Return the frozen proximity reward for every environment."""
        return self._get_or_init_float_tensor(
            "frozen_proximity_reward", default=0.0
        )

    def resolve_contact_foot(
        self,
        command: MotionCommand,
        foot_cfg: SceneEntityCfg,
        mask: torch.Tensor,
    ) -> ContactFootInfo:
        """Select the foot closest to the ball for each active environment."""
        env_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if env_ids.numel() == 0:
            empty = torch.zeros(0, dtype=torch.long, device=self._device)
            empty_i8 = torch.zeros(0, dtype=torch.int8, device=self._device)
            return ContactFootInfo(empty, empty, empty_i8, empty_i8)

        body_indices, sides = self._get_foot_metadata(foot_cfg)
        robot = self._env.scene[foot_cfg.name]
        foot_pos = robot.data.body_link_pos_w[env_ids][:, body_indices]
        ball_pos = self._get_ball_position(command, env_ids)

        distances = torch.linalg.norm(
            foot_pos - ball_pos.unsqueeze(1), dim=-1
        )
        closest_idx = torch.argmin(distances, dim=-1)

        selected_body_indices = body_indices[closest_idx]
        hit_sides = sides[closest_idx]

        kick_leg = command.current_kick_leg
        if kick_leg is None:
            expected = torch.full(
                (env_ids.numel(),), -1, dtype=torch.int8, device=self._device
            )
        else:
            expected = kick_leg[env_ids].to(
                device=self._device, dtype=torch.int8
            ).clamp(min=0)

        return ContactFootInfo(
            env_ids, selected_body_indices, hit_sides, expected
        )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset tracker state explicitly when the owning command is reset."""
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self._device)
        env_ids = env_ids.to(device=self._device, dtype=torch.long)

        for suffix in (
            "target_contact_awarded",
            "kick_success",
            "expected_kick_success",
        ):
            self._get_or_init_bool_tensor(suffix, default=False)[env_ids] = False
        self._get_or_init_float_tensor("frozen_proximity_reward", default=0.0)[
            env_ids
        ] = 0.0
        self._cache_valid = False
        self._cached_event = None

    def _get_ball_position(
        self, command: MotionCommand, env_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return ball positions in world coordinates.

        Soccer commands may expose ``soccer_ball_pos`` in environment-local
        coordinates, matching the IsaacLab implementation. For native mjlab
        scenes, fall back to the ``ball`` entity's world position.
        """
        command_ball_pos = getattr(command, "soccer_ball_pos", None)
        if command_ball_pos is not None:
            ball_pos = command_ball_pos[env_ids].to(device=self._device)
            env_origins = getattr(self._env.scene, "env_origins", None)
            if env_origins is not None:
                ball_pos = ball_pos + env_origins[env_ids]
            return ball_pos

        ball = self._env.scene["ball"]
        return ball.data.root_link_pos_w[env_ids].to(device=self._device)

    def _handle_resample(self, command: MotionCommand) -> None:
        """Reset kick state for environments flagged by the command."""
        flag_name = self._tensor_name("motion_resampled")
        resample_flags = getattr(self._env, flag_name, None)
        if resample_flags is None or resample_flags.shape[0] != self._num_envs:
            return

        resample_flags = resample_flags.to(
            device=self._device, dtype=torch.bool
        )
        if not torch.any(resample_flags):
            return

        contact_state = self._get_or_init_bool_tensor(
            "target_contact_awarded", default=False
        )
        kick_success_state = self._get_or_init_bool_tensor(
            "kick_success", default=False
        )
        expected_state = self._get_or_init_bool_tensor(
            "expected_kick_success", default=False
        )

        eligible_mask = resample_flags.clone()
        step_buf = getattr(self._env, "episode_length_buf", None)
        if step_buf is not None:
            step_buf = step_buf.to(device=self._device, dtype=torch.long)
            eligible_mask &= step_buf > 1

        num_resampled = int(resample_flags.sum().item())
        num_eligible = int(eligible_mask.sum().item())
        metrics = getattr(command, "metrics", None)
        if num_resampled > 0 and metrics is not None:
            for name in (
                "kick_success_rate",
                "expected_kick_success_rate",
            ):
                if name not in metrics or metrics[name].shape[0] != self._num_envs:
                    metrics[name] = torch.zeros(
                        self._num_envs,
                        device=self._device,
                        dtype=torch.float32,
                    )

            if num_eligible > 0:
                metrics["kick_success_rate"].fill_(
                    kick_success_state[eligible_mask].float().mean().item()
                )
                metrics["expected_kick_success_rate"].fill_(
                    expected_state[eligible_mask].float().mean().item()
                )

        contact_state[resample_flags] = False
        kick_success_state[resample_flags] = False
        expected_state[resample_flags] = False
        self._get_or_init_float_tensor("frozen_proximity_reward", default=0.0)[
            resample_flags
        ] = 0.0
        self._reset_reward_timers(resample_flags)

        resample_flags[resample_flags] = False
        setattr(self._env, flag_name, resample_flags)

    def _reset_reward_timers(self, resample_flags: torch.Tensor) -> None:
        """Reset reward timer state after a motion resample."""
        timer_suffixes = (
            "dir_align_timer",
            "dir_align_prev",
            "speed_timer",
            "speed_prev",
            "z_speed_timer",
            "z_speed_prev",
        )
        for suffix in timer_suffixes:
            timer_name = f"_{self._state_prefix}_{suffix}"
            timer = getattr(self._env, timer_name, None)
            if timer is not None and timer.shape[0] == self._num_envs:
                timer[resample_flags] = 0

    def _tensor_name(self, suffix: str) -> str:
        return f"{self._state_prefix}_{suffix}"

    def _get_contact_sensor(self, name: str) -> Optional[ContactSensor]:
        sensors = getattr(self._env.scene, "sensors", None)
        if sensors is not None:
            if isinstance(sensors, dict):
                sensor = sensors.get(name)
            else:
                try:
                    sensor = sensors[name]
                except (KeyError, TypeError):
                    sensor = None
            if sensor is not None:
                return sensor

        try:
            sensor = self._env.scene[name]
        except (KeyError, TypeError):
            return None
        return sensor if isinstance(sensor, ContactSensor) else None

    def _get_or_init_bool_tensor(
        self, suffix: str, default: bool
    ) -> torch.Tensor:
        name = self._tensor_name(suffix)
        tensor = getattr(self._env, name, None)
        if tensor is None or tensor.shape[0] != self._num_envs:
            tensor = torch.full(
                (self._num_envs,),
                default,
                dtype=torch.bool,
                device=self._device,
            )
        else:
            tensor = tensor.to(device=self._device, dtype=torch.bool)
        setattr(self._env, name, tensor)
        return tensor

    def _get_or_init_float_tensor(
        self, suffix: str, default: float
    ) -> torch.Tensor:
        name = self._tensor_name(suffix)
        tensor = getattr(self._env, name, None)
        if tensor is None or tensor.shape[0] != self._num_envs:
            tensor = torch.full(
                (self._num_envs,),
                default,
                dtype=torch.float32,
                device=self._device,
            )
        else:
            tensor = tensor.to(device=self._device, dtype=torch.float32)
        setattr(self._env, name, tensor)
        return tensor

    def _update_detection_state(self, new_contact: torch.Tensor) -> None:
        if torch.any(new_contact):
            kick_success_state = self._get_or_init_bool_tensor(
                "kick_success", default=False
            )
            kick_success_state[new_contact] = True

    def _get_foot_metadata(
        self, foot_cfg: SceneEntityCfg
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._foot_cache is not None:
            return self._foot_cache

        if foot_cfg.body_names is None:
            raise ValueError(
                "foot_cfg.body_names must be set for kick contact resolution"
            )
        body_names = (
            (foot_cfg.body_names,)
            if isinstance(foot_cfg.body_names, str)
            else tuple(foot_cfg.body_names)
        )

        robot = self._env.scene[foot_cfg.name]
        body_ids, resolved_names = robot.find_bodies(
            body_names, preserve_order=True
        )
        body_indices = torch.as_tensor(
            body_ids, dtype=torch.long, device=self._device
        )
        sides = torch.tensor(
            [
                0 if "left" in name.lower()
                else 1 if "right" in name.lower()
                else -1
                for name in resolved_names
            ],
            dtype=torch.int8,
            device=self._device,
        )
        if body_indices.numel() != sides.numel():
            raise ValueError(
                "Resolved foot body count does not match foot_cfg.body_names"
            )

        self._foot_cache = (body_indices, sides)
        return self._foot_cache

    def _empty_event(self) -> KickContactEvent:
        empty_mask = torch.zeros(
            self._num_envs, dtype=torch.bool, device=self._device
        )
        zero_force = torch.zeros(
            self._num_envs, dtype=torch.float32, device=self._device
        )
        return KickContactEvent(
            new_contact=empty_mask,
            kick_detected=empty_mask,
            peak_force=zero_force,
            force_norm=zero_force,
        )
