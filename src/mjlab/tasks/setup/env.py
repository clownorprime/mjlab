"""Continuous physics across VELOCITY, setup and frozen kick execution."""

from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import cast

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.tasks.setup.buffers import SetupStartStateCache
from mjlab.tasks.setup.command import (
    KICK,
    SETUP,
    VELOCITY,
    SetupCommand,
    SetupCommandCfg,
    wrap,
    yaw,
)
from mjlab.tasks.setup.env_cfg import REPO_ROOT
from mjlab.tasks.setup.policies import FrozenPolicy
from mjlab.tasks.setup.rewards import PrepareRewardCfg, prepare_reward_terms
from mjlab.utils.lab_api.math import quat_apply_inverse


@dataclass
class SetupOptions:
    velocity_policy: str = str(
        REPO_ROOT
        / "logs/rsl_rl/g1_velocity/2026-12-10_13-02-22/2026-12-10_13-02-22.onnx"
    )
    kick_policy: str = str(REPO_ROOT / "pt_file/soccer_standard_stage_3.onnx")
    approach_timeout: float = 30.0
    setup_timeout: float = 4.0
    kick_tail: float = 1.0
    position_tolerance: float = 0.05
    relaxed_position_tolerance: float = 0.10
    position_dwell_time: float = 5.0
    heading_tolerance: float = 0.08
    kick_return_weight: float = 1.0
    failure_penalty: float = 5.0
    contact_offset: float = 0.0
    translation_weight: float = 1.0
    rotation_weight: float = 1.0
    prepare_reward: PrepareRewardCfg = field(default_factory=PrepareRewardCfg)


class SetupEnv(ManagerBasedRlEnv):
    """Accept 30 setup actions; route actual joint commands by episode stage."""

    _motion_motion_resampled: torch.Tensor

    def __init__(
        self,
        cfg: ManagerBasedRlEnvCfg,
        device: str,
        options: SetupOptions | None = None,
    ):
        self.options = options or SetupOptions()
        for path in (self.options.velocity_policy, self.options.kick_policy):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        self.velocity = FrozenPolicy(self.options.velocity_policy, 99, device)
        self.kick = FrozenPolicy(self.options.kick_policy, 170, device)
        for duration in (self.options.approach_timeout, self.options.setup_timeout):
            if duration <= 0:
                raise ValueError("Phase timeouts must be positive")
        if (
            not 0
            < self.options.position_tolerance
            < self.options.relaxed_position_tolerance
        ):
            raise ValueError(
                "Relaxed position tolerance must exceed position tolerance"
            )
        if self.options.position_dwell_time <= 0:
            raise ValueError("Position dwell time must be positive")
        command_cfg = cfg.commands["motion"]
        assert isinstance(command_cfg, SetupCommandCfg)
        command_cfg.contact_offset = self.options.contact_offset
        command_cfg.translation_weight = self.options.translation_weight
        command_cfg.rotation_weight = self.options.rotation_weight
        cfg.auto_reset = False
        super().__init__(cfg, device=device)
        self.motion = cast(SetupCommand, self.command_manager.get_term("motion"))
        robot = self.scene["robot"]
        for policy in (self.velocity, self.kick):
            if policy.metadata.get("joint_names", "").split(",") != list(
                robot.joint_names
            ):
                raise ValueError("Frozen policy joint order differs from the robot")
        if self.kick.metadata.get("body_names", "").split(",") != list(
            self.motion.cfg.body_names
        ):
            raise ValueError("Kick policy body order differs from the reference bodies")
        for name in (
            "default_joint_pos",
            "action_scale",
            "joint_stiffness",
            "joint_damping",
        ):
            if self.velocity.metadata.get(name) != self.kick.metadata.get(name):
                raise ValueError(
                    f"Velocity/kick {name} mismatch; explicit remapping required"
                )
        if abs(self.step_dt - 0.02) > 1e-6:
            raise ValueError("Frozen policies require a 0.02 s control step")
        self.kick_returns = torch.zeros(self.num_envs, device=self.device)
        self.setup_start_state_cache = SetupStartStateCache(
            self.num_envs, 0, self.device
        )
        self.cache_rollout_steps = 256
        self.current_setup_slots = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.episode_scores = torch.zeros(self.num_envs, device=self.device)
        # Episode origin is for metrics only; online VELOCITY-to-SETUP transitions
        # must not change it halfway through an episode.
        self.episode_from_cache = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.cache_hits = 0
        self.online_handoffs = 0

    def setup_start_probability(self) -> float:
        """Start 50% of eligible episodes from cached setup states."""
        return 0.50

    def setup_start_state(self) -> dict[str, torch.Tensor]:
        """Physics, reference placement and action history at VELOCITY-to-setup entry."""
        state = {
            f"sim/{name}": getattr(self.sim.data, name)
            for name in (
                "qpos",
                "qvel",
                "qacc_warmstart",
                "ctrl",
                "act",
                "mocap_pos",
                "mocap_quat",
            )
        }
        for name in (
            "motion_idx",
            "motion_length",
            "rotation",
            "translation",
            "target",
            "initial_target_point_pos",
            "integral",
        ):
            state[f"command/{name}"] = getattr(self.motion, name)
        for name in ("action", "prev_action", "prev_prev_action"):
            state[f"action/{name}"] = getattr(self.action_manager, name)
        return state

    def reset(self, *, seed=None, env_ids=None, options=None):
        if hasattr(self, "kick_returns"):
            self.kick_returns[env_ids if env_ids is not None else slice(None)] = 0
            self.episode_scores[env_ids if env_ids is not None else slice(None)] = 0
            self.episode_from_cache[env_ids if env_ids is not None else slice(None)] = (
                False
            )
            self.current_setup_slots[
                env_ids if env_ids is not None else slice(None)
            ] = -1
        # A new episode normally starts in VELOCITY. The base reset initializes its
        # randomized scene and command before a cached setup start can replace it.
        result = super().reset(seed=seed, env_ids=env_ids, options=options)
        if not hasattr(self, "setup_start_state_cache"):
            return result
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else env_ids
        )
        # Sample only for slots resetting now. During step(), the live VELOCITY
        # approach creates cache entries but never restores one mid-episode.
        chosen, slots, state = self.setup_start_state_cache.sample(
            ids, self.setup_start_probability()
        )
        if chosen.numel():
            # Restore a state VELOCITY reached earlier in each chosen slot. The
            # remaining slots keep the fresh reset state and start in VELOCITY.
            targets = self.setup_start_state()
            for name, value in state.items():
                targets[name][chosen] = value
            # step() routes only phase == VELOCITY through the frozen VELOCITY policy, so
            # these slots receive setup actions on their very next step.
            self.motion.phase[chosen] = SETUP
            self.episode_from_cache[chosen] = True
            self.current_setup_slots[chosen] = slots
            self.motion.elapsed[chosen] = 0
            self.motion.approach_band_steps[chosen] = 0
            self.motion.time_steps[chosen] = 0
            self.cache_hits += len(chosen)
            # Reset invalidates sensor history; refresh derived states and IMU
            # after restoring the cached physics, without advancing simulation.
            self.sim.forward()
            self.motion.update_relative_body_poses()
            self.motion._update_target_points_from_sim()
            self.sim.sense()
            self.observation_manager.reset(env_ids=chosen)
            self.obs_buf = self.observation_manager.compute(
                update_history=True, env_ids=chosen
            )
            result = self.obs_buf, self.extras
        return result

    def get_observations(self):
        return self.obs_buf

    def approach_command(self):
        c = self.motion
        delta = quat_apply_inverse(
            c.robot_anchor_quat_w, c.target - c.robot_anchor_pos_w
        )
        angle = wrap(yaw(c.anchor_quat_w) - yaw(c.robot_anchor_quat_w))
        active = c.phase == VELOCITY
        distance = delta[:, :2].norm(dim=-1)
        in_band = active & (distance >= self.options.position_tolerance)
        in_band &= distance <= self.options.relaxed_position_tolerance
        c.approach_band_steps = torch.where(in_band, c.approach_band_steps + 1, 0)
        dwell_steps = ceil(self.options.position_dwell_time / self.step_dt)
        position_reached = (distance < self.options.position_tolerance) | (
            c.approach_band_steps >= dwell_steps
        )
        reached = position_reached & (angle.abs() < self.options.heading_tolerance)
        c.integral[active] += delta[active, :2] * self.step_dt
        c.integral.clamp_(-0.6, 0.6)
        command = self.approach_velocity_command()
        command[reached] = 0
        return command, reached

    def approach_velocity_command(self) -> torch.Tensor:
        """Compute the current body-frame command without advancing controller state."""
        c = cast(SetupCommand, self.command_manager.get_term("motion"))
        delta = quat_apply_inverse(
            c.robot_anchor_quat_w, c.target - c.robot_anchor_pos_w
        )
        angle = wrap(yaw(c.anchor_quat_w) - yaw(c.robot_anchor_quat_w))
        return torch.stack(
            (
                (10 * delta[:, 0] + 0.5 * c.integral[:, 0]).clamp(-0.3, 0.3),
                (10 * delta[:, 1] + 0.5 * c.integral[:, 1]).clamp(-0.5, 0.5),
                (2 * angle).clamp(-0.3, 0.3),
            ),
            dim=-1,
        )

    def safe_actions(self, actions: torch.Tensor):
        """Bound position targets by soft joint limits before PD actuation."""
        if not torch.isfinite(actions).all():
            raise ValueError("Non-finite policy action")
        data = self.scene["robot"].data
        action = cast(JointPositionAction, self.action_manager.get_term("joint_pos"))
        scale = action.scale
        target = actions * scale + data.default_joint_pos - data.encoder_bias
        limits = data.soft_joint_pos_limits
        target = target.clamp(limits[..., 0], limits[..., 1])
        return (target - data.default_joint_pos + data.encoder_bias) / scale

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        if action.shape != (self.num_envs, 30):
            raise ValueError(f"Expected ({self.num_envs}, 30) setup actions")
        c = self.motion
        before = c.phase.clone()
        switch = (before == SETUP) & (action[:, 29] >= 0.5)
        c.phase[switch] = KICK
        c.elapsed[switch] = 0
        c.time_steps[switch] = 0
        c.update_relative_body_poses()
        if switch.any():
            flags = self._motion_motion_resampled
            flags[switch] = True
            c.kick_contact_tracker.begin_step(c)
            c.score_goal_success[switch] = 0
        joint_action = action[:, :29].clone()
        _, reached = self.approach_command()
        # Cache hits entered SETUP during reset and are absent from this velocity
        # batch; only fresh starts pay the approach simulation cost.
        velocity_ids = (c.phase == VELOCITY).nonzero().flatten()
        if velocity_ids.numel():
            velocity_obs = cast(torch.Tensor, self.obs_buf["velocity"])
            joint_action[velocity_ids] = self.velocity(velocity_obs[velocity_ids])
        kick_ids = (c.phase == KICK).nonzero().flatten()
        if kick_ids.numel():
            joint_action[kick_ids] = self.kick(
                cast(torch.Tensor, self.obs_buf["actor"])[kick_ids],
                c.time_steps[kick_ids],
            )
        c.elapsed += self.step_dt
        # The base reward manager scores this physics step for the kick task.
        obs, kick_reward, terminated, truncated, extras = super().step(
            self.safe_actions(joint_action)
        )
        prepare_terms = prepare_reward_terms(self, self.options.prepare_reward)
        prepare = torch.stack(list(prepare_terms.values())).sum(0)
        # Switching executes kick frame zero now; keep its reward in the kick sum.
        kick_mask = c.phase == KICK
        self.kick_returns[kick_mask] += kick_reward[kick_mask]
        complete = kick_mask & (
            c.elapsed >= c.motion_length * self.step_dt + self.options.kick_tail
        )
        approach_timeout = (c.phase == VELOCITY) & (
            c.elapsed >= self.options.approach_timeout
        )
        setup_timeout = (c.phase == SETUP) & (c.elapsed >= self.options.setup_timeout)
        failure = terminated | approach_timeout | setup_timeout
        done = failure | complete | truncated
        # SetupEnv returns preparation reward and failure penalty. The wrapper
        # adds the weighted kick reward before passing the step to PPO.
        reward = torch.where((before == SETUP) & ~switch, prepare, 0.0)
        reward += torch.where(failure, -self.options.failure_penalty, 0.0)
        self.episode_scores += reward + self.options.kick_return_weight * torch.where(
            kick_mask, kick_reward, 0.0
        )
        preparation_mask = (before == SETUP) & ~switch
        reward_terms = {
            f"setup/{name}": torch.where(preparation_mask, value, 0.0)
            for name, value in prepare_terms.items()
        }
        reward_terms.update(
            {
                f"kick/{name}": torch.where(kick_mask, value, 0.0)
                for name, value in self.reward_manager.get_step_rewards().items()
            }
        )
        reward_terms["failure_penalty"] = torch.where(
            failure, -self.options.failure_penalty, 0.0
        )
        # Capture terminal signals before reset mutates command and reward buffers.
        extras["setup"] = {
            "phase": before,
            "reward_terms": reward_terms,
            "metrics": {name: value.clone() for name, value in c.metrics.items()},
            "approach_timeout": approach_timeout.clone(),
            "setup_timeout": setup_timeout.clone(),
            "fallen": terminated.clone(),
            "switch": switch,
            "done": done.clone(),
            "failure": failure.clone(),
            # Snapshot before automatic reset clears the episode's origin/score.
            "from_cache": self.episode_from_cache.clone(),
            "episode_return": self.episode_scores.clone(),
            # Episode total is for logging; only the step reward enters PPO.
            "kick_return": self.kick_returns.clone(),
            "kick_step_reward": torch.where(kick_mask, kick_reward, 0.0).clone(),
            "contact": c.kick_contact_tracker.get_contact_awarded().clone(),
            "goal_success": c.score_goal_success.clone(),
        }
        c.time_steps[kick_mask] = torch.minimum(
            c.time_steps[kick_mask] + 1, c.motion_length[kick_mask] - 1
        )
        enter = (before == VELOCITY) & reached & ~done
        c.phase[enter] = SETUP
        c.elapsed[enter] = 0
        setup_start_ids = enter.nonzero().flatten()
        # Save the state reached by real VELOCITY walking for a later episode reset.
        # This live transition only changes the phase; it does not restore cache.
        slots = self.setup_start_state_cache.add(
            setup_start_ids, self.setup_start_state()
        )
        self.current_setup_slots[setup_start_ids] = slots
        self.online_handoffs += len(setup_start_ids)
        ids = done.nonzero().flatten()
        if ids.numel():
            # Attribute the final episode result to the setup state used by
            # this slot, whether reached online or restored from cache.
            self.setup_start_state_cache.record_outcomes(
                ids,
                self.current_setup_slots[ids],
                self.episode_scores[ids],
                failure[ids],
            )
            self.kick_returns[ids] = 0
            # Completed episodes may reuse a saved setup start here. Sampling
            # at reset avoids replacing the physics of an ongoing rollout.
            self.reset(env_ids=ids)
        c.update_relative_body_poses()
        # These two groups have no delay/history. Refresh after changing phase
        # and reference frame; compute(False) would return the pre-change cache.
        for group in ("actor", "setup"):
            self.obs_buf[group] = self.observation_manager.compute_group(group)
        return self.obs_buf, reward, done, torch.zeros_like(done), extras
