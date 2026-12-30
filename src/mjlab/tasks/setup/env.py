"""Continuous physics across VELOCITY, setup and frozen kick execution."""

from dataclasses import dataclass, field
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
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_error_magnitude


@dataclass
class SetupOptions:
    velocity_policy: str = str(REPO_ROOT / "pt_file/unitree_g1_velocity_wbc.onnx")
    kick_policy: str = str(REPO_ROOT / "pt_file/soccer_stage_2.onnx")
    approach_timeout: float = 30.0
    setup_timeout: float = 4.0
    kick_tail: float = 1.0
    position_tolerance: float = 0.10
    heading_tolerance: float = 0.15
    kick_return_weight: float = 1.0
    failure_penalty: float = 5.0
    contact_offset: float = 0.0
    translation_weight: float = 1.0
    rotation_weight: float = 1.0
    prepare_reward: PrepareRewardCfg = field(default_factory=PrepareRewardCfg)


@dataclass
class StepScore:
    reward: torch.Tensor
    done: torch.Tensor
    failure: torch.Tensor
    approach_timeout: torch.Tensor
    setup_timeout: torch.Tensor
    kick_mask: torch.Tensor
    kick_reward: torch.Tensor
    reward_terms: dict[str, torch.Tensor]


class SetupEnv(ManagerBasedRlEnv):
    """Accept 30 setup actions; route actual joint commands by episode stage."""

    _motion_motion_resampled: torch.Tensor
    walk_kick_previous_state: dict[str, torch.Tensor]
    walk_kick_smooth_mask: torch.Tensor
    setup_target_delta_normalized: torch.Tensor
    kick_handoff_errors: dict[str, torch.Tensor]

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
        print(f"walk policy is: {self.options.velocity_policy}")
        self.velocity = FrozenPolicy(self.options.velocity_policy, 99, device)
        self.kick = FrozenPolicy(self.options.kick_policy, 170, device)
        for duration in (self.options.approach_timeout, self.options.setup_timeout):
            if duration <= 0:
                raise ValueError("Phase timeouts must be positive")
        if self.options.position_tolerance <= 0:
            raise ValueError("Position tolerance must be positive")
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
        position_reached = distance < self.options.position_tolerance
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
                (5 * angle).clamp(-0.5, 0.5),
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

    def _prepare_step(self, action: torch.Tensor, before: torch.Tensor):
        """Snapshot pre-physics state and score the setup-to-kick handoff."""
        c = self.motion
        robot = self.scene["robot"]
        pelvis_id = robot.body_names.index("pelvis")
        # Snapshot the live state on every step, rather than carrying history
        # across episode resets or cached starts. The first setup step therefore
        # compares against the last state produced by the walking policy.
        self.walk_kick_previous_state = {
            "joint_pos": robot.data.joint_pos.clone(),
            "joint_vel": robot.data.joint_vel.clone(),
            "pelvis_pos": robot.data.body_link_pos_w[:, pelvis_id].clone(),
            "pelvis_vel": robot.data.body_link_lin_vel_w[:, pelvis_id].clone(),
        }
        self.walk_kick_smooth_mask = before == SETUP
        first_setup = (before == SETUP) & (c.elapsed == 0)
        switch = (before == SETUP) & (action[:, 29] >= 0.5)
        # Capture frame-zero reference errors BEFORE physics and reference frame
        # advancement. Matching the reference velocities allows a moving handoff.
        ref_pelvis = c.cfg.body_names.index("pelvis")
        self.kick_handoff_errors = {
            "joint_pos": (robot.data.joint_pos - c.joint_pos).square().mean(-1),
            "joint_vel": (robot.data.joint_vel - c.joint_vel).square().mean(-1),
            "pelvis_height": (
                robot.data.body_link_pos_w[:, pelvis_id, 2]
                - c.body_pos_w[:, ref_pelvis, 2]
            ).square(),
            "pelvis_orientation": quat_error_magnitude(
                robot.data.body_link_quat_w[:, pelvis_id],
                c.body_quat_w[:, ref_pelvis],
            ).square(),
            "pelvis_lin_vel": (
                robot.data.body_link_lin_vel_w[:, pelvis_id]
                - c.body_lin_vel_w[:, ref_pelvis]
            )
            .square()
            .sum(-1),
            "pelvis_ang_vel": (
                robot.data.body_link_ang_vel_w[:, pelvis_id]
                - c.body_ang_vel_w[:, ref_pelvis]
            )
            .square()
            .sum(-1),
        }
        self.kick_handoff_errors = {
            name: torch.where(switch, value, 0.0)
            for name, value in self.kick_handoff_errors.items()
        }
        return switch, first_setup, pelvis_id

    def _execute_phase_actions(self, action: torch.Tensor, switch: torch.Tensor):
        """按环境所处阶段选择本帧关节动作，准备动作连续性数据。

        action 是待训练 SETUP 策略的输出，形状为 (num_envs, 30)：
        前 29 维是归一化关节目标，第 30 维是切换到 KICK 的信号。
        switch 已由 _prepare_step 根据 SETUP 阶段和切换信号计算。
        每个并行环境独立选择动作，三个阶段可以同时存在于同一批环境中。

        本函数选择并限制动作，不推进物理仿真，也不计算最终奖励。
        调用方 step 随后通过 super().step(executed_action) 推进一帧物理，
        再调用 _score_step 处理该帧的准备奖励、平滑惩罚和踢球奖励。
        """
        c = self.motion
        # 先完成 SETUP -> KICK 切换，使这些环境在本帧执行踢球第 0 帧。
        # 切换当帧不再执行传入的 SETUP 关节动作。
        c.phase[switch] = KICK
        c.elapsed[switch] = 0
        c.time_steps[switch] = 0
        c.update_relative_body_poses()
        if switch.any():
            flags = self._motion_motion_resampled
            flags[switch] = True
            c.kick_contact_tracker.begin_step(c)
            c.score_goal_success[switch] = 0
        # 先将 SETUP 策略的关节输出放入候选动作缓冲区，此时还没有执行。
        # 下面只覆盖 VELOCITY 和 KICK 对应的行；SETUP 对应的行保留原值，
        # 所以不需要单独的 SETUP 分支，它的动作并没有被遗漏。
        joint_action = action[:, :29].clone()
        # 更新接近目标的 PI 控制器积分，返回本帧速度指令和到位标记。
        # reached 用于物理步结束后的 VELOCITY -> SETUP 切换；
        # 满足到位条件的环境本帧仍走行走策略，但速度指令为零。
        velocity_command, reached = self.approach_command()
        # Cache hits entered SETUP during reset and are absent from this velocity
        # batch; only fresh starts pay the approach simulation cost.
        velocity_ids = (c.phase == VELOCITY).nonzero().flatten()
        if velocity_ids.numel():
            # obs_buf 是上次观测计算保存的张量，读取它不会重新计算 PI 指令。
            # 复制当前行走环境的观测，保留机器人状态，只更新其中的 command。
            velocity_obs = cast(torch.Tensor, self.obs_buf["velocity"])[
                velocity_ids
            ].clone()
            # setup_env_cfg 将速度 command 放在观测最后三维：[vx, vy, wz]。
            # 显式写入本步 PI 结果，保证最新积分和到位零速度立即进入策略。
            # 该速度指令不写入 motion.command；后者是踢球参考关节状态。
            velocity_obs[:, -velocity_command.shape[-1] :] = velocity_command[
                velocity_ids
            ]
            # 行走策略把速度目标转成 29 维关节动作，覆盖该阶段的候选动作。
            joint_action[velocity_ids] = self.velocity(velocity_obs)
        kick_ids = (c.phase == KICK).nonzero().flatten()
        if kick_ids.numel():
            # 冻结踢球策略根据参考帧生成关节动作，忽略传入的 SETUP 输出。
            joint_action[kick_ids] = self.kick(
                cast(torch.Tensor, self.obs_buf["actor"])[kick_ids],
                c.time_steps[kick_ids],
            )
        c.elapsed += self.step_dt
        # 将选好的动作限制到关节允许的目标范围；仍未执行物理仿真。
        executed_action = self.safe_actions(joint_action)
        # 此时 action_manager.action 仍是上一帧实际下发的归一化关节动作。
        # 从缓存开始 SETUP 时，这份动作历史也会恢复，避免拿重置值作比较。
        # 本帧安全动作减去上一帧动作，得到目标变化，用于关节目标连续性惩罚；
        # 这衡量的是下发目标的跳变，不是机器人实际关节位置的变化。
        self.setup_target_delta_normalized = (
            executed_action - self.action_manager.action
        )
        joint_term = cast(
            JointPositionAction, self.action_manager.get_term("joint_pos")
        )
        # 乘以关节动作缩放，将归一化差值转成目标角度差（rad），用于日志。
        # 目标转换中的共同偏置在相减时抵消，因此无需再加 default_joint_pos。
        target_delta = self.setup_target_delta_normalized * joint_term.scale
        # 到位标记用于阶段切换；角度差用于日志；安全动作交给调用方执行仿真。
        return reached, target_delta, executed_action

    def _score_step(
        self,
        before: torch.Tensor,
        switch: torch.Tensor,
        kick_reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> StepScore:
        """Separate setup terms from the frozen kick reward after physics."""
        c = self.motion
        step_rewards = self.reward_manager.get_step_rewards()
        setup_rewards = {
            name: step_rewards.pop(name, torch.zeros_like(kick_reward))
            for name in (
                "walk_kick_smooth",
                "joint_target_continuity",
                "kick_handoff_matching",
            )
        }
        smooth_reward = torch.stack(list(setup_rewards.values())).sum(0)
        # Route smoothness directly to PPO even during SETUP and on the switch
        # step. Keep it out of the frozen kick return and its separate weight.
        kick_reward = kick_reward - smooth_reward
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
        reward += smooth_reward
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
                for name, value in step_rewards.items()
            }
        )
        reward_terms.update({f"setup/{k}": v for k, v in setup_rewards.items()})
        reward_terms["failure_penalty"] = torch.where(
            failure, -self.options.failure_penalty, 0.0
        )
        return StepScore(
            reward,
            done,
            failure,
            approach_timeout,
            setup_timeout,
            kick_mask,
            kick_reward,
            reward_terms,
        )

    def _record_step(
        self,
        extras: dict,
        score: StepScore,
        before: torch.Tensor,
        switch: torch.Tensor,
        first_setup: torch.Tensor,
        target_delta: torch.Tensor,
        pelvis_id: int,
        terminated: torch.Tensor,
    ) -> None:
        """Capture metrics before episode resets clear their source state."""
        c = self.motion
        robot = self.scene["robot"]
        done = score.done
        failure = score.failure
        approach_timeout = score.approach_timeout
        setup_timeout = score.setup_timeout
        kick_mask = score.kick_mask
        kick_reward = score.kick_reward
        reward_terms = score.reward_terms
        # Capture terminal signals before reset mutates command and reward buffers.
        extras["setup"] = {
            "handoff_masks": {
                "walk_to_setup": first_setup & ~self.episode_from_cache,
                "cached_setup_start": first_setup & self.episode_from_cache,
                "setup_to_kick": switch,
            },
            "handoff_metrics": {
                "target_jump_rms_rad": target_delta.square().mean(-1).sqrt(),
                "joint_acc_rms_rad_s2": (
                    (robot.data.joint_vel - self.walk_kick_previous_state["joint_vel"])
                    / self.step_dt
                )
                .square()
                .mean(-1)
                .sqrt(),
                "pelvis_acc_norm_m_s2": (
                    (
                        robot.data.body_link_lin_vel_w[:, pelvis_id]
                        - self.walk_kick_previous_state["pelvis_vel"]
                    )
                    / self.step_dt
                ).norm(dim=-1),
            },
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

    def _finish_step(
        self,
        before: torch.Tensor,
        reached: torch.Tensor,
        score: StepScore,
    ) -> None:
        """Advance the reference, cache new setup states, and reset done slots."""
        c = self.motion
        kick_mask = score.kick_mask
        done = score.done
        failure = score.failure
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

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        if action.shape != (self.num_envs, 30):
            raise ValueError(f"Expected ({self.num_envs}, 30) setup actions")
        before = self.motion.phase.clone()
        switch, first_setup, pelvis_id = self._prepare_step(action, before)
        reached, target_delta, executed_action = self._execute_phase_actions(
            action, switch
        )
        # One physics step for all slots. A switch starts kick frame zero here.
        _, kick_reward, terminated, truncated, extras = super().step(executed_action)
        score = self._score_step(before, switch, kick_reward, terminated, truncated)
        self._record_step(
            extras,
            score,
            before,
            switch,
            first_setup,
            target_delta,
            pelvis_id,
            terminated,
        )
        self._finish_step(before, reached, score)
        return (
            self.obs_buf,
            score.reward,
            score.done,
            torch.zeros_like(score.done),
            extras,
        )
