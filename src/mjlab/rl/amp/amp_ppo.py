# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adversarial Motion Priors combined with the current RSL-RL PPO interface."""

from __future__ import annotations

from itertools import chain
from typing import Any, Protocol, cast

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict


class AMPData(Protocol):
    def feed_forward_generator(self, num_batches: int, batch_size: int): ...


class AMPNormalizer(Protocol):
    def normalize_torch(self, states: torch.Tensor, device: str) -> torch.Tensor: ...

    def update(self, states) -> None: ...


class _AMPReplayBuffer:
    def __init__(self, observation_dim: int, capacity: int, device: str) -> None:
        if capacity <= 0:
            raise ValueError("amp_replay_buffer_size must be positive")
        self.states = torch.empty(capacity, observation_dim, device=device)
        self.next_states = torch.empty_like(self.states)
        self.capacity = capacity
        self.size = 0
        self.cursor = 0

    def insert(self, states: torch.Tensor, next_states: torch.Tensor) -> None:
        if states.shape != next_states.shape or states.shape[1] != self.states.shape[1]:
            raise ValueError(
                "AMP observations must have matching [num_envs, observation_dim] shapes"
            )
        count = min(states.shape[0], self.capacity)
        indices = (
            torch.arange(count, device=self.states.device) + self.cursor
        ) % self.capacity
        self.states[indices] = states[-count:]
        self.next_states[indices] = next_states[-count:]
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.randint(self.size, (batch_size,), device=self.states.device)
        return self.states[indices], self.next_states[indices]


class AMPPPO(PPO):
    """PPO with a discriminator trained on policy and expert AMP transitions.

    The environment must expose the AMP state in ``obs[amp_obs_key]``. Expert data
    must provide ``feed_forward_generator(num_batches, batch_size)``. The caller
    remains responsible for adding discriminator rewards to environment rewards.
    """

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        discriminator: Any,
        amp_data: AMPData,
        amp_normalizer: AMPNormalizer | None = None,
        amp_replay_buffer_size: int = 100000,
        amp_obs_key: str = "amp",
        amp_loss_coef: float = 1.0,
        amp_grad_penalty_coef: float = 10.0,
        min_std: float | list[float] | None = None,
        **ppo_kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **ppo_kwargs)
        if amp_obs_key not in storage.observations:
            raise KeyError(
                f"AMP observation key {amp_obs_key!r} is absent from storage"
            )
        self.amp_obs_key = amp_obs_key
        self.discriminator = discriminator.to(self.device)
        self.amp_data = amp_data
        self.amp_normalizer = amp_normalizer
        self.amp_loss_coef = amp_loss_coef
        self.amp_grad_penalty_coef = amp_grad_penalty_coef
        self.min_std = min_std
        observation_dim = storage.observations[amp_obs_key].shape[-1]
        if (
            getattr(discriminator, "input_dim", observation_dim * 2)
            != observation_dim * 2
        ):
            raise ValueError(
                "Discriminator input_dim must be twice the AMP observation dimension"
            )
        self.amp_storage = _AMPReplayBuffer(
            observation_dim, amp_replay_buffer_size, self.device
        )
        self.optimizer.add_param_group(
            {
                "params": self.discriminator.trunk.parameters(),
                "weight_decay": 1e-3,
                "name": "amp_trunk",
            }
        )
        self.optimizer.add_param_group(
            {
                "params": self.discriminator.amp_linear.parameters(),
                "weight_decay": 1e-1,
                "name": "amp_head",
            }
        )

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, torch.Tensor],
    ) -> None:
        if self.transition.observations is None:
            raise RuntimeError("act() must be called before process_env_step()")
        previous = cast(torch.Tensor, self.transition.observations[self.amp_obs_key])
        current = cast(torch.Tensor, obs[self.amp_obs_key])
        valid = ~dones.bool().reshape(-1)
        if valid.any():
            self.amp_storage.insert(previous[valid], current[valid])
        amp_rewards, _ = self.discriminator.predict_amp_reward(
            previous, current, rewards, normalizer=self.amp_normalizer
        )
        # The returned observation belongs to a new episode for environments
        # that reset on step(). Preserve their task reward instead.
        combined_rewards = torch.where(valid, amp_rewards, rewards.reshape(-1))
        super().process_env_step(obs, combined_rewards, dones, extras)

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> AMPPPO:
        """Build expert data and the discriminator before PPO creates the models."""
        from mjlab.rl.amp import AMPDiscriminator, AMPLoader, AMPNormalizer

        amp_cfg = cfg["amp"]
        amp_key = amp_cfg.get("obs_key", "amp")
        if amp_key not in obs:
            raise KeyError(f"Missing AMP observation group {amp_key!r}")
        loader = AMPLoader(
            motion_file=amp_cfg["motion_file"],
            body_names=amp_cfg["body_names"],
            anchor_name=amp_cfg["anchor_name"],
            all_body_names=env.unwrapped.scene["robot"].body_names,
            device=device,
            step_dt=env.unwrapped.step_dt,
        )
        if loader.observation_dim != obs[amp_key].shape[-1]:
            raise ValueError(
                f"Expert AMP dimension {loader.observation_dim} differs from "
                f"environment AMP dimension {obs[amp_key].shape[-1]}"
            )
        discriminator = AMPDiscriminator(
            input_dim=loader.observation_dim * 2,
            hidden_dims=tuple(amp_cfg.get("hidden_dims", (1024, 512, 256))),
            reward_coef=amp_cfg.get("reward_coef", 0.1),
            task_reward_lerp=amp_cfg.get("task_reward_lerp", 0.75),
        ).to(device)
        # PPO resolves and enriches this dictionary in place (the runner's
        # logger reads the resolved ``rnd_cfg`` afterward), so keep the same
        # config object instead of constructing a detached copy.
        cfg["algorithm"].update(
            discriminator=discriminator,
            amp_data=loader,
            amp_normalizer=AMPNormalizer(loader.observation_dim),
            amp_obs_key=amp_key,
            amp_replay_buffer_size=amp_cfg.get("replay_buffer_size", 100000),
        )
        return cast(AMPPPO, PPO.construct_algorithm(obs, env, cfg, device))

    def update(self) -> dict[str, float]:
        losses = dict.fromkeys(
            (
                "value",
                "surrogate",
                "entropy",
                "amp",
                "amp_grad_pen",
                "amp_policy_pred",
                "amp_expert_pred",
            ),
            0.0,
        )
        if self.rnd:
            losses["rnd"] = 0.0
        if self.symmetry:
            losses["symmetry"] = 0.0
        recurrent = self.actor.is_recurrent or self.critic.is_recurrent
        generator = (
            self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
            if recurrent
            else self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        )
        batch_size = (
            self.storage.num_envs
            * self.storage.num_transitions_per_env
            // self.num_mini_batches
        )
        expert_generator = self.amp_data.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches, batch_size
        )
        updates = 0
        for batch, (expert_state, expert_next_state) in zip(
            generator, expert_generator, strict=True
        ):
            original_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (
                        batch.advantages.std() + 1e-8
                    )
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_size)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[1],
            )
            distribution_params = tuple(
                p[:original_size] for p in self.actor.output_distribution_params
            )
            entropy = self.actor.output_entropy[:original_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(
                        batch.old_distribution_params, distribution_params
                    )
                    kl_mean = kl.mean()
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0 < kl_mean < self.desired_kl / 2:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr, src=0)
                        self.learning_rate = lr.item()
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate

            ratio = torch.exp(log_prob - batch.old_actions_log_prob.squeeze())
            surrogate = -batch.advantages.squeeze() * ratio
            clipped = -batch.advantages.squeeze() * ratio.clamp(
                1 - self.clip_param, 1 + self.clip_param
            )
            surrogate_loss = torch.maximum(surrogate, clipped).mean()
            if self.use_clipped_value_loss:
                clipped_values = batch.values + (values - batch.values).clamp(
                    -self.clip_param, self.clip_param
                )
                value_loss = torch.maximum(
                    (values - batch.returns).square(),
                    (clipped_values - batch.returns).square(),
                ).mean()
            else:
                value_loss = (values - batch.returns).square().mean()
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
            )

            rnd_loss = (
                self.rnd.compute_loss(batch.observations[:original_size])
                if self.rnd
                else None
            )
            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(
                    self.actor, batch, original_size
                )
                if self.symmetry.use_mirror_loss:
                    loss += self.symmetry.mirror_loss_coeff * symmetry_loss

            policy_state, policy_next_state = self.amp_storage.sample(batch_size)
            expert_state = expert_state.to(self.device)
            expert_next_state = expert_next_state.to(self.device)
            if self.amp_normalizer is not None:
                with torch.no_grad():
                    normalized = [
                        self.amp_normalizer.normalize_torch(state, self.device)
                        for state in (
                            policy_state,
                            policy_next_state,
                            expert_state,
                            expert_next_state,
                        )
                    ]
                policy_input = torch.cat(normalized[:2], dim=-1)
                expert_input = torch.cat(normalized[2:], dim=-1)
            else:
                policy_input = torch.cat((policy_state, policy_next_state), dim=-1)
                expert_input = torch.cat((expert_state, expert_next_state), dim=-1)
            policy_pred = self.discriminator(policy_input)
            expert_pred = self.discriminator(expert_input)
            amp_loss = 0.5 * (
                (expert_pred - 1).square().mean() + (policy_pred + 1).square().mean()
            )
            grad_pen = self.discriminator.compute_grad_pen(
                expert_input[:, : expert_state.shape[-1]].detach(),
                expert_input[:, expert_state.shape[-1] :].detach(),
                lambda_=self.amp_grad_penalty_coef,
            )
            loss += self.amp_loss_coef * (amp_loss + grad_pen)

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()
            if self.min_std is not None:
                distribution = self._raw_actor.distribution
                if distribution is not None:
                    with torch.no_grad():
                        if hasattr(distribution, "std_param"):
                            floor = torch.as_tensor(self.min_std, device=self.device)
                            cast(torch.Tensor, distribution.std_param).clamp_(min=floor)
                        elif hasattr(distribution, "log_std_param"):
                            floor = torch.as_tensor(self.min_std, device=self.device)
                            cast(torch.Tensor, distribution.log_std_param).clamp_(
                                min=floor.clamp_min(1e-6).log()
                            )
            if self.amp_normalizer is not None:
                self.amp_normalizer.update(policy_state.cpu().numpy())
                self.amp_normalizer.update(expert_state.cpu().numpy())

            updates += 1
            for key, value in (
                ("value", value_loss),
                ("surrogate", surrogate_loss),
                ("entropy", entropy.mean()),
                ("amp", amp_loss),
                ("amp_grad_pen", grad_pen),
                ("amp_policy_pred", policy_pred.mean()),
                ("amp_expert_pred", expert_pred.mean()),
            ):
                losses[key] += value.item()
            if self.rnd:
                losses["rnd"] += rnd_loss.item()
            if self.symmetry:
                losses["symmetry"] += symmetry_loss.item()

        self.storage.clear()
        if updates == 0:
            raise RuntimeError("No AMP/PPO mini-batches were produced")
        return {key: value / updates for key, value in losses.items()}

    def train_mode(self) -> None:
        super().train_mode()
        self.discriminator.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.discriminator.eval()

    def save(self) -> dict:
        result = super().save()
        result["discriminator_state_dict"] = self.discriminator.state_dict()
        result["amp_normalizer"] = self.amp_normalizer
        return result

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resumed = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("discriminator", True):
            if "discriminator_state_dict" in loaded_dict:
                self.discriminator.load_state_dict(
                    loaded_dict["discriminator_state_dict"], strict=strict
                )
            if "amp_normalizer" in loaded_dict:
                self.amp_normalizer = loaded_dict["amp_normalizer"]
        return resumed

    def broadcast_parameters(self) -> None:
        super().broadcast_parameters()
        state = [self.discriminator.state_dict()]
        torch.distributed.broadcast_object_list(state, src=0)
        self.discriminator.load_state_dict(state[0])

    def reduce_parameters(self) -> None:
        parameters = chain(
            self.actor.parameters(),
            self.critic.parameters(),
            self.discriminator.parameters(),
        )
        if self.rnd:
            parameters = chain(parameters, self.rnd.parameters())
        parameters = list(parameters)
        gradients = [
            param.grad.reshape(-1) for param in parameters if param.grad is not None
        ]
        if not gradients:
            return
        flat = torch.cat(gradients)
        torch.distributed.all_reduce(flat)
        flat /= self.gpu_world_size
        offset = 0
        for param in parameters:
            if param.grad is not None:
                param.grad.copy_(
                    flat[offset : offset + param.numel()].view_as(param.grad)
                )
                offset += param.numel()
