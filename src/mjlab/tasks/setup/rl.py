"""RSL-RL adapters for the hybrid G1 setup policy."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import Distribution
from tensordict import TensorDict
from torch import nn
from torch.distributions import Bernoulli, Normal, kl_divergence

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.setup.buffers import CacheMode, SetupStartStateCache
from mjlab.tasks.setup.command import KICK, SETUP, VELOCITY
from mjlab.tasks.setup.env import SetupEnv


class _DeterministicSetupOutput(nn.Module):
    def forward(self, output: torch.Tensor) -> torch.Tensor:
        switch = (output[..., 29:30].sigmoid() >= 0.5).to(output.dtype)
        return torch.cat((output[..., :29], switch), dim=-1)


class SetupDistribution(Distribution):
    """Independent Gaussian joint targets and a Bernoulli kick switch."""

    def __init__(
        self, output_dim: int, init_std: float = 1.0, std_type: str = "scalar"
    ):
        if output_dim != 30:
            raise ValueError("Setup policy requires 29 joints and one switch")
        if std_type != "scalar" or init_std <= 0:
            raise ValueError("Setup policy requires positive scalar standard deviation")
        super().__init__(output_dim)
        self.log_std = nn.Parameter(torch.full((29,), float(init_std)).log())
        self.joints: Normal | None = None
        self.switch: Bernoulli | None = None

    @property
    def input_dim(self) -> int:
        return 30

    def update(self, mlp_output: torch.Tensor) -> None:
        self.joints = Normal(mlp_output[..., :29], self.log_std.clamp(-5, 2).exp())
        self.switch = Bernoulli(logits=mlp_output[..., 29])

    def sample(self) -> torch.Tensor:
        assert self.joints is not None and self.switch is not None
        return torch.cat((self.joints.sample(), self.switch.sample()[..., None]), -1)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return _DeterministicSetupOutput()(mlp_output)

    def as_deterministic_output_module(self) -> nn.Module:
        return _DeterministicSetupOutput()

    @property
    def mean(self) -> torch.Tensor:
        assert self.joints is not None and self.switch is not None
        probs = cast(torch.Tensor, self.switch.probs)
        return torch.cat((self.joints.mean, probs[..., None]), -1)

    @property
    def std(self) -> torch.Tensor:
        assert self.joints is not None and self.switch is not None
        probs = cast(torch.Tensor, self.switch.probs)
        switch_std = (probs * (1 - probs)).sqrt()
        return torch.cat((self.joints.stddev, switch_std[..., None]), -1)

    @property
    def entropy(self) -> torch.Tensor:
        assert self.joints is not None and self.switch is not None
        return self.joints.entropy().sum(-1) + self.switch.entropy()

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        assert self.joints is not None and self.switch is not None
        return (
            self.joints.mean,
            self.joints.stddev,
            cast(torch.Tensor, self.switch.logits),
        )

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        assert self.joints is not None and self.switch is not None
        return self.joints.log_prob(outputs[..., :29]).sum(-1) + self.switch.log_prob(
            outputs[..., 29]
        )

    def kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        old_mean, old_std, old_logits = old_params
        new_mean, new_std, new_logits = new_params
        return kl_divergence(Normal(old_mean, old_std), Normal(new_mean, new_std)).sum(
            -1
        ) + kl_divergence(Bernoulli(logits=old_logits), Bernoulli(logits=new_logits))

    def init_mlp_weights(self, mlp: nn.Module) -> None:
        assert isinstance(mlp, nn.Sequential)
        last = mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.normal_(last.weight, std=0.01)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[29] = -3.0


class SetupActorModel(MLPModel):
    """Exclude ignored velocity/kick actions from PPO's policy loss."""

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state=None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        self.setup_mask = obs["setup_active"].squeeze(-1)
        return super().forward(obs, masks, hidden_state, stochastic_output)

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return super().get_output_log_prob(outputs) * self.setup_mask

    @property
    def output_entropy(self) -> torch.Tensor:
        return super().output_entropy * self.setup_mask


class SetupVecEnvWrapper(RslRlVecEnvWrapper):
    """Expose setup phases and weighted kick rewards to RSL-RL PPO."""

    env: SetupEnv

    def __init__(
        self,
        env: SetupEnv,
        cache_capacity: int = 8,
        cache_mode: CacheMode = "adaptive",
        rollout_steps: int = 256,
    ):
        env.setup_start_state_cache = SetupStartStateCache(
            env.num_envs, cache_capacity, env.device, mode=cache_mode
        )
        if rollout_steps < 1:
            raise ValueError("rollout_steps must be positive")
        env.cache_rollout_steps = rollout_steps
        super().__init__(env)
        self.num_actions = 30
        self.on_step: Callable[[], None] | None = None
        self._rollout_started = 0.0
        self._last_progress = 0.0
        self._rollout_completed = torch.zeros((), device=env.device)

    def _print_rollout_progress(self, done: torch.Tensor) -> None:
        steps = self.env.common_step_counter
        rollout_step = (steps - 1) % self.env.cache_rollout_steps + 1
        now = time.perf_counter()
        self._rollout_completed += done.sum()
        if (
            rollout_step != 1
            and rollout_step != self.env.cache_rollout_steps
            and now - self._last_progress < 5
        ):
            return
        phases = self.env.motion.phase
        counts = {
            "velocity": int((phases == VELOCITY).sum().item()),
            "SETUP": int((phases == SETUP).sum().item()),
            "KICK": int((phases == KICK).sum().item()),
        }
        iteration = (steps - 1) // self.env.cache_rollout_steps + 1
        print(
            f"[setup] iteration={iteration} step={rollout_step}/"
            f"{self.env.cache_rollout_steps} "
            f"sim_time={rollout_step * self.env.step_dt:.2f}s "
            f"wall_time={now - self._rollout_started:.1f}s "
            f"completed={int(self._rollout_completed.item())} active={counts}",
            flush=True,
        )
        self._last_progress = now

    def observations_from(self, obs: dict) -> TensorDict:
        return TensorDict(
            {
                "setup": obs["setup"].clone(),
                "setup_active": (self.env.motion.phase == SETUP).float()[:, None],
            },
            batch_size=[self.num_envs],
        )

    def get_observations(self) -> TensorDict:
        return self.observations_from(self.env.get_observations())

    def reset(self) -> tuple[TensorDict, dict]:
        obs, extras = self.env.reset()
        return self.observations_from(obs), extras

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if self.env.common_step_counter % self.env.cache_rollout_steps == 0:
            self._rollout_started = time.perf_counter()
            self._last_progress = 0.0
            self._rollout_completed.zero_()
        obs, rewards, terminated, truncated, extras = self.env.step(actions)
        info = extras["setup"]
        # Add this step's kick reward once; kick_return is only an episode metric.
        rewards = (
            rewards + self.env.options.kick_return_weight * info["kick_step_reward"]
        )
        done = info["done"]
        # Keep per-event vectors for unbiased rollout averages; never repeat a
        # previous handoff's values on steps where that event did not occur.
        log = {
            key: value
            for key, value in extras.get("log", {}).items()
            if not key.startswith("Handoff/")
        }
        for handoff, mask in info["handoff_masks"].items():
            if mask.any():
                for name, value in info["handoff_metrics"].items():
                    log[f"Handoff/{handoff}/{name}"] = value[mask].clone()
        if done.any():
            log["Handoff/episode_goal_success_rate"] = (
                info["goal_success"][done].float().clone()
            )
        extras["log"] = log
        if done.any():
            extras.setdefault("log", {}).update(
                {
                    f"Metrics/{name}": info[name][done].float().mean()
                    for name in ("kick_return", "contact", "goal_success", "failure")
                }
            )
            # Pass one value per completed episode to the upstream logger.
            # It concatenates these vectors across the rollout, so each episode
            # has equal weight even when completion counts differ between steps.
            log = dict(extras["log"])
            for group, from_cache in (("cached_setup", True), ("approach", False)):
                selected = done & (info["from_cache"] == from_cache)
                if selected.any():
                    for name in (
                        "episode_return",
                        "kick_return",
                        "contact",
                        "goal_success",
                        "failure",
                    ):
                        log[f"Metrics/{group}/{name}"] = info[name][selected].float()
            extras["log"] = log
        self._print_rollout_progress(done)
        if self.on_step is not None:
            self.on_step()
        return (
            self.observations_from(obs),
            rewards,
            (terminated | truncated).long(),
            extras,
        )


class SetupOnPolicyRunner(MjlabOnPolicyRunner):
    """Use the upstream rollout and PPO loop for setup training."""

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        self.export_policy_to_onnx(str(Path(path).parent), "setup.onnx")
