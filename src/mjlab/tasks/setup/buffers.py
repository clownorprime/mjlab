"""Cache setup starting states reached by the frozen velocity policy."""

from typing import Literal

import torch

CacheMode = Literal["uniform", "adaptive"]


class SetupStartStateCache:
    """Per-environment setup starts from velocity, preserving randomized physics."""

    def __init__(
        self, num_envs: int, capacity: int, device: str, mode: CacheMode = "adaptive"
    ):
        if capacity < 0:
            raise ValueError("Cache capacity must be nonnegative")
        if mode not in ("uniform", "adaptive"):
            raise ValueError(f"Unknown setup state cache mode: {mode}")
        self.capacity = capacity
        self.mode = mode
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.cursor = torch.zeros_like(self.count)
        self.storage: dict[str, torch.Tensor] = {}
        self.outcome_count = torch.zeros(capacity, num_envs, device=device)
        self.failure_count = torch.zeros_like(self.outcome_count)
        self.score_sum = torch.zeros_like(self.outcome_count)

    def add(self, ids: torch.Tensor, state: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.capacity or not ids.numel():
            return torch.full_like(ids, -1)
        slots = self.cursor[ids]
        for name, value in state.items():
            if name not in self.storage:
                self.storage[name] = value.new_empty(
                    (self.capacity, len(self.count), *value.shape[1:])
                )
            self.storage[name][slots, ids] = value[ids]
        self.outcome_count[slots, ids] = 0
        self.failure_count[slots, ids] = 0
        self.score_sum[slots, ids] = 0
        self.cursor[ids] = (slots + 1) % self.capacity
        self.count[ids] = (self.count[ids] + 1).clamp_max(self.capacity)
        return slots

    def record_outcomes(
        self,
        ids: torch.Tensor,
        slots: torch.Tensor,
        scores: torch.Tensor,
        failures: torch.Tensor,
    ) -> None:
        valid = slots >= 0
        ids, slots = ids[valid], slots[valid]
        self.outcome_count[slots, ids] += 1
        self.failure_count[slots, ids] += failures[valid].float()
        self.score_sum[slots, ids] += scores[valid]

    def sampling_weights(self, ids: torch.Tensor) -> torch.Tensor:
        """Favor failed or low-return states within each environment's cache."""
        slots = torch.arange(self.capacity, device=ids.device)[:, None]
        occupied = slots < self.count[ids][None, :]
        weights = occupied.float()
        if self.mode == "uniform" or not ids.numel() or not self.capacity:
            return weights.T
        counts = self.outcome_count[:, ids]
        observed = occupied & (counts > 0)
        means = self.score_sum[:, ids] / counts.clamp_min(1)
        best = torch.where(observed, means, -torch.inf).amax(0)
        best = torch.where(torch.isfinite(best), best, 0.0)
        low_score = ((best[None, :] - means) / (best.abs()[None, :] + 1)).clamp(0, 1)
        failure_rate = self.failure_count[:, ids] / counts.clamp_min(1)
        weights += observed.float() * (3 * failure_rate + 2 * low_score)
        return weights.T

    def sample(self, ids: torch.Tensor, probability: float):
        if not 0 <= probability <= 1:
            raise ValueError("Cache sampling probability must be in [0, 1]")
        chosen = ids[
            (self.count[ids] > 0)
            & (torch.rand(len(ids), device=ids.device) < probability)
        ]
        if self.mode == "adaptive" and chosen.numel():
            slots = torch.multinomial(self.sampling_weights(chosen), 1).flatten()
        else:
            slots = (
                torch.rand(len(chosen), device=ids.device) * self.count[chosen]
            ).long()
        state = {name: value[slots, chosen] for name, value in self.storage.items()}
        return chosen, slots, state
