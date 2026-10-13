"""Shared running normalization for expert and policy AMP states."""

import numpy as np
import torch


class AMPNormalizer:
    def __init__(
        self, observation_dim: int, epsilon: float = 1e-4, clip: float = 10.0
    ) -> None:
        self.mean = np.zeros(observation_dim, dtype=np.float64)
        self.var = np.ones(observation_dim, dtype=np.float64)
        self.count = epsilon
        self.epsilon = epsilon
        self.clip = clip

    def update(self, states: np.ndarray) -> None:
        states = np.asarray(states, dtype=np.float64)
        batch_count = len(states)
        if batch_count == 0:
            return
        batch_mean, batch_var = states.mean(axis=0), states.var(axis=0)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * batch_count / total
        self.var = (
            self.var * self.count
            + batch_var * batch_count
            + delta * delta * self.count * batch_count / total
        ) / total
        self.count = total

    def normalize_torch(self, states: torch.Tensor, device: str) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=states.dtype, device=device)
        var = torch.as_tensor(self.var, dtype=states.dtype, device=device)
        return ((states - mean) / torch.sqrt(var + self.epsilon)).clamp(
            -self.clip, self.clip
        )
