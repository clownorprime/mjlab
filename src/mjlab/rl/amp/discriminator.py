"""Motion transition discriminator used for AMP rewards."""

import torch
from torch import nn


class AMPDiscriminator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (1024, 512, 256),
        reward_coef: float = 0.1,
        task_reward_lerp: float = 0.75,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("AMP discriminator needs at least one hidden layer")
        if not 0 <= task_reward_lerp <= 1:
            raise ValueError("task_reward_lerp must be between 0 and 1")
        self.input_dim = input_dim
        self.reward_coef = reward_coef
        self.task_reward_lerp = task_reward_lerp
        layers: list[nn.Module] = []
        width = input_dim
        for hidden in hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        self.trunk = nn.Sequential(*layers)
        self.amp_linear = nn.Linear(width, 1)

    def forward(self, transitions: torch.Tensor) -> torch.Tensor:
        return self.amp_linear(self.trunk(transitions))

    def compute_grad_pen(
        self, state: torch.Tensor, next_state: torch.Tensor, lambda_: float = 10.0
    ) -> torch.Tensor:
        transitions = (
            torch.cat((state, next_state), dim=-1).detach().requires_grad_(True)
        )
        predictions = self(transitions)
        gradients = torch.autograd.grad(
            predictions, transitions, torch.ones_like(predictions), create_graph=True
        )[0]
        return lambda_ * gradients.square().sum(dim=-1).mean()

    @torch.no_grad()
    def predict_amp_reward(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        task_reward: torch.Tensor,
        normalizer=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if normalizer is not None:
            state = normalizer.normalize_torch(state, str(state.device))
            next_state = normalizer.normalize_torch(next_state, str(next_state.device))
        prediction = self(torch.cat((state, next_state), dim=-1))
        amp_reward = self.reward_coef * (
            1 - 0.25 * (prediction - 1).square()
        ).clamp_min(0)
        reward = (1 - self.task_reward_lerp) * amp_reward.squeeze(-1)
        reward += self.task_reward_lerp * task_reward.reshape(-1)
        return reward, prediction
