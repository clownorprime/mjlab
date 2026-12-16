"""Frozen ONNX inference and a trainable Gaussian/Bernoulli setup actor."""

from pathlib import Path

import onnx
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal


class FrozenPolicy(nn.Module):
    """Load the exported MLP actor as frozen Torch operations on the sim device.

    Only the verified Sub/Div normalization followed by Gemm/Elu layers is
    accepted. The kick motion tables are not part of the actor computation.
    Unsupported exports fail explicitly instead of changing their semantics.
    """

    mean: torch.Tensor
    divisor: torch.Tensor

    def __init__(self, path: str | Path, obs_dim: int, device: str = "cpu"):
        super().__init__()
        model = onnx.load(str(path))
        self.metadata = {item.key: item.value for item in model.metadata_props}
        actor = onnx.utils.Extractor(model).extract_model(["obs"], ["actions"])
        onnx.checker.check_model(actor)
        shape = actor.graph.input[0].type.tensor_type.shape.dim
        if len(shape) != 2 or shape[1].dim_value != obs_dim:
            raise ValueError(f"{path}: expected actor observation dimension {obs_dim}")
        self.obs_dim = obs_dim
        nodes = list(actor.graph.node)
        constants = {
            item.name: torch.from_numpy(onnx.numpy_helper.to_array(item).copy())
            for item in actor.graph.initializer
        }
        if len(nodes) < 3 or [node.op_type for node in nodes[:2]] != ["Sub", "Div"]:
            raise ValueError(f"{path}: unsupported actor normalization")
        previous = "obs"
        for node in nodes:
            if len(node.output) != 1 or node.input[0] != previous:
                raise ValueError(f"{path}: actor must be a single sequential MLP")
            previous = node.output[0]
        if previous != "actions":
            raise ValueError(f"{path}: actor does not produce actions")
        self.register_buffer("mean", constants[nodes[0].input[1]])
        self.register_buffer("divisor", constants[nodes[1].input[1]])
        if self.mean.shape != (1, obs_dim) or self.divisor.shape != (1, obs_dim):
            raise ValueError(f"{path}: unsupported normalization shape")
        if not torch.isfinite(self.divisor).all() or (self.divisor <= 0).any():
            raise ValueError(f"{path}: invalid normalization divisor")
        layers: list[nn.Module] = []
        for node in nodes[2:]:
            attrs = {
                attr.name: onnx.helper.get_attribute_value(attr)
                for attr in node.attribute
            }
            if node.op_type == "Gemm":
                if (
                    len(node.input) != 3
                    or attrs.get("transA", 0) != 0
                    or attrs.get("transB", 0) != 1
                    or attrs.get("alpha", 1.0) != 1.0
                    or attrs.get("beta", 1.0) != 1.0
                ):
                    raise ValueError(f"{path}: unsupported Gemm attributes")
                weight, bias = (constants[name] for name in node.input[1:])
                layer = nn.Linear(weight.shape[1], weight.shape[0])
                with torch.no_grad():
                    layer.weight.copy_(weight)
                    layer.bias.copy_(bias)
                layers.append(layer)
            elif node.op_type == "Elu":
                layers.append(nn.ELU(alpha=float(attrs.get("alpha", 1.0))))
            else:
                raise ValueError(f"{path}: unsupported actor operation {node.op_type}")
        self.actor = nn.Sequential(*layers)
        self.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def forward(
        self, obs: torch.Tensor, _frames: torch.Tensor | None = None
    ) -> torch.Tensor:
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"Expected [batch, {self.obs_dim}] observations")
        # Both velocity and kick actors are feed-forward and ignore frame input.
        return self.actor((obs - self.mean) / self.divisor)


class SetupActorCritic(nn.Module):
    """Normalized observations, 29 Gaussian actions and a learned binary switch."""

    obs_mean: torch.Tensor
    obs_var: torch.Tensor
    obs_count: torch.Tensor

    def __init__(self, obs_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 30),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((29,), -1.0))
        output = self.actor[-1]
        assert isinstance(output, nn.Linear)
        nn.init.normal_(output.weight, std=0.01)
        nn.init.zeros_(output.bias)
        output.bias.data[29] = -3.0

    @torch.no_grad()
    def update_normalization(self, obs: torch.Tensor):
        count = obs.shape[0]
        delta = obs.mean(0) - self.obs_mean
        total = self.obs_count + count
        variance = self.obs_var * self.obs_count + obs.var(0, unbiased=False) * count
        variance += delta.square() * self.obs_count * count / total
        self.obs_mean.add_(delta * count / total)
        self.obs_var.copy_(variance / total)
        self.obs_count.copy_(total)

    def distributions(self, obs: torch.Tensor):
        normalized = ((obs - self.obs_mean) / (self.obs_var + 1e-5).sqrt()).clamp(
            -10, 10
        )
        output = self.actor(normalized)
        joints = Normal(output[:, :29], self.log_std.clamp(-5, 2).exp())
        switch = Bernoulli(logits=output[:, 29])
        value = self.critic(normalized).squeeze(-1)
        return joints, switch, value

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        joints, switch, value = self.distributions(obs)
        action = joints.mean if deterministic else joints.sample()
        decision = (switch.probs >= 0.5).float() if deterministic else switch.sample()
        log_prob = joints.log_prob(action).sum(-1) + switch.log_prob(decision)
        return torch.cat((action, decision[:, None]), -1), log_prob, value

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        joints, switch, value = self.distributions(obs)
        log_prob = joints.log_prob(actions[:, :29]).sum(-1) + switch.log_prob(
            actions[:, 29]
        )
        entropy = joints.entropy().sum(-1) + switch.entropy()
        return log_prob, entropy, value

    def forward(self, obs: torch.Tensor):
        actions, _, _ = self.act(obs, deterministic=True)
        return actions
