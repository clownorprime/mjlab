"""Setup observations, extending the frozen kick policy's observation layout."""

from typing import Protocol, cast

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.setup.command import SetupCommand


class _VelocityCommandEnv(Protocol):
    def approach_velocity_command(self) -> torch.Tensor: ...


def setup_time(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = env.command_manager.get_term("motion")
    assert isinstance(command, SetupCommand)
    return command.elapsed[:, None]


def approach_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Body-frame velocity target consumed by the frozen locomotion actor."""
    return cast(_VelocityCommandEnv, env).approach_velocity_command()
