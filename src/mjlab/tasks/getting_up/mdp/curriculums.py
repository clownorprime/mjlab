from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def regularization_schedule(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor, start_step: int, end_step: int
) -> dict[str, torch.Tensor]:
    """Linearly report the Stage-I to Stage-II regularization schedule."""
    del env_ids
    progress = min(
        1.0,
        max(
            0.0, (env.common_step_counter - start_step) / max(1, end_step - start_step)
        ),
    )
    return {"regularization_progress": torch.tensor(progress, device=env.device)}
