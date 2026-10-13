"""Load expert transitions in the same feature order as the AMP observation group."""

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    subtract_frame_transforms,
)


class AMPLoader:
    def __init__(
        self,
        motion_file: str,
        body_names: Sequence[str],
        anchor_name: str,
        all_body_names: Sequence[str],
        device: str = "cpu",
        step_dt: float | None = None,
    ) -> None:
        path = Path(motion_file).expanduser()
        files = sorted(path.rglob("*.npz")) if path.is_dir() else [path]
        if not files or any(
            not file.is_file() or file.suffix != ".npz" for file in files
        ):
            raise ValueError(
                f"No AMP .npz motions found at {path}. Convert the source CSV motions first."
            )
        indexes = [all_body_names.index(name) for name in body_names]
        anchor_index = all_body_names.index(anchor_name)
        self.observation_dim = len(indexes) * 15
        self.motions: list[torch.Tensor] = []
        for file in files:
            with np.load(file) as data:
                fps = float(np.asarray(data["fps"]).reshape(-1)[0])
                if step_dt is not None and abs(1 / fps - step_dt) > 1e-4:
                    raise ValueError(
                        f"{file}: motion frame interval {1 / fps:.6f}s differs from "
                        f"environment step {step_dt:.6f}s. Resample the motion first."
                    )
                fields = [
                    torch.as_tensor(data[key], dtype=torch.float32, device=device)
                    for key in (
                        "body_pos_w",
                        "body_quat_w",
                        "body_lin_vel_w",
                        "body_ang_vel_w",
                    )
                ]
            pos, quat, lin_vel, ang_vel = fields
            if pos.ndim != 3 or pos.shape[1] != len(all_body_names):
                raise ValueError(
                    f"{file}: body dimension does not match robot body order"
                )
            if pos.shape[0] < 2 or quat.shape != (*pos.shape[:2], 4):
                raise ValueError(
                    f"{file}: expected at least two frames with body quaternions"
                )
            if lin_vel.shape != pos.shape or ang_vel.shape != pos.shape:
                raise ValueError(
                    f"{file}: body velocity shapes must match body positions"
                )
            anchor_pos = pos[:, anchor_index, None, :].expand(-1, len(indexes), -1)
            anchor_quat = quat[:, anchor_index, None, :].expand(-1, len(indexes), -1)
            body_pos, body_quat = pos[:, indexes], quat[:, indexes]
            rel_pos, rel_quat = subtract_frame_transforms(
                anchor_pos, anchor_quat, body_pos, body_quat
            )
            features = torch.cat(
                (
                    rel_pos.flatten(start_dim=1),
                    matrix_from_quat(rel_quat)[..., :, :2].flatten(start_dim=1),
                    quat_apply_inverse(body_quat, lin_vel[:, indexes]).flatten(
                        start_dim=1
                    ),
                    quat_apply_inverse(body_quat, ang_vel[:, indexes]).flatten(
                        start_dim=1
                    ),
                ),
                dim=-1,
            )
            self.motions.append(features)

    def feed_forward_generator(self, num_batches: int, batch_size: int):
        device = self.motions[0].device
        for _ in range(num_batches):
            motion_ids = torch.randint(len(self.motions), (batch_size,), device=device)
            states = torch.empty(batch_size, self.observation_dim, device=device)
            next_states = torch.empty_like(states)
            for motion_id, motion in enumerate(self.motions):
                selected = motion_ids == motion_id
                count = int(selected.sum())
                if count == 0:
                    continue
                indexes = torch.randint(len(motion) - 1, (count,), device=device)
                states[selected] = motion[indexes]
                next_states[selected] = motion[indexes + 1]
            yield states, next_states
