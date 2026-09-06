"""Convert an mjlab motion NPZ file to the CSV format accepted by csv_to_npz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tyro

import mjlab

_REQUIRED_KEYS = ("joint_pos", "body_pos_w", "body_quat_w")


def npz_to_csv(
    input_file: str,
    output_file: str = "motion.csv",
    root_body_index: int = 0,
) -> None:
    """Convert a motion NPZ file to a retargeted-motion CSV file.

    The output columns match ``csv_to_npz.py``:

    ``base position (xyz), base quaternion (xyzw), joint positions``.

    The NPZ stores body quaternions in ``wxyz`` order, so the root body's
    quaternion is reordered to ``xyzw`` for the CSV output.
    """
    input_path = Path(input_file)
    output_path = Path(output_file)

    with np.load(input_path) as data:
        missing = [key for key in _REQUIRED_KEYS if key not in data.files]
        if missing:
            raise KeyError(f"Missing required keys in {input_path}: {missing}")

        joint_pos = np.asarray(data["joint_pos"])
        body_pos_w = np.asarray(data["body_pos_w"])
        body_quat_w = np.asarray(data["body_quat_w"])

    if joint_pos.ndim != 2:
        raise ValueError(
            f"joint_pos must have shape (frames, joints), got {joint_pos.shape}."
        )
    if body_pos_w.ndim != 3 or body_pos_w.shape[-1] != 3:
        raise ValueError(
            "body_pos_w must have shape (frames, bodies, 3), "
            f"got {body_pos_w.shape}."
        )
    if body_quat_w.ndim != 3 or body_quat_w.shape[-1] != 4:
        raise ValueError(
            "body_quat_w must have shape (frames, bodies, 4), "
            f"got {body_quat_w.shape}."
        )

    num_frames = joint_pos.shape[0]
    if body_pos_w.shape[0] != num_frames or body_quat_w.shape[0] != num_frames:
        raise ValueError(
            "joint_pos, body_pos_w, and body_quat_w must contain the same "
            f"number of frames; got {num_frames}, {body_pos_w.shape[0]}, "
            f"and {body_quat_w.shape[0]}."
        )

    num_bodies = body_pos_w.shape[1]
    if body_quat_w.shape[1] != num_bodies:
        raise ValueError(
            "body_pos_w and body_quat_w must contain the same number of bodies; "
            f"got {num_bodies} and {body_quat_w.shape[1]}."
        )
    if not 0 <= root_body_index < num_bodies:
        raise IndexError(
            f"root_body_index must be in [0, {num_bodies}), "
            f"got {root_body_index}."
        )

    base_pos = body_pos_w[:, root_body_index, :]
    base_quat_xyzw = body_quat_w[:, root_body_index, :][:, [1, 2, 3, 0]]
    csv_data = np.concatenate((base_pos, base_quat_xyzw, joint_pos), axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_path, csv_data, delimiter=",", fmt="%.9g")
    print(
        f"[INFO]: Converted {num_frames} frames with {joint_pos.shape[1]} joints "
        f"from {input_path} to {output_path}"
    )


def main(
    input_file: str,
    output_file: str = "motion.csv",
    root_body_index: int = 0,
) -> None:
    """Convert an mjlab motion NPZ file to CSV."""
    npz_to_csv(
        input_file=input_file,
        output_file=output_file,
        root_body_index=root_body_index,
    )


if __name__ == "__main__":
    tyro.cli(main, config=mjlab.TYRO_FLAGS)
