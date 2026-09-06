"""Upload an mjlab motion NPZ file to the Weights & Biases motion registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tyro

import mjlab

PROJECT = "csv_to_npz"
REGISTRY = "motions"
ARTIFACT_FILE_NAME = "motion.npz"
REQUIRED_KEYS = (
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)


def validate_motion_npz(input_path: Path) -> None:
    """Validate that the input file is a loadable mjlab motion NPZ."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    with np.load(input_path, allow_pickle=False) as data:
        missing = [key for key in REQUIRED_KEYS if key not in data.files]
        if missing:
            raise KeyError(f"Missing required keys in {input_path}: {missing}")


def upload_npz_to_wandb(input_file: str, output_name: str) -> None:
    """Upload an existing motion NPZ to the W&B motion registry."""
    input_path = Path(input_file).expanduser().resolve()
    validate_motion_npz(input_path)

    print(f"[INFO]: Uploading motion NPZ to wandb: {input_path}")

    import wandb

    run = wandb.init(project=PROJECT, name=output_name)
    try:
        artifact = wandb.Artifact(name=output_name, type=REGISTRY)
        artifact.add_file(str(input_path), name=ARTIFACT_FILE_NAME)
        logged_artifact = run.log_artifact(artifact)
        run.link_artifact(
            artifact=logged_artifact,
            target_path=f"wandb-registry-{REGISTRY}/{output_name}",
        )
        print(f"[INFO]: Motion saved to wandb registry: {REGISTRY}/{output_name}")
    finally:
        wandb.finish()


def main(input_file: str, output_name: str) -> None:
    """Upload an mjlab motion NPZ file to the W&B motion registry.

    Args:
      input_file: Path to the input NPZ file.
      output_name: Artifact/collection name to use in W&B.
    """
    upload_npz_to_wandb(input_file=input_file, output_name=output_name)


if __name__ == "__main__":
    tyro.cli(main, config=mjlab.TYRO_FLAGS)
