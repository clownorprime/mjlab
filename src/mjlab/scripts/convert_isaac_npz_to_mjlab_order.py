"""Convert IsaacLab G1 npz files to mjlab G1 order."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ISAACLAB_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]

MJLAB_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

JOINT_KEYS = ("joint_pos", "joint_vel")
BODY_KEYS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
MJLAB_ORDER = "mjlab_unitree_g1_depth_first"
ISAACLAB_ORDER = "isaaclab_articulation"


def _body_name_from_joint_name(joint_name: str) -> str:
    if joint_name == "waist_pitch_joint":
        return "torso_link"
    if not joint_name.endswith("_joint"):
        raise ValueError(f"Unexpected joint name: {joint_name}")
    return f"{joint_name.removesuffix('_joint')}_link"


ISAACLAB_BODY_NAMES = [
    "pelvis",
    *[_body_name_from_joint_name(name) for name in ISAACLAB_JOINT_NAMES],
]
MJLAB_BODY_NAMES = [
    "pelvis",
    *[_body_name_from_joint_name(name) for name in MJLAB_JOINT_NAMES],
]

MJLAB_FROM_ISAACLAB = np.asarray(
    [ISAACLAB_JOINT_NAMES.index(name) for name in MJLAB_JOINT_NAMES],
    dtype=np.int64,
)
MJLAB_BODY_FROM_ISAACLAB = np.asarray(
    [ISAACLAB_BODY_NAMES.index(name) for name in MJLAB_BODY_NAMES],
    dtype=np.int64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert IsaacLab npz files so joint_* and body_* arrays follow "
            "mjlab's Unitree G1 order."
        )
    )
    parser.add_argument(
        "source_dir",
        metavar="source-dir",
        type=Path,
        help="Directory containing original IsaacLab-format npz files.",
    )
    parser.add_argument(
        "output_dir",
        metavar="output-dir",
        type=Path,
        help="Directory where converted mjlab-format npz files will be written.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not overwrite existing converted npz files.",
    )
    return parser.parse_args()


def _scalar_str(value: np.ndarray | str | None) -> str | None:
    if value is None:
        return None
    values = np.asarray(value).reshape(-1)
    if values.size == 0:
        return None
    return str(values[0])


def validate_names(
    source_names: list[str], target_names: list[str], *, label: str
) -> None:
    source_name_set = set(source_names)
    target_name_set = set(target_names)
    if len(source_name_set) != len(source_names):
        raise ValueError(f"IsaacLab {label} names contain duplicates.")
    if len(target_name_set) != len(target_names):
        raise ValueError(f"mjlab {label} names contain duplicates.")
    if source_name_set != target_name_set:
        missing_from_mjlab = sorted(source_name_set - target_name_set)
        missing_from_source = sorted(target_name_set - source_name_set)
        raise ValueError(
            f"{label.title()} name sets do not match. "
            f"missing_from_mjlab={missing_from_mjlab}, "
            f"missing_from_source={missing_from_source}"
        )


def validate_orders() -> None:
    validate_names(ISAACLAB_JOINT_NAMES, MJLAB_JOINT_NAMES, label="joint")
    validate_names(ISAACLAB_BODY_NAMES, MJLAB_BODY_NAMES, label="body")


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def convert_payload(path: Path) -> dict[str, np.ndarray]:
    payload = load_npz(path)

    joint_order = _scalar_str(payload.get("joint_order"))
    should_reorder_joints = joint_order != MJLAB_ORDER
    for key in JOINT_KEYS:
        if key not in payload:
            raise KeyError(f"{path} is missing required key: {key}")
        if payload[key].ndim != 2:
            raise ValueError(f"{path}:{key} must be 2D, got shape {payload[key].shape}")
        expected_width = len(MJLAB_JOINT_NAMES)
        if payload[key].shape[1] != expected_width:
            raise ValueError(
                f"{path}:{key} has {payload[key].shape[1]} columns, "
                f"expected {expected_width}."
            )
        if should_reorder_joints:
            payload[key] = payload[key][:, MJLAB_FROM_ISAACLAB]

    body_order = _scalar_str(payload.get("body_order"))
    should_reorder_bodies = body_order != MJLAB_ORDER
    for key in BODY_KEYS:
        if key not in payload:
            raise KeyError(f"{path} is missing required key: {key}")
        if payload[key].ndim != 3:
            raise ValueError(f"{path}:{key} must be 3D, got shape {payload[key].shape}")
        expected_width = len(MJLAB_BODY_NAMES)
        if payload[key].shape[1] != expected_width:
            raise ValueError(
                f"{path}:{key} has {payload[key].shape[1]} bodies, "
                f"expected {expected_width}."
            )
        if should_reorder_bodies:
            payload[key] = payload[key][:, MJLAB_BODY_FROM_ISAACLAB]

    payload["joint_names"] = np.asarray(MJLAB_JOINT_NAMES)
    payload["source_joint_names"] = np.asarray(ISAACLAB_JOINT_NAMES)
    payload["joint_order"] = np.asarray(MJLAB_ORDER)
    payload["source_joint_order"] = np.asarray(ISAACLAB_ORDER)
    payload["joint_order_source_indexes"] = MJLAB_FROM_ISAACLAB.copy()
    payload["body_names"] = np.asarray(MJLAB_BODY_NAMES)
    payload["source_body_names"] = np.asarray(ISAACLAB_BODY_NAMES)
    payload["body_order"] = np.asarray(MJLAB_ORDER)
    payload["source_body_order"] = np.asarray(ISAACLAB_ORDER)
    payload["body_order_source_indexes"] = MJLAB_BODY_FROM_ISAACLAB.copy()
    payload["body_order_note"] = np.asarray(
        "body_* arrays are converted to mjlab Unitree G1 depth-first body order."
    )

    return payload


def convert_file(input_path: Path, output_path: Path, skip_existing: bool) -> bool:
    if output_path.exists() and skip_existing:
        print(f"skip existing: {output_path}")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = convert_payload(input_path)
    np.savez(output_path, **payload)
    print(f"converted: {input_path} -> {output_path}")
    return True


def convert_directory(
    source_dir: Path,
    output_dir: Path,
    skip_existing: bool,
) -> int:
    validate_orders()

    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    input_files = sorted(source_dir.glob("*.npz"))
    if not input_files:
        raise FileNotFoundError(f"No npz files found in: {source_dir}")

    converted_count = 0
    for input_path in input_files:
        output_path = output_dir / input_path.name
        if convert_file(input_path, output_path, skip_existing=skip_existing):
            converted_count += 1

    return converted_count


def main() -> None:
    args = parse_args()
    converted_count = convert_directory(
        source_dir=args.source_dir.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        skip_existing=args.skip_existing,
    )
    print(f"done: converted {converted_count} npz file(s)")


if __name__ == "__main__":
    main()
