"""Render a motion npz file to an mp4 video."""

from __future__ import annotations

from pathlib import Path

import mediapy as media
import numpy as np
import torch
import tyro
from tqdm import tqdm

import mjlab
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig
torch.set_printoptions(precision=3)

_REQUIRED_KEYS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)

_JOINT_NAMES = [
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

_HUMANOID_SOCCER_JOINT_NAMES = [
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

_MJLAB_JOINT_ORDER = "mjlab_unitree_g1_depth_first"
_HUMANOID_SOCCER_JOINT_ORDER = "humanoid_soccer_isaaclab_articulation"


class MotionNpzLoader:
    """Load a motion npz file and expose per-frame tensors."""

    def __init__(
        self,
        motion_file: str | Path,
        device: torch.device | str,
        output_fps: int | None = None,
    ) -> None:
        self.motion_file = str(motion_file)
        self.device = device

        with np.load(self.motion_file) as data:
            missing = [key for key in _REQUIRED_KEYS if key not in data.files]
            if missing:
                raise KeyError(
                    f"Missing required keys in {self.motion_file}: {missing}"
                )

            if output_fps is None:
                self.output_fps = self._load_fps(data)
            else:
                self.output_fps = int(output_fps)

            self.joint_pos = torch.as_tensor(
                data["joint_pos"], dtype=torch.float32, device=device
            )
            self.joint_vel = torch.as_tensor(
                data["joint_vel"], dtype=torch.float32, device=device
            )
            self.body_pos_w = torch.as_tensor(
                data["body_pos_w"], dtype=torch.float32, device=device
            )
            self.body_quat_w = torch.as_tensor(
                data["body_quat_w"], dtype=torch.float32, device=device
            )
            self.body_lin_vel_w = torch.as_tensor(
                data["body_lin_vel_w"], dtype=torch.float32, device=device
            )
            self.body_ang_vel_w = torch.as_tensor(
                data["body_ang_vel_w"], dtype=torch.float32, device=device
            )
            self.joint_names = self._load_optional_str_tuple(data, "joint_names")
            self.joint_order = self._load_optional_str(data, "joint_order")

        self._validate_shapes()
        self.num_frames = self.joint_pos.shape[0]

    @staticmethod
    def _load_fps(data: np.lib.npyio.NpzFile) -> int:
        if "fps" not in data.files:
            return 50
        fps_value = np.asarray(data["fps"]).reshape(-1)[0]
        return int(round(float(fps_value)))

    @staticmethod
    def _load_optional_str_tuple(
        data: np.lib.npyio.NpzFile, key: str
    ) -> tuple[str, ...] | None:
        if key not in data.files:
            return None
        return tuple(str(value) for value in np.asarray(data[key]).reshape(-1))

    @staticmethod
    def _load_optional_str(data: np.lib.npyio.NpzFile, key: str) -> str | None:
        if key not in data.files:
            return None
        values = np.asarray(data[key]).reshape(-1)
        if values.size == 0:
            return None
        return str(values[0])

    def _validate_shapes(self) -> None:
        num_frames = self.joint_pos.shape[0]
        for name, tensor in (
            ("joint_vel", self.joint_vel),
            ("body_pos_w", self.body_pos_w),
            ("body_quat_w", self.body_quat_w),
            ("body_lin_vel_w", self.body_lin_vel_w),
            ("body_ang_vel_w", self.body_ang_vel_w),
        ):
            if tensor.shape[0] != num_frames:
                raise ValueError(
                    f"{name} has {tensor.shape[0]} frames, expected {num_frames}."
                )


def _motion_to_mjlab_joint_indexes(
    motion: MotionNpzLoader, device: torch.device | str
) -> tuple[torch.Tensor, str]:
    if (
        motion.joint_order == _MJLAB_JOINT_ORDER
        or motion.joint_names == tuple(_JOINT_NAMES)
    ):
        return torch.arange(len(_JOINT_NAMES), dtype=torch.long, device=device), "mjlab"

    if motion.joint_names is not None:
        if set(motion.joint_names) != set(_JOINT_NAMES):
            raise ValueError(
                "Motion joint_names do not match mjlab Unitree G1 joint names: "
                f"{motion.joint_names}"
            )
        return (
            torch.as_tensor(
                [motion.joint_names.index(name) for name in _JOINT_NAMES],
                dtype=torch.long,
                device=device,
            ),
            "metadata joint_names",
        )

    if motion.joint_order not in (None, _HUMANOID_SOCCER_JOINT_ORDER):
        raise ValueError(f"Unsupported motion joint_order: {motion.joint_order}")

    return (
        torch.as_tensor(
            [_HUMANOID_SOCCER_JOINT_NAMES.index(name) for name in _JOINT_NAMES],
            dtype=torch.long,
            device=device,
        ),
        "humanoid_soccer",
    )


def render_motion_npz(
    motion_file: str | Path,
    output_file: str | Path = "motion.mp4",
    output_fps: int | None = None,
    device: str = "cuda:0",
) -> None:
    """Render a motion npz file into a video."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(
            "[WARNING]: CUDA is not available. Falling back to CPU. This may be slow."
        )
        device = "cpu"

    motion = MotionNpzLoader(motion_file, device=device, output_fps=output_fps)

    sim_cfg = SimulationCfg()
    sim_cfg.mujoco.timestep = 1.0 / motion.output_fps

    scene = Scene(unitree_g1_flat_tracking_env_cfg().scene, device=device)
    model = scene.compile()

    sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
    scene.initialize(sim.mj_model, sim.model, sim.data)

    viewer_cfg = ViewerConfig(
        height=480,
        width=640,
        origin_type=ViewerConfig.OriginType.ASSET_ROOT,
        entity_name="robot",
        distance=2.0,
        elevation=-5.0,
        azimuth=20,
    )
    renderer = OffscreenRenderer(model=sim.mj_model, cfg=viewer_cfg, scene=scene)
    renderer.initialize()

    robot: Entity = scene["robot"]
    robot_joint_indexes = robot.find_joints(_JOINT_NAMES, preserve_order=True)[0]
    motion_to_mjlab_joint_indexes, motion_joint_order = _motion_to_mjlab_joint_indexes(
        motion, device=device
    )

    frames: list[np.ndarray] = []
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    scene.reset()
    pbar = tqdm(
        total=motion.num_frames,
        desc="Rendering motion",
        unit="frame",
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    for frame_idx in range(motion.num_frames):
        root_states = robot.data.default_root_state.clone()
        root_states[:, 0:3] = motion.body_pos_w[frame_idx, 0].unsqueeze(0)
        root_states[:, 3:7] = motion.body_quat_w[frame_idx, 0].unsqueeze(0)
        root_states[:, 7:10] = motion.body_lin_vel_w[frame_idx, 0].unsqueeze(0)
        root_states[:, 10:] = motion.body_ang_vel_w[frame_idx, 0].unsqueeze(0)
        robot.write_root_state_to_sim(root_states)

        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        joint_pos[:, robot_joint_indexes] = motion.joint_pos[
            frame_idx, motion_to_mjlab_joint_indexes
        ].unsqueeze(0)
        joint_vel[:, robot_joint_indexes] = motion.joint_vel[
            frame_idx, motion_to_mjlab_joint_indexes
        ].unsqueeze(0)
        robot.write_joint_state_to_sim(joint_pos, joint_vel)

        sim.forward()
        scene.update(sim.mj_model.opt.timestep)
        renderer.update(sim.data)
        frames.append(renderer.render())

        pbar.update(1)
        if (frame_idx + 1) % 100 == 0:
            pbar.set_description(f"Rendering motion (frame {frame_idx + 1})")

    pbar.close()
    media.write_video(str(output_path), frames, fps=motion.output_fps)
    print(f"[INFO]: Saved motion video to {output_path}")


def main(
    input_file: str,
    output_file: str = "motion.mp4",
    output_fps: int | None = None,
    device: str = "cuda:0",
) -> None:
    """Render a motion npz file to an mp4 video."""
    render_motion_npz(
        motion_file=input_file,
        output_file=output_file,
        output_fps=output_fps,
        device=device,
    )


if __name__ == "__main__":
    tyro.cli(main, config=mjlab.TYRO_FLAGS)
