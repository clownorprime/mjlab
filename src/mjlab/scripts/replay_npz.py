"""Interactively replay an mjlab motion NPZ file.

Example:
  uv run python -m mjlab.scripts.replay_npz --motion-path /path/to/motion.npz
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import mujoco
import mujoco.viewer
import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.native.keys import (
    KEY_EQUAL,
    KEY_LEFT,
    KEY_MINUS,
    KEY_PERIOD,
    KEY_R,
    KEY_RIGHT,
    KEY_SPACE,
)

_REQUIRED_KEYS = ("joint_pos", "body_pos_w", "body_quat_w")

# Motion NPZ files produced by mjlab/scripts/csv_to_npz.py store joint columns in
# this G1 order. The replay script maps that order onto the robot model's joint
# indices so XML-side ordering changes do not silently scramble poses.
_G1_JOINT_NAMES = (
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
)


def _as_float_fps(
    value: np.ndarray | float | int | None, default: float = 50.0
) -> float:
    if value is None:
        return default
    values = np.asarray(value).reshape(-1)
    if values.size == 0:
        return default
    fps = float(values[0])
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}.")
    return fps


def _gradient_or_zero(array: np.ndarray, dt: float) -> np.ndarray:
    if array.shape[0] < 2:
        return np.zeros_like(array, dtype=np.float32)
    return np.gradient(array, dt, axis=0).astype(np.float32)


class MotionNpzLoader:
    """Load an mjlab/IsaacLab-style motion NPZ file as torch tensors."""

    def __init__(
        self,
        motion_file: str | Path,
        *,
        device: torch.device | str,
        fps: float | None = None,
    ) -> None:
        self.motion_file = Path(motion_file).expanduser()
        if not self.motion_file.exists():
            raise FileNotFoundError(f"Motion file not found: {self.motion_file}")

        with np.load(self.motion_file) as data:
            missing = [key for key in _REQUIRED_KEYS if key not in data.files]
            if missing:
                raise KeyError(
                    f"Missing required keys in {self.motion_file}: {missing}"
                )

            self.fps = _as_float_fps(fps if fps is not None else data.get("fps"))
            dt = 1.0 / self.fps

            joint_pos_np = np.asarray(data["joint_pos"], dtype=np.float32)
            body_pos_np = np.asarray(data["body_pos_w"], dtype=np.float32)
            body_quat_np = np.asarray(data["body_quat_w"], dtype=np.float32)

            joint_vel_np = (
                np.asarray(data["joint_vel"], dtype=np.float32)
                if "joint_vel" in data.files
                else _gradient_or_zero(joint_pos_np, dt)
            )
            body_lin_vel_np = (
                np.asarray(data["body_lin_vel_w"], dtype=np.float32)
                if "body_lin_vel_w" in data.files
                else _gradient_or_zero(body_pos_np, dt)
            )
            body_ang_vel_np = (
                np.asarray(data["body_ang_vel_w"], dtype=np.float32)
                if "body_ang_vel_w" in data.files
                else np.zeros_like(body_pos_np, dtype=np.float32)
            )

        self.joint_pos = torch.as_tensor(
            joint_pos_np, dtype=torch.float32, device=device
        )
        self.joint_vel = torch.as_tensor(
            joint_vel_np, dtype=torch.float32, device=device
        )
        self.body_pos_w = torch.as_tensor(
            body_pos_np, dtype=torch.float32, device=device
        )
        self.body_quat_w = torch.as_tensor(
            body_quat_np, dtype=torch.float32, device=device
        )
        self.body_lin_vel_w = torch.as_tensor(
            body_lin_vel_np, dtype=torch.float32, device=device
        )
        self.body_ang_vel_w = torch.as_tensor(
            body_ang_vel_np, dtype=torch.float32, device=device
        )

        self._validate_shapes()
        self.body_quat_w = torch.nn.functional.normalize(self.body_quat_w, dim=-1)
        self.num_frames = int(self.joint_pos.shape[0])
        if self.num_frames == 0:
            raise ValueError(f"Motion file contains no frames: {self.motion_file}")

    def _validate_shapes(self) -> None:
        if self.joint_pos.ndim != 2:
            raise ValueError(
                f"joint_pos must have shape (frames, joints), got {self.joint_pos.shape}."
            )
        if self.body_pos_w.ndim != 3 or self.body_pos_w.shape[-1] != 3:
            raise ValueError(
                "body_pos_w must have shape (frames, bodies, 3), "
                f"got {self.body_pos_w.shape}."
            )
        if self.body_quat_w.ndim != 3 or self.body_quat_w.shape[-1] != 4:
            raise ValueError(
                "body_quat_w must have shape (frames, bodies, 4), "
                f"got {self.body_quat_w.shape}."
            )

        num_frames = self.joint_pos.shape[0]
        expected = {
            "joint_vel": self.joint_pos.shape,
            "body_pos_w": (num_frames, self.body_pos_w.shape[1], 3),
            "body_quat_w": (num_frames, self.body_pos_w.shape[1], 4),
            "body_lin_vel_w": self.body_pos_w.shape,
            "body_ang_vel_w": self.body_pos_w.shape,
        }
        actual = {
            "joint_vel": self.joint_vel.shape,
            "body_pos_w": self.body_pos_w.shape,
            "body_quat_w": self.body_quat_w.shape,
            "body_lin_vel_w": self.body_lin_vel_w.shape,
            "body_ang_vel_w": self.body_ang_vel_w.shape,
        }
        for name, expected_shape in expected.items():
            if tuple(actual[name]) != tuple(expected_shape):
                raise ValueError(
                    f"{name} must have shape {tuple(expected_shape)}, "
                    f"got {tuple(actual[name])}."
                )


@dataclass
class ReplayControls:
    """Thread-safe key state shared with MuJoCo's viewer callback."""

    paused: bool = False
    step_once: bool = False
    reset_requested: bool = False
    speed: float = 1.0

    def __post_init__(self) -> None:
        self._lock = Lock()

    def key_callback(self, key: int) -> None:
        with self._lock:
            if key == KEY_SPACE:
                self.paused = not self.paused
            elif key == KEY_RIGHT or key == KEY_PERIOD:
                self.step_once = True
                self.paused = True
            elif key == KEY_LEFT or key == KEY_R:
                self.reset_requested = True
            elif key == KEY_EQUAL:
                self.speed = min(self.speed * 2.0, 16.0)
            elif key == KEY_MINUS:
                self.speed = max(self.speed / 2.0, 1.0 / 16.0)

    def snapshot(self) -> tuple[bool, bool, bool, float]:
        with self._lock:
            paused = self.paused
            step_once = self.step_once
            reset_requested = self.reset_requested
            speed = self.speed
            self.step_once = False
            self.reset_requested = False
        return paused, step_once, reset_requested, speed


def _resolve_device(device: str | None) -> str:
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARNING]: CUDA is not available. Falling back to CPU.")
        return "cpu"
    return device


def _build_replay_scene(
    *, device: str, fps: float, num_envs: int
) -> tuple[Scene, Simulation]:
    cfg = unitree_g1_flat_tracking_env_cfg(play=True)
    cfg.scene.num_envs = num_envs

    sim_cfg = SimulationCfg()
    sim_cfg.mujoco.timestep = 1.0 / fps

    scene = Scene(cfg.scene, device=device)
    sim = Simulation(
        num_envs=scene.num_envs,
        cfg=sim_cfg,
        spec=scene.spec,
        variant_info=scene.collect_variant_info(),
        device=device,
    )
    scene.initialize(sim.mj_model, sim.model, sim.data)
    if scene.sensor_context is not None:
        sim.set_sensor_context(scene.sensor_context)
    scene.reset()
    return scene, sim


def _map_motion_joints(
    robot: Entity, motion: MotionNpzLoader
) -> tuple[torch.Tensor | slice, int]:
    motion_joint_count = int(motion.joint_pos.shape[1])
    if motion_joint_count == len(_G1_JOINT_NAMES):
        joint_ids, _ = robot.find_joints(_G1_JOINT_NAMES, preserve_order=True)
        return torch.as_tensor(
            joint_ids, dtype=torch.long, device=motion.joint_pos.device
        ), motion_joint_count
    if motion_joint_count == robot.num_joints:
        return slice(None), motion_joint_count
    raise ValueError(
        f"Motion has {motion_joint_count} joints, but robot has {robot.num_joints} "
        f"joints and the known G1 order has {len(_G1_JOINT_NAMES)} joints."
    )


def _write_motion_frame(
    *,
    frame_idx: int,
    motion: MotionNpzLoader,
    scene: Scene,
    sim: Simulation,
    robot: Entity,
    joint_ids: torch.Tensor | slice,
    root_body_index: int,
) -> None:
    if not 0 <= root_body_index < motion.body_pos_w.shape[1]:
        raise IndexError(
            f"root_body_index must be in [0, {motion.body_pos_w.shape[1]}), "
            f"got {root_body_index}."
        )

    root_state = robot.data.default_root_state.clone()
    root_state[:, 0:3] = motion.body_pos_w[frame_idx, root_body_index].unsqueeze(0)
    root_state[:, 0:3] += scene.env_origins
    root_state[:, 3:7] = motion.body_quat_w[frame_idx, root_body_index].unsqueeze(0)
    root_state[:, 7:10] = motion.body_lin_vel_w[frame_idx, root_body_index].unsqueeze(0)
    root_state[:, 10:13] = motion.body_ang_vel_w[frame_idx, root_body_index].unsqueeze(
        0
    )
    robot.write_root_state_to_sim(root_state)

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, joint_ids] = motion.joint_pos[frame_idx].unsqueeze(0)
    joint_vel[:, joint_ids] = motion.joint_vel[frame_idx].unsqueeze(0)
    robot.write_joint_state_to_sim(joint_pos, joint_vel)

    scene.write_data_to_sim()
    sim.forward()
    scene.update(sim.mj_model.opt.timestep)


def _sync_env_to_mjdata(sim: Simulation, env_idx: int = 0) -> None:
    if sim.mj_model.nq > 0:
        sim.mj_data.qpos[:] = sim.data.qpos[env_idx].cpu().numpy()
        sim.mj_data.qvel[:] = sim.data.qvel[env_idx].cpu().numpy()
    if sim.mj_model.nu > 0:
        sim.mj_data.ctrl[:] = sim.data.ctrl[env_idx].cpu().numpy()
    if sim.mj_model.nmocap > 0:
        sim.mj_data.mocap_pos[:] = sim.data.mocap_pos[env_idx].cpu().numpy()
        sim.mj_data.mocap_quat[:] = sim.data.mocap_quat[env_idx].cpu().numpy()
    sim.mj_data.xfrc_applied[:] = sim.data.xfrc_applied[env_idx].cpu().numpy()
    mujoco.mj_forward(sim.mj_model, sim.mj_data)


def _configure_camera(
    viewer: mujoco.viewer.Handle,
    scene: Scene,
    robot: Entity,
    *,
    camera_body: str,
    distance: float,
    elevation: float,
    azimuth: float,
) -> None:
    if camera_body == "root":
        body_id = robot.indexing.root_body_id
    else:
        body_ids, _ = robot.find_bodies(camera_body)
        body_id = robot.indexing.bodies[body_ids[0]].id

    del scene
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING.value
    viewer.cam.trackbodyid = body_id
    viewer.cam.fixedcamid = -1
    viewer.cam.distance = distance
    viewer.cam.elevation = elevation
    viewer.cam.azimuth = azimuth


def replay_motion_npz(
    *,
    motion_file: str | Path,
    fps: float | None = None,
    device: str | None = None,
    num_envs: int = 1,
    root_body_index: int = 0,
    start_frame: int = 0,
    loop: bool = True,
    speed: float = 1.0,
    camera_body: str = "torso_link",
    camera_distance: float = 2.8,
    camera_elevation: float = -5.0,
    camera_azimuth: float = 120.0,
) -> None:
    """Replay a motion NPZ in a native MuJoCo viewer."""
    if num_envs <= 0:
        raise ValueError(f"num_envs must be positive, got {num_envs}.")
    if speed <= 0:
        raise ValueError(f"speed must be positive, got {speed}.")

    configure_torch_backends()

    device = _resolve_device(device)
    motion = MotionNpzLoader(motion_file, device=device, fps=fps)
    scene, sim = _build_replay_scene(device=device, fps=motion.fps, num_envs=num_envs)
    robot: Entity = scene["robot"]
    joint_ids, _ = _map_motion_joints(robot, motion)

    start_frame = start_frame % motion.num_frames
    frame_idx = start_frame
    frame_dt = 1.0 / motion.fps
    controls = ReplayControls(speed=speed)

    _write_motion_frame(
        frame_idx=frame_idx,
        motion=motion,
        scene=scene,
        sim=sim,
        robot=robot,
        joint_ids=joint_ids,
        root_body_index=root_body_index,
    )
    _sync_env_to_mjdata(sim)

    print(
        "[INFO]: Replay controls: Space=pause/resume, Right/.=step, "
        "R/Left=restart, +/-=speed."
    )
    print(
        f"[INFO]: Loaded {motion.num_frames} frames from {motion.motion_file} "
        f"at {motion.fps:g} FPS on {device}."
    )

    viewer = mujoco.viewer.launch_passive(
        sim.mj_model,
        sim.mj_data,
        key_callback=controls.key_callback,
        show_left_ui=False,
        show_right_ui=False,
    )
    try:
        _configure_camera(
            viewer,
            scene,
            robot,
            camera_body=camera_body,
            distance=camera_distance,
            elevation=camera_elevation,
            azimuth=camera_azimuth,
        )
        viewer.sync()

        while viewer.is_running():
            loop_start = time.perf_counter()
            paused, step_once, reset_requested, current_speed = controls.snapshot()

            if reset_requested:
                frame_idx = start_frame

            should_advance = (not paused) or step_once or reset_requested
            if should_advance:
                _write_motion_frame(
                    frame_idx=frame_idx,
                    motion=motion,
                    scene=scene,
                    sim=sim,
                    robot=robot,
                    joint_ids=joint_ids,
                    root_body_index=root_body_index,
                )
                _sync_env_to_mjdata(sim)

                if not paused or step_once:
                    frame_idx += 1
                    if frame_idx >= motion.num_frames:
                        if loop:
                            frame_idx = start_frame
                        else:
                            break

            viewer.sync()

            sleep_time = frame_dt / max(current_speed, 1.0e-6)
            elapsed = time.perf_counter() - loop_start
            if elapsed < sleep_time:
                time.sleep(sleep_time - elapsed)
    finally:
        viewer.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay an mjlab motion NPZ file.")
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Motion NPZ path. Equivalent to --motion-file.",
    )
    parser.add_argument(
        "--motion-file",
        "--motion_path",
        "--motion-path",
        dest="motion_file",
        help="Motion NPZ path.",
    )
    parser.add_argument("--fps", type=float, default=None, help="Override replay FPS.")
    parser.add_argument("--device", type=str, default=None, help="Torch/Warp device.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of env worlds.")
    parser.add_argument(
        "--root-body-index",
        type=int,
        default=0,
        help="Body index in body_* motion arrays used as the free-joint root.",
    )
    parser.add_argument("--start-frame", type=int, default=0, help="Initial frame.")
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Exit when the final frame is reached instead of looping.",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Initial speed scale.")
    parser.add_argument(
        "--camera-body",
        type=str,
        default="torso_link",
        help="Robot body tracked by the camera, or 'root'.",
    )
    parser.add_argument("--camera-distance", type=float, default=2.8)
    parser.add_argument("--camera-elevation", type=float, default=-5.0)
    parser.add_argument("--camera-azimuth", type=float, default=120.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    motion_file = args.motion_file or args.input_file
    if motion_file is None:
        raise SystemExit("Provide a motion file as input_file or --motion-file.")

    replay_motion_npz(
        motion_file=motion_file,
        fps=args.fps,
        device=args.device,
        num_envs=args.num_envs,
        root_body_index=args.root_body_index,
        start_frame=args.start_frame,
        loop=not args.no_loop,
        speed=args.speed,
        camera_body=args.camera_body,
        camera_distance=args.camera_distance,
        camera_elevation=args.camera_elevation,
        camera_azimuth=args.camera_azimuth,
    )


if __name__ == "__main__":
    main()
