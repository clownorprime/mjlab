"""Play a trained multi-motion soccer tracking policy."""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro

import mjlab  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MultiMotionSoccerCommandCfg
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.viser.viewer import CheckpointManager, format_time_ago


def get_motion_files(motion_path: str) -> list[str]:
    path = Path(motion_path)
    if path.is_file():
        return [str(path)]
    if path.is_dir():
        files = sorted(glob.glob(str(path / "*.npz")))
        if not files:
            raise ValueError(f"No .npz files found in directory: {path}")
        return files
    raise ValueError(f"Invalid motion path: {path}")


@dataclass(frozen=True)
class SoccerPlayConfig:
    checkpoint_file: str | None = None
    wandb_run_path: str | None = None
    wandb_checkpoint_name: str | None = None
    motion_path: str | None = None
    device: str | None = None
    num_envs: int = 1
    viewer: Literal["auto", "native", "viser"] = "auto"
    log_root: str = "logs/rsl_rl"


def run_soccer_play(task_id: str, cfg: SoccerPlayConfig) -> None:
    configure_torch_backends()
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_rl_cfg(task_id)
    motion_cfg = env_cfg.commands.get("motion")
    if not isinstance(motion_cfg, MultiMotionSoccerCommandCfg):
        raise ValueError(
            f"Task {task_id} is not configured with MultiMotionSoccerCommandCfg"
        )
    if cfg.motion_path is None:
        raise ValueError("Soccer playback requires --motion-path")

    motion_files = get_motion_files(cfg.motion_path)
    motion_cfg.set_motion_files(motion_files)
    motion_cfg.pose_range = {}
    motion_cfg.velocity_range = {}
    motion_cfg.joint_position_range = (0.0, 0.0)
    motion_cfg.sampling_mode = "uniform"
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.curriculum = {}

    checkpoint: Path | None = None
    if cfg.checkpoint_file is not None:
        checkpoint = Path(cfg.checkpoint_file)
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
    elif cfg.wandb_run_path is None:
        raise ValueError("Provide --checkpoint-file or --wandb-run-path")

    log_dir = checkpoint.parent if checkpoint is not None else None
    if checkpoint is None:
        assert cfg.wandb_run_path is not None
        log_root = (Path(cfg.log_root) / agent_cfg.experiment_name).resolve()
        checkpoint, _ = get_wandb_checkpoint_path(
            log_root, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
        )
        log_dir = checkpoint.parent

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    # Force the command's reset path after scene initialization so the ball is
    # placed from the selected motion's actual final frame.
    env.reset()
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
        str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)

    checkpoint_manager = None
    if log_dir is not None:
        checkpoint_dir = log_dir

        def reload_policy(path: str):
            runner.load(
                path, load_cfg={"actor": True}, strict=True, map_location=device
            )
            return runner.get_inference_policy(device=device)

        def available_checkpoints() -> list[tuple[str, str]]:
            entries = []
            for path in checkpoint_dir.glob("model_*.pt"):
                entries.append((path.name, format_time_ago(0)))
            return sorted(entries)

        checkpoint_manager = CheckpointManager(
            current_name=checkpoint.name,
            fetch_available=available_checkpoints,
            load_checkpoint=lambda name: reload_policy(str(checkpoint_dir / name)),
        )

    if cfg.viewer == "auto":
        viewer_kind = "native" if os.environ.get("DISPLAY") else "viser"
    else:
        viewer_kind = cfg.viewer
    if viewer_kind == "native":
        NativeMujocoViewer(env, policy).run()
    else:
        ViserPlayViewer(env, policy, checkpoint_manager=checkpoint_manager).run()
    env.close()


def main() -> None:
    import mjlab.tasks  # noqa: F401

    chosen_task, remaining = tyro.cli(
        tyro.extras.literal_type_from_choices(list_tasks()),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )
    args = tyro.cli(
        SoccerPlayConfig,
        args=remaining,
        default=SoccerPlayConfig(),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )
    run_soccer_play(chosen_task, args)


if __name__ == "__main__":
    main()
