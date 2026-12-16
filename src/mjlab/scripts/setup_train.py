"""Train the G1 setup policy: uv run -m mjlab.scripts.setup_train --help."""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import tyro

from mjlab.tasks.setup import TASK_ID
from mjlab.tasks.setup.buffers import CacheMode
from mjlab.tasks.setup.env import SetupEnv, SetupOptions
from mjlab.tasks.setup.env_cfg import setup_env_cfg
from mjlab.tasks.setup.rl import SetupOnPolicyRunner, SetupVecEnvWrapper
from mjlab.tasks.setup.rl_cfg import unitree_setup_ppo_runner_cfg
from mjlab.tasks.setup.viewer import TrainingViewer, ViewerMode


@dataclass
class SetupTrainConfig:
    """CLI overrides for the dedicated hybrid-action setup runner."""

    num_envs: int = 16
    iterations: int = unitree_setup_ppo_runner_cfg().max_iterations
    device: str = "cuda:0"
    seed: int = 42
    viewer: ViewerMode = "none"
    viewer_fps: float = 30.0
    viewer_port: int = 8080
    log_dir: str | None = None
    resume: str | None = None
    save_interval: int = unitree_setup_ppo_runner_cfg().save_interval
    learning_rate: float = unitree_setup_ppo_runner_cfg().algorithm.learning_rate
    gamma: float = unitree_setup_ppo_runner_cfg().algorithm.gamma
    lam: float = unitree_setup_ppo_runner_cfg().algorithm.lam
    epochs: int = unitree_setup_ppo_runner_cfg().algorithm.num_learning_epochs
    minibatch_size: int = 1024
    entropy_coef: float = unitree_setup_ppo_runner_cfg().algorithm.entropy_coef
    num_steps_per_env: int = unitree_setup_ppo_runner_cfg().num_steps_per_env
    cache_capacity: int = 8
    cache_mode: CacheMode = "adaptive"
    options: SetupOptions = field(default_factory=SetupOptions)


def train(cfg: SetupTrainConfig):
    if (
        min(
            cfg.num_envs,
            cfg.iterations,
            cfg.save_interval,
            cfg.num_steps_per_env,
            cfg.minibatch_size,
        )
        < 1
    ):
        raise ValueError(
            "Environment, rollout, batch and iteration sizes must be positive"
        )
    if cfg.viewer_fps <= 0:
        raise ValueError("viewer_fps must be positive")
    if cfg.resume is not None and not Path(cfg.resume).is_file():
        raise FileNotFoundError(f"Setup checkpoint not found: {cfg.resume}")
    torch.manual_seed(cfg.seed)
    env_cfg = setup_env_cfg()
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    log_dir = Path(
        cfg.log_dir or f"logs/rsl_rl/setup/{datetime.now():%Y-%m-%d_%H-%M-%S}"
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(
        json.dumps({"task": TASK_ID, **asdict(cfg)}, indent=2)
    )
    print(
        f"[setup] num_envs={cfg.num_envs} device={cfg.device} viewer={cfg.viewer} "
        f"log_dir={log_dir}",
        flush=True,
    )
    print("[setup] loading frozen actors and initializing simulation", flush=True)
    env = SetupEnv(env_cfg, cfg.device, cfg.options)
    print(
        f"[setup] simulation ready; velocity/kick policies use batched Torch on {cfg.device}",
        flush=True,
    )
    viewer = None
    try:
        wrapped_env = SetupVecEnvWrapper(
            env, cfg.cache_capacity, cfg.cache_mode, cfg.num_steps_per_env
        )
        rl_cfg = unitree_setup_ppo_runner_cfg()
        rl_cfg.num_steps_per_env = cfg.num_steps_per_env
        rl_cfg.save_interval = cfg.save_interval
        rl_cfg.algorithm.learning_rate = cfg.learning_rate
        rl_cfg.algorithm.gamma = cfg.gamma
        rl_cfg.algorithm.lam = cfg.lam
        rl_cfg.algorithm.num_learning_epochs = cfg.epochs
        rl_cfg.algorithm.entropy_coef = cfg.entropy_coef
        rl_cfg.algorithm.num_mini_batches = max(
            1, cfg.num_steps_per_env * cfg.num_envs // cfg.minibatch_size
        )
        runner = SetupOnPolicyRunner(
            wrapped_env, asdict(rl_cfg), str(log_dir), cfg.device
        )
        if cfg.resume is not None:
            runner.load(cfg.resume, map_location=cfg.device)
            print(
                f"[setup] resumed from {cfg.resume} "
                f"at iteration {runner.current_learning_iteration}",
                flush=True,
            )
        if cfg.viewer != "none":
            viewer = TrainingViewer(env, cfg.viewer, cfg.viewer_fps, cfg.viewer_port)
            wrapped_env.on_step = viewer.update
        runner.learn(cfg.iterations)
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


def main():
    train(tyro.cli(SetupTrainConfig))


if __name__ == "__main__":
    main()
