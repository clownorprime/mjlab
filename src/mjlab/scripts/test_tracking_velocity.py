"""Measure G1 velocity tracking for fixed body-frame commands.

Run with ``uv run python -m mjlab.scripts.test_tracking_velocity``.
"""

import argparse
import csv
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import mjlab.tasks  # noqa: F401  Registers the task before loading its config.
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.torch import configure_torch_backends

TASK_ID = "Mjlab-Velocity-Flat-Unitree-G1"
DEFAULT_RUN = Path("logs/rsl_rl/g1_velocity/2026-12-10_13-02-22")
AXES = (
    ("x", "lin_vel_x", "root_link_lin_vel_b", 0, "m/s"),
    ("y", "lin_vel_y", "root_link_lin_vel_b", 1, "m/s"),
    ("z", "ang_vel_z", "root_link_ang_vel_b", 2, "rad/s"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.duration <= 0 or any(speed <= 0 for speed in args.speeds):
        parser.error("duration and speeds must be positive")
    return args


def plot_axis(
    axis: str, unit: str, speeds: list[float], rows: list[dict], path: Path
) -> None:
    fig, plots = plt.subplots(
        len(speeds), 1, figsize=(10, 2.5 * len(speeds)), sharex=True, squeeze=False
    )
    for speed, (ax,) in zip(speeds, plots, strict=True):
        trial = [row for row in rows if row["axis"] == axis and row["speed"] == speed]
        ax.plot(
            [row["time_s"] for row in trial],
            [row["command"] for row in trial],
            label="Command velocity",
            linewidth=1.5,
        )
        ax.plot(
            [row["time_s"] for row in trial],
            [row["actual"] for row in trial],
            label="Actual velocity",
            linewidth=1,
        )
        ax.set_ylabel(f"Velocity ({unit})")
        ax.set_title(f"{speed:g} {unit}", loc="left")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    plots[-1, 0].set_xlabel("Time (s)")
    fig.suptitle(f"G1 body-frame {'yaw rate' if axis == 'z' else axis + ' velocity'}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = args.checkpoint or args.run_dir / "model_29999.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir = args.output_dir or args.run_dir / "tracking_velocity"

    env_cfg = load_env_cfg(TASK_ID, play=True)
    agent_cfg = load_rl_cfg(TASK_ID)
    env_cfg.scene.num_envs = 1
    env_cfg.auto_reset = False
    command_cfg = env_cfg.commands["twist"]
    assert isinstance(command_cfg, UniformVelocityCommandCfg)
    command_cfg.resampling_time_range = (1e9, 1e9)
    command_cfg.heading_command = False
    command_cfg.ranges.heading = None
    command_cfg.rel_heading_envs = 0.0
    command_cfg.rel_standing_envs = 0.0
    command_cfg.rel_forward_envs = 0.0
    command_cfg.rel_world_envs = 0.0
    command_cfg.init_velocity_prob = 0.0
    command_cfg.debug_vis = False

    reset_base = env_cfg.events["reset_base"]
    reset_base.params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    }
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    try:
        runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
        runner.load(
            str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
        )
        policy = runner.get_inference_policy(device=device)
        command = env.command_manager.get_term("twist")
        assert isinstance(command, UniformVelocityCommand)
        robot = env.scene["robot"]
        steps = math.ceil(args.duration / env.step_dt)
        rows: list[dict] = []
        with torch.inference_mode():
            for axis, range_name, velocity_name, component, unit in AXES:
                for speed in args.speeds:
                    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
                        setattr(command.cfg.ranges, name, (0.0, 0.0))
                    setattr(command.cfg.ranges, range_name, (speed, speed))
                    obs, _ = wrapped.reset()
                    for step in range(steps):
                        commanded = command.command[0, component].item()
                        obs, _, dones, _ = wrapped.step(policy(obs))
                        actual = getattr(robot.data, velocity_name)[0, component].item()
                        rows.append(
                            {
                                "axis": axis,
                                "speed": speed,
                                "time_s": (step + 1) * env.step_dt,
                                "command": commanded,
                                "actual": actual,
                            }
                        )
                        if dones[0].item():
                            print(
                                f"{axis} {speed:g} {unit}: terminated at {rows[-1]['time_s']:.2f} s"
                            )
                            break
                    else:
                        error = (
                            sum(
                                abs(row["actual"] - row["command"])
                                for row in rows
                                if row["axis"] == axis and row["speed"] == speed
                            )
                            / steps
                        )
                        print(f"{axis} {speed:g} {unit}: MAE {error:.3f} {unit}")

        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "tracking_velocity.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        for axis, _, _, _, unit in AXES:
            plot_axis(
                axis, unit, args.speeds, rows, output_dir / f"tracking_{axis}.png"
            )
        print(f"Results saved to {output_dir.resolve()}")
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
