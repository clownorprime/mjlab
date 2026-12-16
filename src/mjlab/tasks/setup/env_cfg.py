"""G1 velocity → setup → kick configuration using stage III kick rewards."""

from dataclasses import fields
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.setup.command import SetupCommandCfg
from mjlab.tasks.setup.observations import approach_velocity, setup_time
from mjlab.tasks.setup.rewards import fallen
from mjlab.tasks.tracking.config.g1.soccer_flat_env_cfg import (
    unitree_g1_flat_soccer_stage_iii_tracking_env_cfg,
)
from mjlab.tasks.tracking.mdp import projected_gravity
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

REPO_ROOT = Path(__file__).resolve().parents[4]


def setup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_soccer_stage_iii_tracking_env_cfg(play=play)
    source = cfg.commands["motion"]
    cfg.commands["motion"] = SetupCommandCfg(
        **{f.name: getattr(source, f.name) for f in fields(source)}
    )
    command = cfg.commands["motion"]
    assert isinstance(command, SetupCommandCfg)
    command.set_motion_files(
        [
            str(p)
            for p in sorted((REPO_ROOT / "motions/mjlab-soccer-standard").glob("*.npz"))
        ]
    )
    command.debug_vis = False
    cfg.scene.num_envs = 16
    cfg.episode_length_s = 60
    cfg.auto_reset = True
    cfg.events.pop("push_robot", None)
    cfg.events.pop("reset_ball", None)
    cfg.events.pop("reset_goal", None)
    cfg.curriculum = {}
    cfg.metrics = {}
    cfg.terminations = {"fallen": TerminationTermCfg(func=fallen)}
    cfg.observations["actor"].enable_corruption = False
    terms = dict(cfg.observations["actor"].terms)
    terms["gravity"] = ObservationTermCfg(func=projected_gravity)
    terms["setup_time"] = ObservationTermCfg(func=setup_time)
    cfg.observations["setup"] = ObservationGroupCfg(
        terms=terms,
        concatenate_terms=True,
        enable_corruption=False,
    )
    velocity_cfg = unitree_g1_flat_env_cfg(play=True)
    velocity_terms = dict(velocity_cfg.observations["actor"].terms)
    velocity_terms["command"] = ObservationTermCfg(func=approach_velocity)
    cfg.observations["velocity"] = ObservationGroupCfg(
        terms=velocity_terms,
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
