"""Unitree G1 flat tracking environment configurations."""

import math

import mujoco

from mjlab.asset_zoo.football import BALL_RADIUS, get_ball_cfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.config.g1.env_cfgs import (
    unitree_g1_flat_multi_motion_tracking_env_cfg,
)
from mjlab.tasks.tracking.mdp import (
    MultiMotionCommandCfg,
    MultiMotionSoccerAndGoalCommandCfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise


def _add_goal_entities(cfg: ManagerBasedRlEnvCfg) -> None:
    """Add a movable, visual-only soccer goal frame to the scene."""

    def goal_spec() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="goal")

        rgba = (1.0, 1.0, 1.0, 1.0)
        radius = 0.04
        width = 2.0
        height = 1.0

        for name, x in (("left_post", -width / 2), ("right_post", width / 2)):
            body.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=(radius, height / 2),
                pos=(x, 0.0, height / 2),
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )
        body.add_geom(
            name="crossbar",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=(radius, width / 2),
            pos=(0.0, 0.0, height),
            quat=(0.70710678, 0.0, 0.70710678, 0.0),
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )
        return spec

    cfg.scene.entities["goal"] = EntityCfg(
        # Lift the capsule bottoms to the ground plane. Fixed-base entities are
        # automatically wrapped as mocap bodies by Entity.
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.04)),
        spec_fn=goal_spec,
    )
    cfg.events["reset_goal"] = EventTermCfg(
        mode="reset",
        func=mdp.reset_root_state_uniform,
        params={
            "asset_cfg": SceneEntityCfg("goal"),
            "pose_range": {},
            "velocity_range": {},
        },
    )


def _add_ball_observations(cfg: ManagerBasedRlEnvCfg, has_ball: bool) -> None:
    for group_name in ("actor", "critic"):
        cfg.observations[group_name].terms.update(
            {
                "ball_pos_b": ObservationTermCfg(
                    func=mdp.ball_pos_b,
                    params={"has_ball": has_ball, "ball_name": "ball"},
                    noise=Unoise(n_min=-0.05, n_max=0.05),
                ),
                "ball_lin_b": ObservationTermCfg(
                    func=mdp.ball_lin_vel_b,
                    params={"has_ball": has_ball, "ball_name": "ball"},
                    noise=Unoise(n_min=-0.05, n_max=0.05),
                ),
                "has_ball": ObservationTermCfg(
                    func=mdp.ball_mask,
                    params={"has_ball": has_ball},
                ),
            }
        )


def _add_ball_events(cfg: ManagerBasedRlEnvCfg) -> None:
    """Add domain randomization for the ball friction coefficients."""
    cfg.events.update(
        {
            # The ball uses condim=6, so all three MuJoCo friction
            # coefficients are active and randomized independently.
            "ball_friction_slide": EventTermCfg(
                mode="startup",
                func=dr.geom_friction,
                params={
                    "asset_cfg": SceneEntityCfg("ball", geom_names="ball_collision"),
                    "operation": "abs",
                    "axes": [0],
                    "ranges": (0.4, 1.2),
                    "shared_random": True,
                },
            ),
            "ball_friction_spin": EventTermCfg(
                mode="startup",
                func=dr.geom_friction,
                params={
                    "asset_cfg": SceneEntityCfg("ball", geom_names="ball_collision"),
                    "operation": "abs",
                    "distribution": "log_uniform",
                    "axes": [1],
                    "ranges": (1e-4, 2e-2),
                    "shared_random": True,
                },
            ),
            "ball_friction_roll": EventTermCfg(
                mode="startup",
                func=dr.geom_friction,
                params={
                    "asset_cfg": SceneEntityCfg("ball", geom_names="ball_collision"),
                    "operation": "abs",
                    "distribution": "log_uniform",
                    "axes": [2],
                    "ranges": (1e-5, 5e-3),
                    "shared_random": True,
                },
            ),
        }
    )


def _add_ball_entities(
    cfg: ManagerBasedRlEnvCfg,
) -> None:
    cfg.scene.entities["ball"] = get_ball_cfg()

    # ``env_origins`` is available only after the scene is built.  Reset events
    # sample local offsets and add the corresponding environment origin.
    cfg.events["reset_ball"] = EventTermCfg(
        mode="reset",
        func=mdp.reset_root_state_uniform,
        params={
            "asset_cfg": SceneEntityCfg("ball"),
            "pose_range": {},
            "velocity_range": {},
        },
    )

    # Measure the net contact force acting on the ball.  This is a privileged
    # simulation signal used by the kick-contact rewards; it is not added to
    # the policy observations.
    ball_contact_sensor = ContactSensorCfg(
        name="soccer_ball_contact",
        primary=ContactMatch(
            mode="geom",
            pattern="ball_collision",
            entity="ball",
        ),
        fields=("found", "force"),
        reduce="netforce",
        history_length=4,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (ball_contact_sensor,)


def _add_ball_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    foot_cfg = SceneEntityCfg(
        "robot",
        body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
    )
    cfg.rewards["motion_global_root_pos"].weight = 0
    cfg.rewards["motion_global_root_ori"].weight = 0.5
    cfg.rewards["motion_body_pos"].weight = 0.8
    cfg.rewards["motion_body_ori"].weight = 0.8
    cfg.rewards["motion_body_lin_vel"].weight = 0.8
    cfg.rewards["motion_body_ang_vel"].weight = 0.8

    cfg.rewards["foot_pos"] = RewardTermCfg(
        func=mdp.motion_relative_foot_position_error_exp,
        weight=1.0,
        params={
            "command_name": "motion",
            "std": 0.3,
            "foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link"),
        },
    )

    cfg.rewards["target_point_proximity"] = RewardTermCfg(
        func=mdp.target_point_proximity,
        weight=1.0,
        params={"command_name": "motion", "std": 4.0},
    )

    cfg.rewards["target_point_contact"] = RewardTermCfg(
        func=mdp.target_point_contact,
        weight=50,
        params={
            "command_name": "motion",
            "ball_sensor_name": "soccer_ball_contact",
            "horizontal_force_threshold": 10,
            "foot_cfg": foot_cfg,
        },
    )

    cfg.rewards["ball_speed_reward"] = RewardTermCfg(
        func=mdp.ball_speed_reward,
        weight=10.0,
        params={
            "command_name": "motion",
            "std": 1.2,
            "velocity_threshold": 0.5,
            "ball_sensor_name": "soccer_ball_contact",
            "horizontal_force_threshold": 10,
            "foot_cfg": foot_cfg,
        },
    )

    cfg.rewards["ball_z_speed_penalty_reward"] = RewardTermCfg(
        func=mdp.ball_z_speed_penalty_reward,
        weight=-1.0,
        params={
            "command_name": "motion",
            "std": 3,
            "velocity_threshold": 0.5,
        },
    )
    cfg.rewards["sideways_kick"] = RewardTermCfg(
        func=mdp.sideways_kick,
        weight=50.0,
        params={
            "command_name": "motion",
            "ball_sensor_name": "soccer_ball_contact",
            "horizontal_force_threshold": 10,
            "foot_cfg": foot_cfg,
        },
    )
    cfg.rewards["ball_velocity_direction_alignment"] = RewardTermCfg(
        func=mdp.ball_velocity_direction_alignment,
        weight=30.0,
        params={
            "command_name": "motion",
            "std": 0.8,
            "velocity_threshold": 0.5,
            "ball_sensor_name": "soccer_ball_contact",
            "horizontal_force_threshold": 10,
            "foot_cfg": foot_cfg,
        },
    )


def _add_soccer_regularization(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="undesired_contacts",
            primary=ContactMatch(
                mode="body",
                pattern=(
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)"
                    r"(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ),
                entity="robot",
            ),
            fields=("force",),
            reduce="maxforce",
        ),
    )
    foot_cfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    )
    cfg.rewards["action_rate_l2"].func = mdp.action_rate_l2_clip
    cfg.rewards["undesired_contacts"] = RewardTermCfg(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={"sensor_name": "undesired_contacts", "force_threshold": 1.0},
    )
    cfg.rewards["foot_distance"] = RewardTermCfg(
        func=mdp.foot_distance,
        weight=0.2,
        params={"foot_cfg": foot_cfg, "threshold": 0.24, "std": 0.5},
    )
    cfg.rewards["waist_action_rate_l2"] = RewardTermCfg(
        func=mdp.waist_action_rate_l2_clip,
        weight=-0.25,
        params={
            "joint_names": (
                "waist_yaw_joint",
                "waist_roll_joint",
                "waist_pitch_joint",
            )
        },
    )
    cfg.rewards["pelvis_orientation"] = RewardTermCfg(
        func=mdp.pelvis_orientation,
        weight=-1.0,
        params={"pelvis_cfg": SceneEntityCfg("robot", body_names=("pelvis",))},
    )


def _add_goal_observations(cfg: ManagerBasedRlEnvCfg, has_goal: bool) -> None:
    for group_name in ("actor", "critic"):
        cfg.observations[group_name].terms["goal_pos_b"] = ObservationTermCfg(
            func=mdp.goal_pos_b,
            params={"goal_name": "goal", "has_goal": has_goal},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )


def unitree_g1_flat_soccer_stage_i_tracking_env_cfg(
    has_state_estimation: bool = True,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Learn kicking reference motions without ball interaction."""
    cfg = unitree_g1_flat_multi_motion_tracking_env_cfg(
        has_state_estimation=has_state_estimation,
        play=play,
        motion_command_cfg_type=MultiMotionCommandCfg,
    )
    _add_ball_observations(cfg, has_ball=False)
    _add_goal_observations(cfg, has_goal=False)
    return cfg


def unitree_g1_flat_soccer_stage_ii_tracking_env_cfg(
    has_state_estimation: bool = True,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Train target-conditioned shooting with an initially stationary ball."""
    cfg = unitree_g1_flat_multi_motion_tracking_env_cfg(
        has_state_estimation=has_state_estimation,
        play=play,
        motion_command_cfg_type=MultiMotionSoccerAndGoalCommandCfg,
    )
    motion_cfg = cfg.commands["motion"]
    assert isinstance(motion_cfg, MultiMotionSoccerAndGoalCommandCfg)
    motion_cfg.curve_offset_range = {
        "radius": (-0.18, 0.18),
        "arc_angle": math.pi / 9,
        "height": BALL_RADIUS,
    }
    motion_cfg.enable_soccer_ball_init_vel = False
    motion_cfg.soccer_ball_init_lin_vel_range = {
        "x": (-0.3, 0.3),
        "y": (-0.3, 0.3),
        "z": (0.0, 0.0),
    }

    _add_ball_entities(cfg)
    _add_ball_events(cfg)
    _add_ball_rewards(cfg)
    _add_soccer_regularization(cfg)
    _add_ball_observations(cfg, has_ball=True)
    _add_goal_entities(cfg)
    # The command samples the goal; an independent reset event could overwrite it.
    cfg.events.pop("reset_goal", None)
    _add_goal_observations(cfg, has_goal=True)
    return cfg


def unitree_g1_flat_soccer_stage_iii_tracking_env_cfg(
    has_state_estimation: bool = True,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Continue stage II training with small randomized ball initial velocities."""
    cfg = unitree_g1_flat_soccer_stage_ii_tracking_env_cfg(
        has_state_estimation=has_state_estimation, play=play
    )
    motion_cfg = cfg.commands["motion"]
    assert isinstance(motion_cfg, MultiMotionSoccerAndGoalCommandCfg)
    motion_cfg.enable_soccer_ball_init_vel = True
    return cfg
