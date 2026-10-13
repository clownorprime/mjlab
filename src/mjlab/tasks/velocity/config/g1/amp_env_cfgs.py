"""Unitree G1 flat terrain velocity task with AMP observations."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from .env_cfgs import unitree_g1_flat_env_cfg

# Keep this order identical to the body_names passed to AMPLoader.
AMP_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
AMP_ANCHOR_NAME = "torso_link"


def _amp_term(func) -> ObservationTermCfg:
    return ObservationTermCfg(
        func=func,
        params={
            "anchor_cfg": SceneEntityCfg("robot", body_names=(AMP_ANCHOR_NAME,)),
            "body_cfg": SceneEntityCfg(
                "robot", body_names=AMP_BODY_NAMES, preserve_order=True
            ),
        },
    )


def unitree_g1_flat_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_env_cfg(play=play)
    cfg.observations["amp"] = ObservationGroupCfg(
        terms={
            "body_pos_b": _amp_term(mdp.robot_body_pos_b),
            "body_ori_b": _amp_term(mdp.robot_body_ori_b),
            "body_lin_vel_b": _amp_term(mdp.robot_body_lin_vel_b),
            "body_ang_vel_b": _amp_term(mdp.robot_body_ang_vel_b),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg
