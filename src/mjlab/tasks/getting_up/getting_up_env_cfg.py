"""Base manager configuration for H UMAN UP style training."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.getting_up import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

GETUP_JOINTS = (r"^(?!.*wrist_(pitch|yaw|roll)_joint).*$",)


def make_gettingup_env_cfg() -> ManagerBasedRlEnvCfg:
    """Build the shared 23-DoF proprioceptive getting-up environment."""
    robot = SceneEntityCfg(
        "robot",
        joint_names=GETUP_JOINTS,
        actuator_names=list(GETUP_JOINTS),
    )
    feet_sites = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
    feet_bodies = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    )
    actor_terms = {
        "roll_pitch": ObservationTermCfg(
            func=mdp.roll_pitch,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        ),
        "ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": robot},
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": robot},
            noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }
    critic_terms = dict(actor_terms)
    critic_terms["joint_pos"] = ObservationTermCfg(
        func=mdp.joint_pos_rel, params={"asset_cfg": robot}
    )
    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=True,
            history_length=5,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=5,
        ),
    }
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=4096, extent=2.0
        ),
        observations=observations,
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=GETUP_JOINTS,
                scale=0.5,
                use_default_offset=True,
            )
        },
        rewards={
            "base_height": RewardTermCfg(
                func=mdp.base_height,
                weight=5.0,
                params={"target": 0.8, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "head_height": RewardTermCfg(
                func=mdp.head_height,
                weight=5.0,
                params={
                    "target": 1.1,
                    "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                },
            ),
            "height_increase": RewardTermCfg(
                func=mdp.height_increase,
                weight=1.0,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "uprightness": RewardTermCfg(
                func=mdp.uprightness,
                weight=0.25,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "standing_on_feet": RewardTermCfg(
                func=mdp.standing_on_feet,
                weight=2.5,
                params={"sensor_name": "feet_contact", "asset_cfg": feet_sites},
            ),
            "feet_contact_force_increase": RewardTermCfg(
                func=mdp.feet_contact_force_increase,
                weight=1.0,
                params={"sensor_name": "feet_contact"},
            ),
            "termination": RewardTermCfg(func=mdp.termination_penalty, weight=-500.0),
            "torque_limits": RewardTermCfg(
                func=mdp.torque_limit_violations,
                weight=-0.1,
                params={"asset_cfg": robot},
            ),
            "energy": RewardTermCfg(
                func=mdp.energy, weight=-1e-4, params={"asset_cfg": robot}
            ),
            "joint_acceleration": RewardTermCfg(
                func=mdp.joint_acceleration_l2,
                weight=-1e-7,
                params={"asset_cfg": robot},
            ),
            "joint_velocity": RewardTermCfg(
                func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": robot}
            ),
            "torque": RewardTermCfg(
                func=mdp.joint_torque_l2, weight=-6e-7, params={"asset_cfg": robot}
            ),
            "joint_position_error": RewardTermCfg(
                func=mdp.joint_position_error,
                weight=-0.75,
                params={"asset_cfg": robot},
            ),
            "angular_velocity": RewardTermCfg(
                func=mdp.root_angular_velocity_l2,
                weight=-0.1,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "base_velocity": RewardTermCfg(
                func=mdp.base_linear_velocity_l2,
                weight=-0.1,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "feet_slip": RewardTermCfg(
                func=mdp.feet_slip,
                weight=-1.0,
                params={"sensor_name": "feet_contact", "asset_cfg": feet_sites},
            ),
            "feet_distance": RewardTermCfg(
                func=mdp.feet_distance,
                weight=2.0,
                params={
                    "asset_cfg": feet_sites,
                    "min_distance": 0.15,
                    "max_distance": 0.5,
                },
            ),
            "feet_orientation": RewardTermCfg(
                func=mdp.feet_orientation,
                weight=-0.5,
                params={"asset_cfg": feet_bodies},
            ),
            "feet_height": RewardTermCfg(
                func=mdp.feet_height, weight=2.5, params={"asset_cfg": feet_sites}
            ),
            "soft_body_symmetry": RewardTermCfg(
                func=mdp.soft_symmetry, weight=-1.0, params={"asset_cfg": robot}
            ),
            "soft_waist_symmetry": RewardTermCfg(
                func=mdp.soft_waist_symmetry, weight=-1.0
            ),
            "joint_limit": RewardTermCfg(
                func=mdp.joint_position_limit_violations,
                weight=-5.0,
                params={"asset_cfg": robot},
            ),
            "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1),
        },
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "root_velocity": TerminationTermCfg(
                func=mdp.root_velocity_exceeded,
                params={"max_velocity": 2.0, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "root_height": TerminationTermCfg(
                func=mdp.root_height_out_of_bounds,
                params={
                    "min_height": 0.0,
                    "max_height": 1.2,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
        },
        curriculum={},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="torso_link",
            distance=3.0,
        ),
        sim=SimulationCfg(
            mujoco=MujocoCfg(timestep=0.002, iterations=10, ls_iterations=20)
        ),
        decimation=5,
        episode_length_s=10.0,
    )
