from dataclasses import replace

from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.getting_up import mdp
from mjlab.tasks.getting_up.getting_up_env_cfg import make_gettingup_env_cfg


def _configure(play: bool, stage_ii: bool) -> ManagerBasedRlEnvCfg:
    cfg = make_gettingup_env_cfg()
    robot = get_g1_robot_cfg()
    robot.init_state = replace(
        robot.init_state, pos=(0.0, 0.0, 0.30), rot=(0.0, 1.0, 0.0, 0.0)
    )
    cfg.scene.entities = {"robot": robot}
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="feet_contact",
            primary=ContactMatch(
                mode="subtree",
                pattern=r"^(left|right)_ankle_roll_link$",
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
    )
    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.scale = G1_ACTION_SCALE
    if stage_ii:
        cfg.rewards["joint_velocity"] = RewardTermCfg(
            func=mdp.joint_vel_l2,
            weight=-1e-3,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=(r"^(?!.*wrist_(pitch|yaw|roll)_joint).*$",)
                )
            },
        )
        cfg.rewards["root_velocity"] = RewardTermCfg(
            func=mdp.root_velocity_l2,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        cfg.rewards["feet_force_increase"] = RewardTermCfg(
            func=mdp.feet_contact_force_increase,
            weight=1.0,
            params={"sensor_name": "feet_contact"},
        )
        cfg.observations["actor"].enable_corruption = True
    if play:
        cfg.episode_length_s = 1e9
        cfg.observations["actor"].enable_corruption = False
    return cfg


def unitree_g1_getup_stage_i_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _configure(play, stage_ii=False)


def unitree_g1_getup_stage_ii_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _configure(play, stage_ii=True)
