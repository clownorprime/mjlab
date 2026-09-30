import mujoco
import numpy as np
import pytest
import torch

from mjlab.asset_zoo.football import BALL_RADIUS, get_ball_cfg
from mjlab.asset_zoo.robots import get_g1_robot_cfg, get_go1_robot_cfg
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg


@pytest.mark.parametrize(
    "asset_name,asset_cfg_fn",
    [
        ("G1", get_g1_robot_cfg),
        ("GO1", get_go1_robot_cfg),
        ("Ball", get_ball_cfg),
    ],
)
def test_asset_compiles_parametrized(asset_name: str, asset_cfg_fn) -> None:
    """Tests that all assets in the asset zoo compile without errors."""
    asset_cfg = asset_cfg_fn()
    assert isinstance(Entity(asset_cfg).compile(), mujoco.MjModel)


def test_ball_cfg_radius_and_initial_height() -> None:
    """Tests that the football asset uses the configured 11 cm radius."""
    ball = Entity(get_ball_cfg())
    model = ball.compile()

    geom = model.geom("ball_collision")
    np.testing.assert_allclose(geom.size[0], BALL_RADIUS)

    key = model.key("init_state")
    np.testing.assert_allclose(key.qpos[2], BALL_RADIUS)


def test_ball_reset_randomizes_xy_on_ground() -> None:
    """Tests that reset sampling keeps the ball on the ground."""
    env_cfg = ManagerBasedRlEnvCfg(
        decimation=1,
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"ball": get_ball_cfg()},
        ),
        events={
            "reset_ball": EventTermCfg(
                func=reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {
                        "x": (0.0, 1.0),
                        "y": (0.0, 1.0),
                    },
                    "velocity_range": {},
                    "asset_cfg": SceneEntityCfg("ball"),
                },
            ),
        },
    )

    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    try:
        env.reset(seed=1)
        first_pos = env.scene["ball"].data.root_link_pose_w[0, :3].clone()
        env.reset(seed=2)
        second_pos = env.scene["ball"].data.root_link_pose_w[0, :3].clone()
    finally:
        env.close()

    assert torch.all((first_pos[:2] >= 0.0) & (first_pos[:2] <= 1.0))
    assert torch.all((second_pos[:2] >= 0.0) & (second_pos[:2] <= 1.0))
    torch.testing.assert_close(first_pos[2], torch.tensor(BALL_RADIUS))
    torch.testing.assert_close(second_pos[2], torch.tensor(BALL_RADIUS))
    assert not torch.equal(first_pos[:2], second_pos[:2])
