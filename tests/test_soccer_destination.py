"""Target-conditioned soccer with stationary and moving initial balls."""

from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.setup.env_cfg import REPO_ROOT
from mjlab.tasks.tracking.config.g1.soccer_flat_env_cfg import (
    unitree_g1_flat_soccer_stage_i_tracking_env_cfg,
    unitree_g1_flat_soccer_stage_ii_tracking_env_cfg,
    unitree_g1_flat_soccer_stage_iii_tracking_env_cfg,
)
from mjlab.tasks.tracking.mdp import rewards
from mjlab.tasks.tracking.mdp.commands_multi_motion import MultiMotionCommandCfg
from mjlab.tasks.tracking.mdp.commands_multi_motion_soccer_and_goal import (
    MotionSoccerAndGoalCommand,
    MultiMotionSoccerAndGoalCommandCfg,
)
from mjlab.tasks.tracking.mdp.observations import goal_pos_b
from mjlab.utils.lab_api.math import quat_apply_inverse


@pytest.mark.parametrize("play", [False, True])
@pytest.mark.parametrize("has_state_estimation", [False, True])
def test_stages_progress_from_motion_to_stationary_and_moving_balls(
    play, has_state_estimation
):
    cfg = unitree_g1_flat_soccer_stage_iii_tracking_env_cfg(
        play=play, has_state_estimation=has_state_estimation
    )
    stage_ii = unitree_g1_flat_soccer_stage_ii_tracking_env_cfg(
        play=play, has_state_estimation=has_state_estimation
    )
    command = cfg.commands["motion"]
    assert isinstance(command, MultiMotionSoccerAndGoalCommandCfg)
    assert command.enable_soccer_ball_init_vel is True
    assert stage_ii.commands["motion"] == replace(
        command, enable_soccer_ball_init_vel=False
    )
    assert cfg.observations == stage_ii.observations
    assert cfg.rewards == stage_ii.rewards
    assert cfg.events == stage_ii.events
    assert cfg.terminations == stage_ii.terminations
    stage_i = unitree_g1_flat_soccer_stage_i_tracking_env_cfg(
        play=play, has_state_estimation=has_state_estimation
    )
    assert type(stage_i.commands["motion"]) is MultiMotionCommandCfg
    assert set(stage_i.scene.entities) == {"robot"}
    assert "ball_speed_reward" not in stage_i.rewards
    assert "ball_velocity_direction_alignment" not in stage_i.rewards
    for group in ("actor", "critic"):
        assert tuple(stage_i.observations[group].terms) == tuple(
            cfg.observations[group].terms
        )
        assert not stage_i.observations[group].terms["has_ball"].params["has_ball"]
        assert not stage_i.observations[group].terms["goal_pos_b"].params["has_goal"]
    assert (
        command.goal_center_range
        == MultiMotionSoccerAndGoalCommandCfg.__dataclass_fields__[
            "goal_center_range"
        ].default
    )
    assert "goal" in cfg.scene.entities
    assert "goal_proximity" not in cfg.rewards
    assert "ball_velocity_direction_alignment" in cfg.rewards
    assert cfg.rewards["sideways_kick"].weight == 50.0
    assert cfg.observations["actor"].terms["goal_pos_b"].params["has_goal"]
    assert cfg.observations["critic"].terms["goal_pos_b"].params["has_goal"]


def test_soccer_regularization_is_only_added_after_stage_i():
    stage_i = unitree_g1_flat_soccer_stage_i_tracking_env_cfg()
    stage_ii = unitree_g1_flat_soccer_stage_ii_tracking_env_cfg()
    stage_iii = unitree_g1_flat_soccer_stage_iii_tracking_env_cfg()
    expected = {
        "action_rate_l2": -0.1,
        "joint_limit": -10.0,
        "undesired_contacts": -0.1,
        "foot_distance": 0.2,
        "waist_action_rate_l2": -0.25,
        "pelvis_orientation": -1.0,
    }
    for name, weight in expected.items():
        assert stage_ii.rewards[name].weight == weight
        assert stage_iii.rewards[name].weight == weight
    for name in expected.keys() - {"action_rate_l2", "joint_limit"}:
        assert name not in stage_i.rewards
    assert "undesired_contacts" not in {
        sensor.name for sensor in stage_i.scene.sensors or ()
    }


def test_soccer_regularization_rewards_compute_after_step():
    cfg = unitree_g1_flat_soccer_stage_ii_tracking_env_cfg(play=True)
    cfg.scene.num_envs = 2
    command_cfg = cast(MultiMotionSoccerAndGoalCommandCfg, cfg.commands["motion"])
    command_cfg.set_motion_files(
        [
            str(p)
            for p in sorted((REPO_ROOT / "motions/mjlab-soccer-standard").glob("*.npz"))
        ]
    )
    env = ManagerBasedRlEnv(cfg, device=get_test_device())
    try:
        env.reset()
        env.step(
            torch.zeros((2, env.action_manager.total_action_dim), device=env.device)
        )
        for name in (
            "undesired_contacts",
            "foot_distance",
            "waist_action_rate_l2",
            "pelvis_orientation",
        ):
            value = cfg.rewards[name].func(env, **cfg.rewards[name].params)
            assert value.shape == (2,)
            assert torch.isfinite(value).all()
    finally:
        env.close()


@pytest.mark.parametrize("moving_ball", [False, True])
def test_sampled_destination_matches_observation_reward_and_success(moving_ball):
    factory = (
        unitree_g1_flat_soccer_stage_iii_tracking_env_cfg
        if moving_ball
        else unitree_g1_flat_soccer_stage_ii_tracking_env_cfg
    )
    cfg = factory(play=True)
    cfg.scene.num_envs = 2
    command_cfg = cast(MultiMotionSoccerAndGoalCommandCfg, cfg.commands["motion"])
    command_cfg.set_motion_files(
        [
            str(p)
            for p in sorted((REPO_ROOT / "motions/mjlab-soccer-standard").glob("*.npz"))
        ]
    )
    command_cfg.goal_center_range = ((6.0, 6.0), (1.0, 1.0))
    env = ManagerBasedRlEnv(cfg, device=get_test_device())
    try:
        env.reset()
        velocity = env.scene["ball"].data.root_link_vel_w[:, :3]
        if moving_ball:
            assert velocity[:, :2].abs().max() <= 0.3
            assert velocity[:, :2].norm(dim=-1).min() > 0
            torch.testing.assert_close(velocity[:, 2], torch.zeros_like(velocity[:, 2]))
        else:
            torch.testing.assert_close(velocity, torch.zeros_like(velocity))
        c = cast(MotionSoccerAndGoalCommand, env.command_manager.get_term("motion"))
        goal = env.scene["goal"].data.root_link_pos_w.clone()
        torch.testing.assert_close(
            c.target_destination_pos, goal - env.scene.env_origins
        )
        robot = env.scene["robot"].data
        expected = quat_apply_inverse(
            robot.root_link_quat_w, goal - robot.root_link_pos_w
        )
        torch.testing.assert_close(goal_pos_b(env, has_goal=True), expected)
        assert c.target_destination_pos[:, :2].norm(dim=-1).min() > 1
        saved = c.target_destination_pos[1].clone()
        env.reset(env_ids=torch.tensor([0], device=env.device))
        torch.testing.assert_close(c.target_destination_pos[1], saved)
        ball = env.scene["ball"]
        state = ball.data.default_root_state.clone()
        state[:, :3] = env.scene["goal"].data.root_link_pos_w
        ball.write_root_state_to_sim(state)
        env.sim.forward()
        c._update_metrics()
        torch.testing.assert_close(
            c.score_goal_success, torch.ones(2, device=env.device)
        )
    finally:
        env.close()


def test_ball_direction_reward_points_at_destination_not_environment_origin(
    monkeypatch,
):
    c = SimpleNamespace(
        target_destination_pos=torch.tensor([[6.0, 2.0, 0.0]]),
        initial_target_point_pos=torch.tensor([[1.0, 2.0, 0.0]]),
        metrics={},
    )
    tracker = SimpleNamespace(
        detect=lambda *args: SimpleNamespace(new_contact=torch.tensor([True])),
        resolve_contact_foot=lambda *args: SimpleNamespace(
            env_ids=torch.tensor([0]),
            sides=torch.tensor([0]),
            expected=torch.tensor([0]),
        ),
    )
    monkeypatch.setattr(rewards, "_get_kick_tracker", lambda command: tracker)
    velocity = torch.tensor([[1.0, 0.0, 0.0]])
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        command_manager=SimpleNamespace(get_term=lambda name: c),
        scene={"ball": SimpleNamespace(data=SimpleNamespace(root_link_vel_w=velocity))},
    )
    aligned = rewards.ball_velocity_direction_alignment(
        cast(ManagerBasedRlEnv, env), "motion", 0.8, foot_cfg=SceneEntityCfg("robot")
    )
    torch.testing.assert_close(aligned, torch.ones(1))
    velocity[:, 0] = -1
    opposite = rewards.ball_velocity_direction_alignment(
        cast(ManagerBasedRlEnv, env), "motion", 0.8, foot_cfg=SceneEntityCfg("robot")
    )
    assert opposite.item() < 1e-5
    c.target_destination_pos[:, 0] = -4.0
    redirected = rewards.ball_velocity_direction_alignment(
        cast(ManagerBasedRlEnv, env), "motion", 0.8, foot_cfg=SceneEntityCfg("robot")
    )
    torch.testing.assert_close(redirected, torch.ones(1))


def test_sideways_kick_rewards_expected_lateral_foot_swing(monkeypatch):
    command = SimpleNamespace(
        robot=SimpleNamespace(
            data=SimpleNamespace(
                body_link_lin_vel_w=torch.tensor([[[0.0, -1.0, 0.0]]]),
                body_link_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
            )
        ),
    )
    contact = SimpleNamespace(
        env_ids=torch.tensor([0]),
        body_indices=torch.tensor([0]),
        sides=torch.tensor([0]),
        expected=torch.tensor([0]),
    )
    event = SimpleNamespace(new_contact=torch.tensor([True]))
    tracker = SimpleNamespace(
        detect=lambda *args: event,
        resolve_contact_foot=lambda *args: contact,
    )
    monkeypatch.setattr(rewards, "_get_kick_tracker", lambda command: tracker)
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        command_manager=SimpleNamespace(get_term=lambda name: command),
    )
    foot_cfg = SceneEntityCfg("robot")

    left_swing = rewards.sideways_kick(cast(ManagerBasedRlEnv, env), foot_cfg=foot_cfg)
    torch.testing.assert_close(left_swing, torch.ones(1))

    command.robot.data.body_link_lin_vel_w[..., 1] = 1.0
    wrong_direction = rewards.sideways_kick(
        cast(ManagerBasedRlEnv, env), foot_cfg=foot_cfg
    )
    torch.testing.assert_close(wrong_direction, torch.zeros(1))

    contact.sides[:] = 1
    contact.expected[:] = 1
    right_swing = rewards.sideways_kick(cast(ManagerBasedRlEnv, env), foot_cfg=foot_cfg)
    torch.testing.assert_close(right_swing, torch.ones(1))

    contact.sides[:] = 0
    wrong_foot = rewards.sideways_kick(cast(ManagerBasedRlEnv, env), foot_cfg=foot_cfg)
    torch.testing.assert_close(wrong_foot, torch.zeros(1))

    event.new_contact[:] = False
    no_contact = rewards.sideways_kick(cast(ManagerBasedRlEnv, env), foot_cfg=foot_cfg)
    torch.testing.assert_close(no_contact, torch.zeros(1))
