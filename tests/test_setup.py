"""Regression tests for hybrid actions and delayed frozen-policy credit."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import pytest
import torch
import tyro
from conftest import get_test_device
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
from torch import nn

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.scripts.setup_train import SetupTrainConfig
from mjlab.tasks.registry import list_tasks, load_rl_cfg
from mjlab.tasks.setup import TASK_ID
from mjlab.tasks.setup.buffers import SetupStartStateCache
from mjlab.tasks.setup.command import KICK, SETUP, VELOCITY, select_motion
from mjlab.tasks.setup.env import SetupEnv, SetupOptions
from mjlab.tasks.setup.env_cfg import (
    REPO_ROOT,
    joint_target_continuity,
    kick_handoff_matching,
    setup_env_cfg,
    walk_kick_reward,
)
from mjlab.tasks.setup.policies import FrozenPolicy, SetupActorCritic
from mjlab.tasks.setup.rl import (
    SetupActorModel,
    SetupOnPolicyRunner,
    SetupVecEnvWrapper,
)
from mjlab.tasks.setup.rl_cfg import unitree_setup_ppo_runner_cfg


def test_switch_and_joint_actions_receive_policy_gradients():
    model = SetupActorCritic(174, hidden_dim=16)
    obs = torch.randn(8, 174)
    actions, logs, _ = model.act(obs)
    evaluated, _, _ = model.evaluate(obs, actions)
    torch.testing.assert_close(logs, evaluated)
    (-evaluated.mean()).backward()
    output = model.actor[-1]
    assert isinstance(output, nn.Linear)
    assert output.weight.grad is not None
    assert output.weight.grad[:29].abs().sum() > 0
    assert output.weight.grad[29].abs().sum() > 0
    assert set(actions[:, 29].tolist()) <= {0.0, 1.0}


def test_native_actor_masks_frozen_phases_and_trains_both_action_heads():
    obs = TensorDict(
        {
            "setup": torch.randn(4, 174),
            "setup_active": torch.tensor([[1.0], [0.0], [1.0], [0.0]]),
        },
        batch_size=[4],
    )
    model = SetupActorModel(
        obs,
        {"actor": ["setup"]},
        "actor",
        30,
        hidden_dims=(16, 16),
        distribution_cfg={"class_name": "mjlab.tasks.setup.rl:SetupDistribution"},
    )
    actions = model(obs, stochastic_output=True)
    logs = model.get_output_log_prob(actions)
    entropy = model.output_entropy
    assert (logs[1::2] == 0).all()
    assert (entropy[1::2] == 0).all()
    assert set(actions[:, 29].tolist()) <= {0.0, 1.0}
    (-logs[::2].mean()).backward()
    output = model.mlp[-1]
    assert isinstance(output, nn.Linear)
    assert output.weight.grad is not None
    assert output.weight.grad[:29].abs().sum() > 0
    assert output.weight.grad[29].abs().sum() > 0


def test_setup_train_resume_argument():
    cfg = tyro.cli(
        SetupTrainConfig,
        args=["--resume", "logs/setup/model_100.pt", "--iterations", "50"],
    )
    assert cfg.resume == "logs/setup/model_100.pt"
    assert cfg.iterations == 50


def test_setup_registered_ppo_config_matches_train_defaults():
    registered = load_rl_cfg(TASK_ID)
    expected = unitree_setup_ppo_runner_cfg()
    assert isinstance(registered, RslRlOnPolicyRunnerCfg)
    assert registered == expected
    assert registered.num_steps_per_env == SetupTrainConfig().num_steps_per_env
    assert registered.algorithm.num_learning_epochs == SetupTrainConfig().epochs
    assert SetupTrainConfig().cache_mode == "adaptive"


def test_setup_start_state_cache_keeps_randomized_worlds_separate():
    cache = SetupStartStateCache(3, 2, "cpu")
    ids = torch.tensor([0, 2])
    for offset in range(3):
        cache.add(ids, {"state": torch.arange(3)[:, None] + 10 * offset})
    torch.testing.assert_close(cache.count, torch.tensor([2, 0, 2]))
    chosen, _, state = cache.sample(torch.arange(3), 1.0)
    assert chosen.tolist() == [0, 2]
    assert (state["state"].flatten() % 10 == chosen).all()
    assert (state["state"] >= 10).all()  # Oldest entry was overwritten.
    assert cache.sample(ids, 0.0)[0].numel() == 0


def test_adaptive_cache_favors_failed_and_low_return_states():
    cache = SetupStartStateCache(1, 3, "cpu")
    assert cache.mode == "adaptive"
    ids = torch.tensor([0])
    slots = [cache.add(ids, {"state": torch.tensor([[i]])}) for i in range(3)]
    for slot, score, failed in zip(slots, (10.0, 0.0, 10.0), (0, 0, 1), strict=True):
        cache.record_outcomes(ids, slot, torch.tensor([score]), torch.tensor([failed]))
    weights = cache.sampling_weights(ids)[0]
    assert weights[2] > weights[1] > weights[0]
    torch.manual_seed(7)
    sampled = torch.tensor([cache.sample(ids, 1.0)[1].item() for _ in range(600)])
    assert (sampled == 2).sum() > (sampled == 1).sum() > (sampled == 0).sum()

    cache.add(ids, {"state": torch.tensor([[3]])})
    assert cache.outcome_count[0, 0] == 0
    assert cache.sampling_weights(ids)[0, 0] == 1
    uniform = SetupStartStateCache(1, 3, "cpu", mode="uniform")
    for i in range(3):
        uniform.add(ids, {"state": torch.tensor([[i]])})
    torch.testing.assert_close(uniform.sampling_weights(ids), torch.ones(1, 3))


def test_setup_start_probability_stays_fixed(setup_env):
    env = setup_env
    env.cache_rollout_steps = 24
    for iteration in (0, 49, 50, 100, 300, 350, 500):
        env.common_step_counter = iteration * env.cache_rollout_steps
        assert env.setup_start_probability() == pytest.approx(0.50)


def test_motion_selection_aligns_contact_and_direction():
    first = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.8]])
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    foot = torch.tensor([[1.0, 0.0, 0.1], [2.0, 0.0, 0.1]])
    selected, start, rotation = select_motion(
        first,
        quats,
        foot,
        quats,
        torch.tensor([[3.0, 0.0, 0.11]]),
        torch.tensor([[8.0, 0.0, 0.11]]),
        torch.tensor([[0.0, 0.0, 0.8]]),
        quats[:1],
    )
    assert selected.item() == 1
    torch.testing.assert_close(start, torch.tensor([[1.0, 0.0, 0.8]]))
    torch.testing.assert_close(rotation, quats[:1])


def test_setup_export_matches_deterministic_policy(tmp_path):
    model = SetupActorCritic(174, hidden_dim=16).eval()
    obs = torch.randn(1, 174)
    path = tmp_path / "setup.onnx"
    torch.onnx.export(
        model,
        (obs,),
        str(path),
        input_names=["obs"],
        output_names=["actions_and_switch"],
        opset_version=18,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = cast(np.ndarray, session.run(None, {"obs": obs.numpy()})[0])
    np.testing.assert_allclose(actual, model(obs).detach().numpy(), atol=1e-5)


@pytest.fixture
def setup_env():
    cfg = setup_env_cfg()
    cfg.scene.num_envs = 2
    # Permissive approach thresholds exercise handoffs without requiring a
    # locomotion rollout in this short integration test.
    env = SetupEnv(
        cfg,
        get_test_device(),
        SetupOptions(
            position_tolerance=100,
            heading_tolerance=100,
            approach_timeout=1,
        ),
    )
    yield env
    env.close()


def test_setup_config_uses_velocity_run_actor_observation_layout():
    cfg = setup_env_cfg()
    expected = REPO_ROOT / "pt_file/unitree_g1_velocity_wbc.onnx"
    assert Path(SetupOptions().velocity_policy) == expected
    assert Path(SetupOptions().kick_policy) == REPO_ROOT / "pt_file/soccer_stage_2.onnx"
    terms = cfg.observations["velocity"].terms
    assert tuple(terms) == (
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "actions",
        "command",
    )
    assert terms["command"].func.__name__ == "approach_velocity"


def test_walk_kick_reward_penalizes_joint_and_pelvis_changes():
    previous = {
        "joint_pos": torch.zeros(4, 29),
        "joint_vel": torch.ones(4, 29),
        "pelvis_pos": torch.zeros(4, 3),
        "pelvis_vel": torch.ones(4, 3),
    }
    data = SimpleNamespace(
        joint_pos=previous["joint_pos"] + previous["joint_vel"] * 0.02,
        body_link_pos_w=(previous["pelvis_pos"] + previous["pelvis_vel"] * 0.02)[
            :, None
        ],
    )
    env = cast(
        ManagerBasedRlEnv,
        SimpleNamespace(
            scene={"robot": SimpleNamespace(data=data, body_names=["pelvis"])},
            walk_kick_previous_state=previous,
            walk_kick_smooth_mask=torch.tensor([True, True, True, False]),
            step_dt=0.02,
        ),
    )
    # Steady motion has zero cost; perturb joints and pelvis independently.
    data.joint_pos[1] += 0.02
    data.body_link_pos_w[2, 0, 2] += 0.002
    data.joint_pos[3] += 1.0
    torch.testing.assert_close(
        walk_kick_reward(env), torch.tensor([0.0, 1.0, 1.0, 0.0])
    )
    # An environment-origin translation must not change smoothness.
    previous["pelvis_pos"] += 10.0
    data.body_link_pos_w += 10.0
    torch.testing.assert_close(
        walk_kick_reward(env),
        torch.tensor([0.0, 1.0, 1.0, 0.0]),
        atol=1e-3,
        rtol=1e-3,
    )


def test_setup_smoothness_reaches_ppo_during_setup(setup_env):
    env = setup_env
    wrapper = SetupVecEnvWrapper(env, cache_capacity=0)
    action = torch.zeros(2, 30, device=env.device)
    wrapper.step(action)  # Walk hands off to setup.
    _, reward, _, extras = wrapper.step(action)
    terms = extras["setup"]["reward_terms"]
    smooth = terms["setup/walk_kick_smooth"]
    assert (smooth < 0).all()
    assert "kick/walk_kick_smooth" not in terms
    torch.testing.assert_close(reward, torch.stack(list(terms.values())).sum(0))


def test_handoff_matching_is_a_discrete_normalized_cost():
    env = cast(
        ManagerBasedRlEnv,
        SimpleNamespace(
            kick_handoff_errors={
                name: torch.tensor([std**2, 0.0])
                for name, std in (
                    ("joint_pos", 0.5),
                    ("joint_vel", 2.0),
                    ("pelvis_height", 0.1),
                    ("pelvis_orientation", 0.4),
                    ("pelvis_lin_vel", 0.5),
                    ("pelvis_ang_vel", 1.0),
                )
            },
            step_dt=0.02,
            cfg=SimpleNamespace(scale_rewards_by_dt=True),
            setup_target_delta_normalized=torch.ones(2, 29),
            walk_kick_smooth_mask=torch.tensor([True, False]),
        ),
    )
    torch.testing.assert_close(
        kick_handoff_matching(env) * env.step_dt, torch.tensor([6.0, 0.0])
    )
    env.cfg.scale_rewards_by_dt = False
    torch.testing.assert_close(kick_handoff_matching(env), torch.tensor([6.0, 0.0]))
    torch.testing.assert_close(joint_target_continuity(env), torch.tensor([1.0, 0.0]))


def test_handoff_rewards_use_pre_switch_state_and_log_events(setup_env):
    env = setup_env
    wrapper = SetupVecEnvWrapper(env, cache_capacity=0)
    action = torch.zeros(2, 30, device=env.device)
    wrapper.step(action)
    # First SETUP step: compare against WALK's actual last executed command.
    previous_action = env.action_manager.action.clone()
    action[:, :29] = 100  # Forces clamping at the joint limits.
    expected_delta = env.safe_actions(action[:, :29]) - previous_action
    _, _, _, extras = wrapper.step(action)
    torch.testing.assert_close(env.setup_target_delta_normalized, expected_delta)
    assert "Handoff/walk_to_setup/target_jump_rms_rad" in extras["log"]
    assert (extras["setup"]["reward_terms"]["setup/kick_handoff_matching"] == 0).all()
    expected_q_error = (
        (env.scene["robot"].data.joint_pos - env.motion.joint_pos)
        .square()
        .mean(-1)
        .clone()
    )
    action[:, 29] = 1
    env.options.kick_return_weight = 2.0
    _, reward, _, extras = wrapper.step(action)
    torch.testing.assert_close(env.kick_handoff_errors["joint_pos"], expected_q_error)
    assert "Handoff/walk_to_setup/target_jump_rms_rad" not in extras["log"]
    assert "Handoff/setup_to_kick/joint_acc_rms_rad_s2" in extras["log"]
    info = extras["setup"]
    expected = 2 * info["kick_step_reward"]
    expected -= info["failure"].float() * env.options.failure_penalty
    for name in (
        "walk_kick_smooth",
        "joint_target_continuity",
        "kick_handoff_matching",
    ):
        expected += info["reward_terms"][f"setup/{name}"]
    torch.testing.assert_close(reward, expected)
    _, _, _, extras = wrapper.step(action)
    assert "Handoff/setup_to_kick/joint_acc_rms_rad_s2" not in extras["log"]


def test_handoffs_keep_physics_state_and_kick_starts_at_frame_zero(setup_env):
    env = setup_env
    env.reset()
    env.kick_returns[:] = 10
    env.reset(env_ids=torch.tensor([0], device=env.device))
    assert env.kick_returns[0] == 0
    assert env.kick_returns[1] == 10
    env.reset()
    assert (env.kick_returns == 0).all()
    assert TASK_ID in list_tasks()
    assert env.obs_buf["setup"].shape == (2, 174)
    assert env.obs_buf["velocity"].shape == (2, 99)
    assert (env.motion.phase == VELOCITY).all()
    action = torch.zeros(2, 30, device=env.device)
    env.step(action)
    assert (env.motion.phase == SETUP).all()
    action[:, 29] = 1
    robot = env.scene["robot"]
    with (
        patch.object(
            robot, "write_root_state_to_sim", wraps=robot.write_root_state_to_sim
        ) as root_write,
        patch.object(
            robot, "write_joint_state_to_sim", wraps=robot.write_joint_state_to_sim
        ) as joint_write,
    ):
        with patch.object(
            type(env.kick), "__call__", return_value=action[:, :29]
        ) as kick:
            env.step(action)
            assert torch.equal(
                kick.call_args.args[1],
                torch.zeros(2, dtype=torch.long, device=env.device),
            )
        root_write.assert_not_called()
        joint_write.assert_not_called()
    assert (env.motion.phase == KICK).all()
    # The next observation must use the newly advanced kick reference frame.
    torch.testing.assert_close(env.obs_buf["actor"][:, :58], env.motion.command)


def test_velocity_approach_requires_position_tolerance_and_valid_heading(
    setup_env,
):
    env = setup_env
    env.options.position_tolerance = 0.08
    env.options.heading_tolerance = 0.08
    env.reset()
    distance = torch.tensor([[0.10, 0.0, 0.0], [0.16, 0.0, 0.0]], device=env.device)
    heading = torch.tensor([0.0, 0.0], device=env.device)
    with (
        patch("mjlab.tasks.setup.env.quat_apply_inverse", return_value=distance),
        patch("mjlab.tasks.setup.env.wrap", return_value=heading),
    ):
        for _ in range(10):
            _, reached = env.approach_command()
            assert not reached.any()
        distance[0, 0] = 0.16
        _, reached = env.approach_command()
        assert not reached.any()
        distance[0, 0] = 0.07
        heading[0] = 0.1
        _, reached = env.approach_command()
        assert not reached.any()
        heading[0] = 0
        _, reached = env.approach_command()
        assert reached.tolist() == [True, False]


def test_velocity_actor_receives_current_pi_command_and_stops_at_target(setup_env):
    env = setup_env
    env.reset()
    env.options.position_tolerance = 0.05
    env.options.heading_tolerance = 0.05
    env.obs_buf["velocity"][:, -3:] = -0.123
    cached_obs = env.obs_buf["velocity"].clone()
    delta = torch.tensor([[0.01, 0.0, 0.0]] * 2, device=env.device)
    heading = torch.tensor([0.06, 0.0], device=env.device)
    with (
        patch("mjlab.tasks.setup.env.quat_apply_inverse", return_value=delta),
        patch("mjlab.tasks.setup.env.wrap", return_value=heading),
        patch.object(env, "approach_command", wraps=env.approach_command) as approach,
        patch.object(
            type(env.velocity),
            "__call__",
            return_value=torch.zeros(2, 29, device=env.device),
        ) as velocity,
    ):
        env._execute_phase_actions(
            torch.zeros(2, 30, device=env.device),
            torch.zeros(2, dtype=torch.bool, device=env.device),
        )
    approach.assert_called_once()
    velocity.assert_called_once()
    actual = velocity.call_args.args[0]
    torch.testing.assert_close(actual[:, :-3], cached_obs[:, :-3])
    # The first command includes this step's integral update (0.01 * 0.02).
    torch.testing.assert_close(
        actual[:, -3:],
        torch.tensor([[0.1001, 0.0, 0.3], [0.0, 0.0, 0.0]], device=env.device),
    )
    torch.testing.assert_close(env.obs_buf["velocity"], cached_obs)


def test_native_runner_uses_upstream_learn_and_ppo(setup_env, tmp_path, capsys):
    env = SetupVecEnvWrapper(setup_env, cache_capacity=0, rollout_steps=2)
    assert setup_env.setup_start_state_cache.mode == "adaptive"
    cfg = asdict(unitree_setup_ppo_runner_cfg())
    cfg["num_steps_per_env"] = 2
    cfg["algorithm"]["num_mini_batches"] = 1
    cfg["algorithm"]["num_learning_epochs"] = 1
    runner = SetupOnPolicyRunner(env, cfg, str(tmp_path), str(setup_env.device))
    assert isinstance(runner, OnPolicyRunner)
    assert SetupOnPolicyRunner.learn is OnPolicyRunner.learn
    assert type(runner.alg) is PPO
    output = runner.alg.actor.mlp[-1]
    assert isinstance(output, nn.Linear)
    weights = output.weight.detach().clone()
    runner.learn(1)
    progress = capsys.readouterr().out
    assert "step=1/2" in progress
    assert "step=2/2" in progress
    for field in ("sim_time=", "wall_time=", "completed=", "active="):
        assert field in progress
    assert all(phase in progress for phase in ("velocity", "SETUP", "KICK"))
    assert not torch.equal(output.weight, weights)
    checkpoint = tmp_path / "model_0.pt"
    assert checkpoint.is_file()
    export = tmp_path / "setup.onnx"
    assert export.is_file()
    session = ort.InferenceSession(str(export), providers=["CPUExecutionProvider"])
    actions = cast(
        np.ndarray,
        session.run(None, {"obs": np.zeros((1, 174), dtype=np.float32)})[0],
    )
    assert actions.shape == (1, 30)
    assert actions[0, 29] in (0.0, 1.0)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert "actor_state_dict" in state
    assert "critic_state_dict" in state
    assert "optimizer_state_dict" in state


def test_native_wrapper_forwards_kick_reward(setup_env):
    env = SetupVecEnvWrapper(setup_env, cache_capacity=0)
    action = torch.zeros(2, 30, device=setup_env.device)
    obs, _, _, _ = env.step(action)
    assert (obs["setup_active"] == 1).all()
    action[:, 29] = 1
    obs, rewards, _, extras = env.step(action)
    info = extras["setup"]
    expected = setup_env.options.kick_return_weight * info["kick_step_reward"]
    for name in (
        "walk_kick_smooth",
        "joint_target_continuity",
        "kick_handoff_matching",
    ):
        expected += info["reward_terms"][f"setup/{name}"]
    expected -= info["failure"].float() * setup_env.options.failure_penalty
    torch.testing.assert_close(rewards, expected)
    assert (obs["setup_active"] == 0).all()
    assert (info["reward_terms"]["setup/walk_kick_smooth"] < 0).all()
    # Later frozen kick steps must not receive the setup smoothness penalty.
    _, _, _, extras = env.step(action)
    assert (extras["setup"]["reward_terms"]["setup/walk_kick_smooth"] == 0).all()
    for name in ("joint_target_continuity", "kick_handoff_matching"):
        assert (extras["setup"]["reward_terms"][f"setup/{name}"] == 0).all()


def test_cached_setup_start_restores_live_state_on_episode_reset(setup_env):
    env = setup_env
    env.setup_start_state_cache = SetupStartStateCache(env.num_envs, 2, env.device)
    env.reset()
    torch.testing.assert_close(
        env.motion.target_destination_pos,
        env.scene["goal"].data.root_link_pos_w - env.scene.env_origins,
    )
    env.step(torch.zeros(2, 30, device=env.device))
    assert (env.motion.phase == SETUP).all()
    assert (env.setup_start_state_cache.count == 1).all()
    expected = {name: value.clone() for name, value in env.setup_start_state().items()}
    obs = env.obs_buf["setup"].clone()
    with patch.object(env, "setup_start_probability", return_value=1.0):
        env.reset()
    assert (env.motion.phase == SETUP).all()
    assert env.cache_hits == 2
    assert env.episode_from_cache.all()
    assert env.online_handoffs == 2
    torch.testing.assert_close(
        env.motion.target_destination_pos,
        env.scene["goal"].data.root_link_pos_w - env.scene.env_origins,
    )
    restored = env.setup_start_state()
    for name in expected:
        if name != "sim/qacc_warmstart":  # Forward recomputes constraint acceleration.
            torch.testing.assert_close(restored[name].clone(), expected[name])
    torch.testing.assert_close(env.obs_buf["setup"], obs, atol=1e-4, rtol=1e-4)
    assert (env.kick_returns == 0).all()
    env.step(torch.zeros(2, 30, device=env.device))
    assert torch.isfinite(env.obs_buf["setup"]).all()


def test_metrics_separate_episode_origins_before_automatic_reset(setup_env):
    env = setup_env
    wrapper = SetupVecEnvWrapper(env, cache_capacity=0)
    action = torch.zeros(env.num_envs, 30, device=env.device)
    wrapper.step(action)  # Both fresh episodes reach SETUP online.
    assert not env.episode_from_cache.any()
    env.episode_from_cache[0] = True
    env.episode_scores[:] = torch.tensor([10.0, 20.0], device=env.device)
    env.options.setup_timeout = env.step_dt
    _, rewards, done, extras = wrapper.step(action)
    assert done.all()
    assert not env.episode_from_cache.any()  # Reset already started fresh episodes.
    info, log = extras["setup"], extras["log"]
    assert info["from_cache"].tolist() == [True, False]
    torch.testing.assert_close(
        info["episode_return"],
        torch.tensor([10.0, 20.0], device=env.device) + rewards,
    )
    for index, group in enumerate(("cached_setup", "approach")):
        for name in (
            "episode_return",
            "kick_return",
            "contact",
            "goal_success",
            "failure",
        ):
            torch.testing.assert_close(
                log[f"Metrics/{group}/{name}"], info[name][index : index + 1].float()
            )


def test_setup_failure_updates_the_state_that_started_the_episode(setup_env):
    env = setup_env
    env.options.setup_timeout = env.step_dt
    cache = SetupStartStateCache(env.num_envs, 2, env.device, mode="adaptive")
    env.setup_start_state_cache = cache
    action = torch.zeros(env.num_envs, 30, device=env.device)
    with patch.object(env, "setup_start_probability", return_value=0.0):
        env.reset()
        env.step(action)
        slots = env.current_setup_slots.clone()
        assert (slots >= 0).all()
        _, rewards, done, _, extras = env.step(action)
    assert done.all()
    assert extras["setup"]["failure"].all()
    ids = torch.arange(env.num_envs, device=env.device)
    torch.testing.assert_close(
        cache.outcome_count[slots, ids], torch.ones_like(rewards)
    )
    torch.testing.assert_close(
        cache.failure_count[slots, ids], torch.ones_like(rewards)
    )
    torch.testing.assert_close(cache.score_sum[slots, ids], rewards)


@pytest.mark.parametrize(
    "name,obs_dim", [("unitree_g1_velocity_wbc", 99), ("soccer_stage_2", 170)]
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_frozen_batched_actor_matches_original_onnx(name, obs_dim, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    path = REPO_ROOT / "pt_file" / f"{name}.onnx"
    policy = FrozenPolicy(path, obs_dim, device)
    options = ort.SessionOptions()  # ty: ignore[possibly-missing-attribute]
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    generator = torch.Generator().manual_seed(17)
    for batch_size in (1, 8, 4096):
        obs = torch.randn(batch_size, obs_dim, generator=generator).to(device)
        frames = torch.arange(batch_size, device=device)
        actual = policy(obs, frames)
        assert actual.shape == (batch_size, 29)
        assert actual.device == obs.device
        assert not actual.requires_grad
        for index in sorted({0, batch_size - 1}):
            feed = {"obs": obs[index : index + 1].cpu().numpy()}
            if len(session.get_inputs()) > 1:
                feed["time_step"] = np.array([[index]], dtype=np.float32)
            reference = cast(np.ndarray, session.run(["actions"], feed)[0])
            np.testing.assert_allclose(
                actual[index : index + 1].cpu().numpy(), reference, atol=1e-4, rtol=5e-4
            )
    assert not policy.training
    assert all(not param.requires_grad for param in policy.parameters())
