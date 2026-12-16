"""Play a setup checkpoint through the velocity → setup → kick pipeline."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, cast

import torch
import tyro

from mjlab.tasks.setup.env import SetupEnv, SetupOptions
from mjlab.tasks.setup.env_cfg import setup_env_cfg
from mjlab.tasks.setup.policies import SetupActorCritic
from mjlab.tasks.setup.rewards import PrepareRewardCfg
from mjlab.tasks.setup.rl import SetupActorModel, SetupVecEnvWrapper
from mjlab.tasks.setup.rl_cfg import unitree_setup_ppo_runner_cfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import EnvProtocol


@dataclass
class SetupPlayConfig:
    checkpoint: str
    num_envs: int = 1
    device: str = "cuda:0"
    seed: int = 42
    viewer: Literal["native", "viser", "none"] = "viser"
    steps: int = 3000
    stochastic: bool = False
    options: SetupOptions = field(default_factory=SetupOptions)


def play(cfg: SetupPlayConfig):
    torch.manual_seed(cfg.seed)
    env_cfg = setup_env_cfg(play=True)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    # Reuse the training handoff geometry and phase settings by default.
    config_file = Path(cfg.checkpoint).parent / "config.json"
    if config_file.is_file() and cfg.options == SetupOptions():
        options = json.loads(config_file.read_text())["options"]
        # Older setup runs used the AMP actor field for the same approach slot.
        # Keep their play configs loadable while using the new velocity default.
        options.pop("amp_policy", None)
        if "prepare_reward" in options:
            options["prepare_reward"] = PrepareRewardCfg(**options["prepare_reward"])
        cfg.options = SetupOptions(**options)
    env = SetupEnv(env_cfg, cfg.device, cfg.options)
    try:
        checkpoint = torch.load(
            cfg.checkpoint, map_location=cfg.device, weights_only=True
        )
        if "actor_state_dict" in checkpoint:
            wrapped_env = SetupVecEnvWrapper(env, cache_capacity=0)
            agent_cfg = unitree_setup_ppo_runner_cfg().actor
            model = SetupActorModel(
                wrapped_env.get_observations(),
                {"actor": ["setup"]},
                "actor",
                30,
                hidden_dims=agent_cfg.hidden_dims,
                activation=agent_cfg.activation,
                obs_normalization=agent_cfg.obs_normalization,
                distribution_cfg=asdict(agent_cfg)["distribution_cfg"],
            ).to(cfg.device)
            model.load_state_dict(checkpoint["actor_state_dict"])
            model.eval()

            @torch.no_grad()
            def native_policy(obs):
                return model(
                    wrapped_env.observations_from(obs),
                    stochastic_output=cfg.stochastic,
                )

            policy = native_policy

        else:
            model = SetupActorCritic(checkpoint["obs_dim"], checkpoint["hidden_dim"])
            model = model.to(cfg.device)
            model.load_state_dict(checkpoint["model"])
            model.eval()
            env.reset()

            @torch.no_grad()
            def legacy_policy(obs):
                return model.act(obs["setup"], deterministic=not cfg.stochastic)[0]

            policy = legacy_policy

        if cfg.viewer == "none":
            count = 0
            for _ in range(cfg.steps):
                _, _, _, _, extras = env.step(policy(env.get_observations()))
                info = extras["setup"]
                for index in info["done"].nonzero().flatten().tolist():
                    count += 1
                    print(
                        {
                            "episode": count,
                            "kick_return": info["kick_return"][index].item(),
                            "failure": info["failure"][index].item(),
                            "contact": info["contact"][index].item(),
                            "goal_success": info["goal_success"][index].item(),
                        },
                        flush=True,
                    )
        elif cfg.viewer == "native":
            NativeMujocoViewer(cast(EnvProtocol, env), policy).run()
        else:
            ViserPlayViewer(cast(EnvProtocol, env), policy).run()
    finally:
        env.close()


def main():
    play(tyro.cli(SetupPlayConfig))


if __name__ == "__main__":
    main()
