from mjlab.tasks.getting_up.rl import GettingUpOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
    unitree_g1_getup_stage_i_env_cfg,
    unitree_g1_getup_stage_ii_env_cfg,
)
from .rl_cfg import unitree_g1_ppo_runner_cfg

register_mjlab_task(
    task_id="Mjlab-GettingUp-Stage-I",
    env_cfg=unitree_g1_getup_stage_i_env_cfg(),
    play_env_cfg=unitree_g1_getup_stage_i_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=GettingUpOnPolicyRunner,
)
register_mjlab_task(
    task_id="Mjlab-GettingUp-Stage-II",
    env_cfg=unitree_g1_getup_stage_ii_env_cfg(),
    play_env_cfg=unitree_g1_getup_stage_ii_env_cfg(play=True),
    rl_cfg=unitree_g1_ppo_runner_cfg(),
    runner_cls=GettingUpOnPolicyRunner,
)
