"""Learn dynamic handoff from a frozen G1 velocity policy to a frozen kick policy."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.setup.env_cfg import setup_env_cfg
from mjlab.tasks.setup.rl_cfg import unitree_setup_ppo_runner_cfg

TASK_ID = "Mjlab-Setup-Policy-Between-WALK-KICK"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=setup_env_cfg(),
    play_env_cfg=setup_env_cfg(play=True),
    rl_cfg=unitree_setup_ppo_runner_cfg(),
)
