from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import unitree_g1_flat_tracking_env_cfg
from .env_cfgs import unitree_g1_flat_multi_motion_tracking_env_cfg
from .soccer_flat_env_cfg import unitree_g1_flat_soccer_stage_i_tracking_env_cfg
from .soccer_flat_env_cfg import unitree_g1_flat_soccer_stage_ii_tracking_env_cfg
from .soccer_flat_env_cfg import unitree_g1_flat_soccer_stage_iii_tracking_env_cfg
from .rl_cfg import unitree_g1_tracking_ppo_runner_cfg

register_mjlab_task(
    task_id="Mjlab-Tracking-Flat-Unitree-G1",
    env_cfg=unitree_g1_flat_tracking_env_cfg(),
    play_env_cfg=unitree_g1_flat_tracking_env_cfg(play=True),
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Multi-Motion-Tracking-Flat-Unitree-G1",
    env_cfg=unitree_g1_flat_multi_motion_tracking_env_cfg(),
    play_env_cfg=unitree_g1_flat_multi_motion_tracking_env_cfg(play=True),
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Tracking-Flat-Unitree-G1-Soccer-Destination-stage-v1",
    env_cfg=unitree_g1_flat_soccer_stage_i_tracking_env_cfg(),
    play_env_cfg=unitree_g1_flat_soccer_stage_i_tracking_env_cfg(play=True),
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Tracking-Flat-Unitree-G1-Soccer-Destination-stage-v2",
    env_cfg=unitree_g1_flat_soccer_stage_ii_tracking_env_cfg(),
    play_env_cfg=unitree_g1_flat_soccer_stage_ii_tracking_env_cfg(
        play=True
    ),
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Tracking-Flat-Unitree-G1-Soccer-Destination-stage-v3",
    env_cfg=unitree_g1_flat_soccer_stage_iii_tracking_env_cfg(),
    play_env_cfg=unitree_g1_flat_soccer_stage_iii_tracking_env_cfg(
        play=True
    ),
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)
