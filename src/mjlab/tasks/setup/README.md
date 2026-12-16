# G1 setup policy

Task ID: `Mjlab-Setup-Policy-Between-AMP-KICK`.

Use the dedicated scripts. Training uses RSL-RL's `OnPolicyRunner.learn` and
`PPO`, with a 29-dimensional Gaussian joint action and a Bernoulli kick switch.
The setup adapter handles frozen-policy phases and converts kick rewards into
the step rewards consumed by RSL-RL.

```sh
uv run -m mjlab.scripts.setup_train --num-envs 16 --iterations 1000
uv run -m mjlab.scripts.setup_train --num-envs 16 --viewer viser
uv run -m mjlab.scripts.setup_train --num-envs 16 --viewer native
uv run setup_train --resume logs/setup/<run>/model_1000.pt --iterations 500
uv run -m mjlab.scripts.setup_play --checkpoint logs/setup/<run>/model_1000.pt
uv run -m mjlab.scripts.setup_play --checkpoint logs/setup/<run>/model_1000.pt --viewer native
uv run -m mjlab.scripts.setup_play --checkpoint logs/setup/<run>/model_1000.pt --viewer none --steps 3000
```

Training defaults to `--viewer none`. Choose `native` for a local MuJoCo
window, `viser` for a browser viewer, or `auto` to select based on `DISPLAY`.
`--viewer-fps` limits rendering frequency (default 30), and `--viewer-port`
sets the Viser port (default 8080). The viewer displays training at its actual
speed; simulation steps and resets remain controlled by the collector. Closing
the native window leaves training running.

`--help` lists model paths, phase timeouts, motion selection weights, contact
offset and preparation reward weights. Defaults resolve model and
motion paths relative to this checkout. Resume with `--resume <path>`;
the checkpoint restores the
setup actor, critic, observation normalizer, optimizer and iteration number.
`--iterations` is the number of additional updates. Pass the same PPO/environment
settings when resuming. Playback reads the training run's `config.json` options
unless explicit options are provided.
Checkpoints from the earlier standalone runner can still be played, but cannot
be resumed into RSL-RL PPO training.

The default velocity model is the actor exported with the December 10 G1
velocity run at
`logs/rsl_rl/g1_velocity/2026-12-10_13-02-22/2026-12-10_13-02-22.onnx`. The kick
model is `pt_file/soccer_standard_stage_3.onnx`. The loader extracts their actor
graphs, including exported observation normalization, and copies the verified
Sub/Div/Gemm/Elu operations into frozen PyTorch modules. Velocity and kick
inference run in batches on the simulation device (`cuda:0` by default);
observations and actions stay on that device. No ONNX Runtime GPU installation
is needed.
Unsupported actor graph structures fail explicitly. Motion data and reference
phase remain managed by the environment.

Each PPO update collects exactly `--num-steps-per-env` simulation steps per
environment through RSL-RL's standard runner. Incomplete episodes continue into
the next rollout; RSL-RL bootstraps their returns with the critic. Kick rewards
enter PPO when the frozen kick policy generates them, and GAE propagates their
credit toward earlier setup decisions. Learning from a kick result that falls
outside the rollout window depends on the learned value function.
During collection, the console prints each rollout's simulation time, wall time,
completed episode count, and the number of environments in velocity, setup, and kick.
Start with 16 environments on an 8 GB GPU and measure memory and throughput
before increasing parallelism; simulation and episode bookkeeping also cost time.

Each episode randomizes the initial heading, ball and goal. Motion selection
uses the final kicking foot position/yaw and first torso pose to minimize
weighted travel and turn cost. The frozen G1 velocity actor approaches this pose
using a body-frame PI velocity command at the 0.02 s policy timestep. It receives
the velocity task's original 99-value actor observation (base velocities, gravity,
joint positions/velocities, previous actions, and the approach velocity command)
and returns 29 joint actions. Set another actor with
`--options.velocity-policy <path>`. It hands control to setup within 0.05 m and
0.08 rad by default. The motion
reference stays at frame zero during approach and setup. No robot state is
overwritten at handoff. An approach that remains continuously between 0.05 m and
0.10 m for five seconds also satisfies the position condition; leaving that band
resets the timer. Heading must still meet its 0.08 rad threshold. These values are
configurable with
`--options.relaxed-position-tolerance` and `--options.position-dwell-time`.

The setup observation has 174 values: the frozen kick's 170 values in their
original order, followed by projected gravity (3) and setup elapsed time (1).
It includes the first reference joint positions/velocities, torso relative pose,
robot velocities/joints, previous executed action, ball position/relative velocity,
ball presence and goal position. Observation running statistics are checkpointed
with the actor and critic in RSL-RL checkpoints. A separate `setup_active`
observation tells the critic which phase is running and masks the actor's
log probability and entropy during velocity approach and kick, where its actions
are ignored.

The setup outputs 29 relative position actions and a sampled binary switch.
A switch immediately executes frozen kick frame zero; its simultaneously sampled
joint action is ignored. Position targets are clamped to soft joint limits before
PD actuation. Nonfinite commands fail explicitly, and low root height/excessive
inclination terminate episodes. This is simulation protection; it is not a port
of the ROS `locomotion_safety_controller`.

Preparation reward weights are in `PrepareRewardCfg` and exposed as
`--options.prepare-reward.*`. These include small position/velocity/anchor
matching bonuses and penalties for action changes, actuator force, joint limits
and time. There is no zero-velocity objective. During kick, the reward manager
uses the stage III soccer reward configuration. Target-directed shooting
uses ball velocity alignment toward the sampled `command.target_destination_pos`;
there is no `goal_proximity` reward. Goal arrival remains a success metric.
Its step rewards are weighted by `--options.kick-return-weight` and passed to
PPO during the kick phase. A failed episode receives a terminal penalty. Kick
continues through the selected motion plus a configurable observation tail,
holding its final reference frame, and ends earlier on falling.

The RSL-RL rollout buffer stores fixed-length transitions for all phases.
The actor's policy loss receives gradients only at setup decisions; the critic
learns values throughout velocity approach, setup and kick. Completed environments restart
immediately, and the setup start state cache can shorten subsequent velocity approaches.

Training caches states actually reached by the velocity policy, including robot/ball/goal physics,
reference placement and executed action history. The cache is a ring with
`--cache-capacity 8` states per environment; states remain in the same environment
to preserve its startup domain randomization. At episode reset, the probability
of starting from a cached setup state begins at 60%, rises by 5 percentage points
every 50 training iterations, and reaches its 95% limit at iteration 350. The
remaining resets run a fresh velocity approach. An empty cache always starts with velocity.
Cached episodes start at setup, reducing repeated approach simulation.
`--cache-mode adaptive` is the default and increases the weight of states with
a higher failure rate or a lower mean final episode return (preparation reward,
weighted kick reward and failure penalty).
Use `--cache-mode uniform` to sample cached states evenly.
Outcomes are tracked per state and cleared when its ring slot is overwritten;
states without outcomes retain the base sampling weight.
The cache starts empty, stays in GPU memory, and is rebuilt after resuming.
`--cache-capacity 0` disables it. Playback uses the full online velocity approach.
Online velocity-to-setup handoffs do not overwrite robot state; restoring a cached
state happens only at a new training episode's reset.

```sh
uv run setup_train --num-envs 16 --num-steps-per-env 256 --cache-capacity 8
```

RSL-RL prints PPO losses, throughput and episode statistics, and writes the
same metrics to TensorBoard. The setup environment continues to report its
reward-manager and motion metrics through the standard episode log.

Each run writes `config.json`, TensorBoard metrics, `model_<iteration>.pt` and
`setup.onnx`. ONNX takes `[1, 174]` `obs` and returns `[1, 30]` `actions`;
the last component uses a deterministic probability threshold of 0.5.
Checkpoints contain the actor, critic, optimizer and normalization statistics.
`setup_play` also reads checkpoints from the earlier standalone setup runner.

The default frozen kick ONNX filename is retained; changing task configuration
does not retrain that actor.
The soccer reward configuration reflects this checkout. The exported actor
alone does not prove its original training reward weights; compare against the
original run configuration if it becomes available. A successful smoke test
confirms execution and optimization, not learned kicking success.

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest tests/test_setup.py
```

Disabling plugin autoload avoids unrelated ROS pytest plugins from the shell's
Python path. Tests cover hybrid action gradients, native runner integration,
kick reward forwarding, ONNX parity, handoff continuity and cached state
restoration.
