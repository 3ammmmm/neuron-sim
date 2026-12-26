# Tutorial 4: many environments as one learning batch

**Goal:** teach a six-joint arm to reach a target, with every environment of one batch trying a different
version of the policy.

What you will learn:

- how `nenv` turns one scene into many environments that step together;
- how `ns.GymBatch` wraps a scene with action, observation and reward callbacks;
- how to reset all rows, or only some of them;
- how a tiny evolution-strategies learner uses the whole batch for one update.

Everything here runs on the reference device (`device="cpu"`), which needs only the base install. Run the
program from the repository root: it loads `examples/assets/arm6.xml`.

## The full program

```python
import numpy as np
import neuron_sim as ns

NENV, STEPS, ITERATIONS = 8, 100, 4                  # NENV even: the noise comes in pairs
START = np.array([0.0, 0.4, 0.9, 0.0, 0.6, 0.0])     # a bent arm reaching forward
SIGMA, LEARNING_RATE = 0.1, 0.05
rng = np.random.default_rng(0)


def draw_target():
    angle, radius, height = rng.uniform(-0.5, 0.5), rng.uniform(0.3, 0.45), rng.uniform(0.4, 0.6)
    return np.array([radius * np.cos(angle), radius * np.sin(angle), height])


# 1. The scene: a ground plane and an arm with a position servo on every joint.
scene = ns.Scene(dt=0.002)
scene.add_plane()
arm = scene.add_robot("examples/assets/arm6.xml", name="arm", fixed_base=True, kp=20.0, kv=2.0)

# 2. The batch and its callbacks.
target = np.zeros(3)                                 # the callbacks read this array


def observe(state):
    goal = np.broadcast_to(target, (state["qpos"].shape[0], 3))
    return np.concatenate([state["qpos"], state["qvel"], goal], axis=1)


def reward(state):
    return -np.linalg.norm(arm.get_sites_pos("hand_tip")[:, 0] - target, axis=1)


env = ns.GymBatch(scene, nenv=NENV, device="cpu", fields=("qpos", "qvel"),
                  observation=observe, reward=reward, max_episode_steps=STEPS,
                  action=arm.control_dofs_position, action_width=lambda: arm.n_dofs,
                  seed=0, reset_noise=0.02)
print(env, env.action_space.shape, env.observation_space.shape)


# 3. One episode: row e runs its own weight matrix weights[e].
def run_episode(weights, new_target):
    target[:] = new_target
    obs, info = env.reset()
    total = np.zeros(env.nenv)
    truncated = np.zeros(env.nenv, dtype=bool)
    while not truncated.all():
        features = np.concatenate([obs[:, -3:], np.ones((env.nenv, 1))], axis=1)   # [target, 1]
        action = np.einsum("eij,ej->ei", weights, features)                       # (nenv, 6)
        obs, rew, terminated, truncated, info = env.step(action)
        total += rew
    return total


# 4. Evolution strategies: one perturbed policy per row, one update per episode.
theta = np.zeros((arm.n_dofs, 4))
theta[:, 3] = START
for iteration in range(ITERATIONS):
    half = rng.standard_normal((NENV // 2, *theta.shape))
    eps = np.concatenate([half, -half])              # mirrored pairs: eps and -eps
    returns = run_episode(theta + SIGMA * eps, draw_target())
    ranks = np.argsort(np.argsort(returns)) / (NENV - 1) - 0.5
    theta += LEARNING_RATE / (NENV * SIGMA) * np.einsum("e,eij->ij", ranks, eps)
    print(f"iteration {iteration}: mean return {returns.mean():.3f}, best {returns.max():.3f}")

# 5. The learned policy, without noise, on a new target.
final_target = draw_target()
returns = run_episode(np.broadcast_to(theta, (NENV, *theta.shape)), final_target)
distance = np.linalg.norm(arm.get_sites_pos("hand_tip")[:, 0] - final_target, axis=1)
print("final hand tip distance (m):", np.round(distance, 3))
env.close()
```

The shipped script `examples/tutorials/02_parallel_rl.py` is the same program with command-line flags, odd
batch sizes and a `summary.json` with the return curve:

```bash
python examples/tutorials/02_parallel_rl.py --iterations 10
python examples/tutorials/02_parallel_rl.py --device simulator --nenv 16 --iterations 10
```

<!-- figure: line chart of mean_return and best_return per iteration, read from 02_parallel_rl_out/summary.json after the first run of `python examples/tutorials/02_parallel_rl.py --iterations 10` -->

## Step by step

### 1. The scene

- `ns.Scene(dt=0.002)` starts an empty world with a 2 ms time step. An episode of 100 steps is 0.2 s.
- `scene.add_plane()` adds a ground. The arm does not touch it: the arm's geoms have no contact.
- `scene.add_robot(..., fixed_base=True, kp=20.0, kv=2.0)` adds the arm with its base fixed and gives each of
  its six hinge joints a position servo: `kp * (target - q) - kv * qdot`.
- The file has a site `hand_tip`, a point 2 cm beyond the hand. The reward measures from there.

### 2. The batch

`ns.GymBatch(scene, nenv=NENV, device="cpu", ...)` builds the scene for `NENV` environments. All rows run the
same scene and step together; arrays have the environment axis first.

- `fields=("qpos", "qvel")`: the batch fields read after every reset and step. They reach each callback as
  one dict, `state`. Treat it as read-only.
- `observation=observe`: must return an array with `nenv` rows. Here each row is joint positions (6), joint
  velocities (6) and the target (3), so `env.observation_space.shape` is `(8, 15)`.
- `reward=reward`: must return a real `(nenv,)` array. It reads the hand tip with
  `arm.get_sites_pos("hand_tip")`, which has shape `(nenv, 1, 3)`; `[:, 0]` drops the site axis. Site
  positions come from the last kinematics pass, so they lag `qpos` by one step. That is close enough for a
  reward.
- `action=arm.control_dofs_position` with `action_width=lambda: arm.n_dofs`: `step` hands the
  `(nenv, 6)` action to the arm as joint targets. The width is a callable because `arm.n_dofs` is known only
  after the build, which `GymBatch` does.
- `max_episode_steps=STEPS`: `truncated` becomes true for a row once it has run this many steps since its
  reset.
- `seed=0, reset_noise=0.02`: every reset adds uniform noise of half width 0.02 to the joint positions and
  velocities, from a generator seeded with 0.

`print(env)` shows the number of environments, the device, the action width and whether autoreset is on.
The same line prints `(8, 6)` for the action space and `(8, 15)` for the observation space.

### 3. One episode

- `env.reset()` resets every row and returns `(obs, info)`. `info["elapsed_steps"]` counts steps per row.
- `env.step(action)` returns `(obs, reward, terminated, truncated, info)`, each with `nenv` rows.
- There is no `terminated` callback, so `terminated` is all false. The loop ends when every row is truncated.
- The policy is linear: joint targets `q = W @ [target, 1]`, with `W` of shape `(6, 4)`. The `einsum` applies
  row `e`'s own matrix to row `e`'s features.
- `target` is a plain NumPy array that the callbacks read. Change it in place before `reset`, as
  `run_episode` does, and every callback sees the new value.

### 4. The learner

This is evolution strategies in a few lines of NumPy:

1. Draw noise `eps` of shape `(NENV, 6, 4)`, in mirrored pairs (`eps` and `-eps`).
2. Row `e` runs `theta + SIGMA * eps[e]`. One episode of the batch scores the whole population.
3. Rank the returns and centre the ranks in `[-0.5, 0.5]`. Ranks ignore the scale of the reward.
4. Move `theta` towards the noise of the better rows.

Returns are negative: each is minus the hand tip distance (metres) summed over the episode. Closer to zero is
better. Any other learner can take the same `(nenv, 15)` observations and `(nenv,)` rewards instead.

### 5. The learned policy

Every row runs the same `theta`, without noise. `np.broadcast_to` repeats it `NENV` times without a copy. The
rows still differ slightly, because each reset adds its own noise. `env.close()` drops the batch; `scene` and
`arm` stay usable.

## Resetting some rows

`reset` takes the rows to restart. The others keep their state and their step counters:

```python
# env and START: from the program above, before env.close()
obs, info = env.reset()
for _ in range(30):
    obs, rew, terminated, truncated, info = env.step(np.tile(START, (env.nenv, 1)))
far = np.flatnonzero(rew < -0.2)                 # rows whose hand tip is more than 0.2 m from the target
if far.size:
    obs, info = env.reset(far)                   # only these rows start over; obs still has every row
print(info["elapsed_steps"])                     # 0 for the reset rows, 30 for the others
```

To restart finished rows inside `step`, give a `terminated` callback and `autoreset=True`:

```python
# a new unbuilt scene and arm, with START, target, observe and reward as in the program above
def reached(state):
    return np.linalg.norm(arm.get_sites_pos("hand_tip")[:, 0] - target, axis=1) < 0.02


env = ns.GymBatch(scene, nenv=8, device="cpu", fields=("qpos", "qvel"),
                  observation=observe, reward=reward, terminated=reached, max_episode_steps=100,
                  autoreset=True, action=arm.control_dofs_position, action_width=lambda: arm.n_dofs,
                  seed=0, reset_noise=0.02)
obs, info = env.reset()
obs, rew, terminated, truncated, info = env.step(np.tile(START, (env.nenv, 1)))
print(info["autoreset"])                         # (nenv,) bool: the rows restarted in this step
last = info["final_observation"]                 # the observation before those rows restarted
```

With autoreset, `obs` shows the new episode for the restarted rows. The reward and both flags still describe
the step that ended them. A reset, explicit or automatic, also recomputes the restarted rows' derived fields,
so the observation sees their new state.

## Other devices

- `device="simulator"` runs the NKI kernels in the NKI simulator on the host. It is slow; keep `nenv` and
  the step count small.
- `device="trainium"` runs the physics on a NeuronCore. `GymBatch` reads `fields` back to the host on every
  step and reset for the callbacks, so keep `fields` to what the callbacks need. Here the reward also reads
  `site_xpos` through `arm.get_sites_pos`.

## Try next

- The `GymBatch` reference in the guide: [Reinforcement-learning batches](../guide/robotics.md#reinforcement-learning-batches-nsgymbatch).
- The same loop with plain Sim calls: [A loop without GymBatch](../guide/robotics.md#a-loop-without-gymbatch).
- Resets, reset policies and randomisation: [State, resets and randomisation](../guide/state.md#resets).
- Position servos and other drives: [Actuation and PD control](../topics/actuation.md).
- Where each device runs what: [Devices](../devices.md).
- What does not work yet: [Known limits](../known-limits.md#actuation-and-robotics).
- API pages: [ns.GymBatch](../api/gym-batch.md), [ns.envs](../api/envs.md), [ns.Scene](../api/scene.md),
  [ns.Entity](../api/entity.md).
