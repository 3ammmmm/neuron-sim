# Tutorial 7: State, resets and randomisation

**Goal:** checkpoint a batch of humanoids, rewind it, copy and branch environments, reset some rows, and give
every row its own masses and friction that change on each reset.

What you will learn:

- how `sim.save` / `sim.restore` and `sim.get_state` / `sim.set_state` rewind a batch;
- how `sim.clone` copies rows and `sim.fork` or `ns.load` branch a new Sim;
- how `sim.reset` restarts chosen rows, with or without a reset policy;
- how `ns.randomize.Options` draws new values for each reset row, and what `on_reset=False` changes.

Everything here runs on the reference device (`device="cpu"`), which needs only the base install. The same
calls work on `device="simulator"` and `device="trainium"`.

## The full program

The program writes its state files into a folder `state_tutorial_out` in the current folder.

```python
from pathlib import Path

import numpy as np
import neuron_sim as ns

NENV, STEPS = 4, 100
out = Path("state_tutorial_out")
out.mkdir(exist_ok=True)


def qpos(sim):
    return sim.read("qpos")["qpos"]                  # (nenv, nq)


def gap(a, b):
    return float(np.max(np.abs(a - b)))              # largest difference of two arrays


# 1. A batch of humanoids; every row starts with its own random joint speeds.
sim = ns.Sim(ns.asset("humanoid"), nenv=NENV, device="cpu")
shape = sim.read("qvel")["qvel"].shape
sim.write(qvel=np.random.default_rng(0).normal(0.0, 0.5, shape).astype(sim.dtype))

# 2. Save to a file, step, restore, step again.
path = out / "state.bin"
sim.save(path)
sim.step(STEPS)
first = qpos(sim)
sim.restore(path)
sim.step(STEPS)
print("restore:", gap(first, qpos(sim)))

# 3. The same in memory.
state = sim.get_state()
print("saved fields:", state.fields)
sim.step(STEPS)
second = qpos(sim)
sim.set_state(state)
sim.step(STEPS)
print("set_state:", gap(second, qpos(sim)))

# 4. Copy row 0 onto rows 1 to 3, then branch two new Sims from the file of part 2.
sim.clone([0, 0, 0], [1, 2, 3])
rows = qpos(sim)
print("clone:", gap(rows[0], rows[3]))
branch = sim.fork(path)
also = ns.load(path, like=sim)
branch.step(STEPS)
also.step(STEPS)
print("fork:", gap(first, qpos(branch)), "load:", gap(first, qpos(also)))

# 5. Reset chosen rows: plain, from a keyframe, and with a reset policy.
print("reset counts:", sim.reset_counts())
sim.reset([0, 2])
sim.reset([1], keyframe=0)
sim.reset([3], policy=ns.reset.JointUniform(pos=0.1, vel=0.1, seed=3))
sim.forward()
print("reset counts:", sim.reset_counts())

# 6. Randomisation: new masses and friction on every reset.
rand = ns.Sim(ns.asset("humanoid"), nenv=NENV, device="cpu",
              options=[ns.randomize.Options(mass=(0.8, 1.2), friction=(-0.2, 0.2), seed=3)])
handle = rand.solver("randomize")
torso = rand.names("body").index("torso")


def show(when):
    values = handle.read("episodes", "body_mass")
    print(f"{when}: episodes {values['episodes']}, torso mass {np.round(values['body_mass'][:, torso], 3)}")


show("attached")
rand.reset([0, 2])
show("after reset of rows 0 and 2")

# 7. A restore brings back the draws and the episodes too.
rand.save(out / "randomized.bin")
rand.reset([1])
drawn = handle.read("body_mass")["body_mass"][1, torso]
rand.restore(out / "randomized.bin")
rand.reset([1])
print("same draw after restore:", handle.read("body_mass")["body_mass"][1, torso] == drawn)

# 8. on_reset=False: a reset puts back the first draw; draw() picks new values when you ask.
fixed = ns.Sim(ns.asset("humanoid"), nenv=NENV, device="cpu",
               options=[ns.randomize.Options(mass=(0.8, 1.2), seed=3, on_reset=False)])
fixed.solver("randomize").draw([0, 1], episode=5)
fixed.reset()
print("episodes after reset:", fixed.solver("randomize").read("episodes")["episodes"])
```

<!-- figure: the printed lines of the first run of this program on device="cpu" (run it saved as state_tutorial.py: `python state_tutorial.py`), as a text block -->

## Step by step

### 1. The batch

- `ns.Sim(ns.asset("humanoid"), nenv=4, device="cpu")` builds four copies of the shipped humanoid.
- `sim.read("qvel")` returns a dict of copies; `["qvel"]` has shape `(nenv, nv)`.
- `sim.write(qvel=...)` needs a NumPy array of the Sim dtype, hence `.astype(sim.dtype)`.
- Every row now has its own start speeds, so every row falls in its own way.

### 2. Save and restore a file

- `sim.save(path)` writes the state of every row. An existing file is replaced.
- The file holds the integration state (`qpos`, `qvel`, `ctrl`, `time`, ...) and the state of every attached
  topic. It does not hold the model.
- `sim.restore(path)` puts it back. Restored rows run `forward`, so body positions are rebuilt.
- The guide says that steps after a restore give bitwise the same results as steps after the save. So
  `restore:` should print 0.
- A restore needs a Sim with the same model, dtype and attached Options. Anything else raises
  `ns.errors.StateError`, and nothing changes.

### 3. The same in memory

- `sim.get_state()` returns an `ns.State`: the same content as the file, kept in memory.
- `state.fields` names the saved fields. `state["qpos"]` is a read-only array with the row axis first.
- `sim.set_state(state)` puts it back. Use this inside a run; use files for checkpoints you keep.

### 4. Copy rows, branch a Sim

- `sim.clone(src_ids, dst_ids)` makes row `dst_ids[i]` an exact copy of row `src_ids[i]`. A source may repeat;
  a destination may not. `clone:` should print 0.
- Kinematic fields are copied as stored. Call `sim.forward(env_ids=dst_ids)` before reading them.
- The reset values of the destination rows are not copied: a later `sim.reset(dst_ids)` sends each row back
  to its own start. Their reset counts are not copied either.
- `sim.fork(path)` returns a new Sim with this Sim's model, device, dtype, `nenv` and Options, and the state
  of the file. `ns.load(path, like=sim)` does the same.
- The new Sims own their state. Stepping them never moves `sim`. Both started from the file of part 2, so
  both should match `first`.

### 5. Reset chosen rows

`sim.reset(env_ids=None, *, qpos=None, qvel=None, keyframe=None, policy=None)`:

- `sim.reset([0, 2])`: rows 0 and 2 go back to the model's start. Rows 1 and 3 keep their state.
- `keyframe=0`: start from the model's first keyframe. The humanoid file has three.
- `policy=`: a callable that picks each row's start. `ns.reset.JointUniform(pos=0.1, vel=0.1, seed=3)` adds
  uniform offsets of at most 0.1 to the position and the speed of every hinge and slide joint. Positions of
  limited joints stay inside the joint range.
- A reset does not recompute kinematic fields. `sim.forward()` does, before you read `xpos` or sensors.
- `sim.reset_counts()` counts resets per row. A new Sim reads 1 everywhere: the build made one reset. After
  part 5 every row has one more.
- A policy receives these counts as `episodes`. Counts are not saved: `restore` and `set_state` keep the
  Sim's own counts.

### 6. Randomisation on every reset

- `ns.randomize.Options(mass=(0.8, 1.2), friction=(-0.2, 0.2), seed=3)` is the step switch: it draws values
  on the host, and the step uses them. Passed in `options=`, it is attached when the Sim is built.
- `mass` scales every body mass by a factor in `[0.8, 1.2]`. `friction` adds an offset in `[-0.2, 0.2]` to
  the geom friction values; a result below 0 becomes 0. Each row draws its own values.
- By default all geoms of a row share one friction draw. `groups=` gives groups of geoms their own draws.
- At attach every row draws episode 0. Each `sim.reset` of a row draws its next episode (`on_reset=True` is
  the default).
- `rand.solver("randomize")` is the switch's handle. `handle.read("episodes", "body_mass")` returns a dict:
  `episodes` is `(nenv,)`, `body_mass` is `(nenv, nbody)`.
- After `rand.reset([0, 2])`, rows 0 and 2 show episode 1 and new masses; rows 1 and 3 are unchanged.
- Every draw is addressed by seed, row and episode. The same seed gives the same numbers on every device.

### 7. Randomisation after a restore

- The drawn values and each row's episode are topic state, so `rand.save` writes them.
- After `rand.restore(...)`, row 1 holds the saved episode again. Its next reset draws the same episode as
  before, so the program should print `True`.
- This holds when every row is restored onto itself (no `labels` or `selected` that move a row).

### 8. Drawing by hand with `on_reset=False`

- With `on_reset=False`, a reset puts each row's record back to its reset values, episode 0 included, and
  draws nothing.
- The handle's `draw(env_ids=None, *, episode=None)` draws new values now. Without `episode`, it draws one
  more than the row holds. After such a reset that is episode 1 every time, so pass `episode=` for new values.
- Here rows 0 and 1 draw episode 5, then `fixed.reset()` puts every row back to episode 0. `episodes after
  reset:` should print zeros.

## The shipped examples

Two scripts cover the same ground with more checks and a `summary.json`:

```bash
python examples/state/save_restore_fork.py
python examples/state/save_restore_fork.py --nenv 8 --steps 200
python examples/randomize/randomize_and_reset.py
python examples/randomize/randomize_and_reset.py --nenv 8 --steps 400
```

- `save_restore_fork.py` adds labels with `selected=`, the refusal of a file from another model, and how
  reset counts behave across restore and fork.
- `randomize_and_reset.py` adds the host functions (`ns.randomize.mass`, `ns.randomize.payload`,
  `ns.randomize.material`, `ns.randomize.apply_material`), a chain of reset policies and a custom policy.

## Things to keep in mind

- The step switch and `ns.rigid.Options(body_override=True)` cannot be attached to one Sim. The host
  functions need `body_override`; the switch replaces the same pass.
- `sim.fork` and `ns.load` need a file with the same number of environments as the Sim.
- A Sim with the switch attached cannot be restored with `remap=True`.
- On a trainium Sim made inside `ns.shards(...)` or `ns.envs_per_partition(G)` with G above 1, `restore`,
  `set_state` and `fork` copy the state through the host. Use them for setup and checkpoints, not every step.

## Try next

- The full reference: [State, resets and randomisation](../guide/state.md), with
  [Labels and selected rows](../guide/state.md#labels-and-selected-rows),
  [Reset policies](../guide/state.md#reset-policies), [Your own policy](../guide/state.md#your-own-policy) and
  [Host functions](../guide/state.md#host-functions).
- Resets inside a learning loop: [Tutorial 4](04-parallel-rl.md).
- Body tables and the rigid topic: [Rigid bodies](../topics/rigid.md).
- What does not work yet: [Known limits](../known-limits.md).
- API pages: [ns.Sim](../api/sim.md), [ns.State](../api/state.md), [ns.load](../api/load.md),
  [ns.reset](../api/reset.md), [ns.randomize](../api/randomize.md).
