# Tutorial 1: Hello neuron-sim

**Goal:** drop a humanoid onto a ground plane in a batch of environments, each with its own start, and read
where it ends up.

What you will learn:

- how to check that the install works;
- how to compose a scene with a ground plane and a robot, then build it into one `ns.Sim`;
- how one Sim holds many environments, and how to give each one its own start;
- how to step the batch and read the state back as NumPy arrays.

Everything here runs on the reference device (`device="cpu"`). It needs only the base install.

## Before you start: check the install

From the root of the source tree, after `pip install .` (see [Install](../install.md)):

```bash
python -m neuron_sim.ops.toolchain --require reference
```

- It prints the versions of Python, NumPy, MuJoCo and the toolchain packages, and for each device `ready` or
  why not.
- `--require reference` asks about the device this tutorial uses. That device needs no toolchain package,
  so it always shows `ready`. Check instead that the `numpy` and `mujoco` lines show a version, not
  `not installed`.
- The report calls it `reference`; in code you pick it with `device="cpu"` (or `device="reference"`).

## The full program

```python
import numpy as np
import neuron_sim as ns

NENV = 4              # environments in the batch
STEPS = 300           # steps of 0.002 s each
START_HEIGHT = 1.35   # torso height at the start (m)
MAX_TILT = 0.2        # tilt of the last environment about the x axis (rad)

# 1. Compose: an empty scene with a 2 ms time step.
scene = ns.Scene(dt=0.002)

# 2. The humanoid. Its file brings its own ground plane, the floor at z = 0.
robot = scene.add_robot(ns.asset("humanoid"), name="humanoid", fixed_base=False)

# 3. Build one Sim with NENV environments on the reference device.
sim = scene.build(nenv=NENV, device="cpu")
print(sim)
print(robot.name, robot.n_dofs, robot.links[:5])

# 4. A different start per environment: the same height, a growing tilt about x.
tilt = MAX_TILT * np.arange(NENV) / (NENV - 1)
quat = np.stack([np.cos(tilt / 2), np.sin(tilt / 2), np.zeros(NENV), np.zeros(NENV)], axis=1)
robot.set_pos(np.tile([0.0, 0.0, START_HEIGHT], (NENV, 1)), zero_velocity=True)
robot.set_quat(quat)

# 5. Step, and read the torso height of every environment every 50 steps.
for step in range(1, STEPS + 1):
    sim.step()
    if step % 50 == 0:
        height = robot.get_pos()[:, 2]
        print(f"step {step:4d}  torso height (m): {np.round(height, 3)}")

# 6. Read the final state.
print("position", robot.get_pos())   # (NENV, 3)
print("velocity", robot.get_vel())   # (NENV, 3)
print("quaternion", robot.get_quat())  # (NENV, 4), (w, x, y, z)
```

The same program, with command-line options and a `summary.json` file, ships as a script:

```bash
python examples/tutorials/01_hello.py --device cpu --nenv 4 --steps 300
```

<!-- figure: torso height of each environment against the step, read from 01_hello_out/summary.json after
`python examples/tutorials/01_hello.py --device cpu --nenv 4 --steps 300` (one line per environment) -->

## The program, part by part

### 1. An empty scene

```python
scene = ns.Scene(dt=0.002)
```

- `ns.Scene()` starts an empty world. Nothing is simulated yet: the scene only records what you add.
- `dt` is the time step in seconds. A robot file's own `<option>` settings are not used; the scene's are.

### 2. A ground plane and a humanoid

```python
robot = scene.add_robot(ns.asset("humanoid"), name="humanoid", fixed_base=False)
```

- `ns.asset("humanoid")` is the path of a model file that ships with the package.
  `ns.assets.names()` lists the other shipped models.
- `scene.add_robot(...)` adds everything in the file's world body. For this file that includes a plane
  geom called `floor` at z = 0. That plane is the ground of this scene.
- `name="humanoid"` names the entity. Every name from the file gets the prefix `"humanoid/"` in the model:
  body `torso` becomes `humanoid/torso`. The entity handle accepts names with or without the prefix.
- `fixed_base=False` gives a free joint to every top-level body that has no joint. The torso already has
  one, so here it only says the robot is free to fall.
- The call returns an entity handle. It works once the scene is built.

Why there is no `scene.add_plane()` here:

- In this file the body capsules do not collide at all. Only the four foot capsules touch the ground,
  through contact pairs that name the file's `floor`.
- `scene.add_plane()` adds a plane called `"ground"`. To use it, you would add the robot with `world=False`,
  which leaves out the file's floor and every contact pair that names it.
- The humanoid would then have no contact with any ground and would fall through. So keep the file's floor.
- For a robot whose geoms collide in the usual way, `scene.add_plane()` with `world=False` is the normal
  pattern. [The file's world body](../guide/robotics.md#the-files-world-body) explains both.

### 3. Build the batch

```python
sim = scene.build(nenv=NENV, device="cpu")
print(sim)
print(robot.name, robot.n_dofs, robot.links[:5])
```

- `scene.build` compiles the model once and returns an `ns.Sim`. A scene is built once.
- `nenv` is the number of environments. Each one holds the same model and its own state. Every array you
  read has the environment axis first.
- `device="cpu"` runs the NumPy reference on the host. `"simulator"` and `"trainium"` run the same code on
  the NKI kernels; see [Devices](../devices.md).
- `print(sim)` shows the number of environments, the device and the model sizes (`nq`, `nv`, `nu`).
- `robot.n_dofs` is the number of velocity coordinates of the humanoid: 6 for the free joint plus 21 hinges,
  so 27. `robot.links` lists its bodies in model order, without the prefix; the first is `torso`, the base
  link.

<!-- figure: the four environments at the start, one image each, from
`ns.write_png(f"start_{e}.png", ns.preview(sim, env=e, camera="humanoid/side"))` for e in range(4), run after
step 4 of the program, with MUJOCO_GL=egl on a machine without a display -->

### 4. A different start per environment

```python
tilt = MAX_TILT * np.arange(NENV) / (NENV - 1)
quat = np.stack([np.cos(tilt / 2), np.sin(tilt / 2), np.zeros(NENV), np.zeros(NENV)], axis=1)
robot.set_pos(np.tile([0.0, 0.0, START_HEIGHT], (NENV, 1)), zero_velocity=True)
robot.set_quat(quat)
```

- `tilt` holds one angle per environment, from 0 (upright) to `MAX_TILT`.
- `quat` turns each angle into a quaternion `(w, x, y, z)` about the x axis: one row per environment.
- `robot.set_pos(pos, zero_velocity=True)` moves the free base. `pos` is `(nenv, 3)`, one row per environment,
  or `(3,)` for the same position everywhere. `zero_velocity=True` also sets the six base velocities to zero.
- `robot.set_quat(quat)` turns the free base. It takes `(nenv, 4)` or `(4,)` and normalises each quaternion
  before writing.
- Both take `env_ids=` to write only some environments. A wrong shape raises `ns.errors.ShapeError`.
- `START_HEIGHT` is a little above the file's standing pose (torso at 1.282 m), so the feet start in the air.

### 5. Step and watch

```python
for step in range(1, STEPS + 1):
    sim.step()
    if step % 50 == 0:
        height = robot.get_pos()[:, 2]
```

- `sim.step()` advances every environment by one time step, together. `sim.step(50)` would advance by 50.
- `robot.get_pos()` returns the world position of the base link, `(nenv, 3)`. Column 2 is the height.
- The file's motors get no control in this program, so nothing holds the humanoid up. Expect the heights to
  fall as it lands, and to differ between environments, since each one started with another tilt.

### 6. Read the state

```python
print("position", robot.get_pos())   # (NENV, 3)
print("velocity", robot.get_vel())   # (NENV, 3)
print("quaternion", robot.get_quat())  # (NENV, 4), (w, x, y, z)
```

- `get_pos`, `get_vel` and `get_quat` read the base link: position, linear velocity in the world frame and
  orientation. `get_ang` gives the angular velocity.
- For a free base all four read the current state exactly. Each takes `env_ids=` to read some rows only.
- `robot.get_qpos()` and `robot.get_qvel()` return all of the humanoid's coordinates, `(nenv, robot.n_qpos)`
  and `(nenv, robot.n_dofs)`.
- `sim.read("qpos", "qvel")` returns the whole model's state as `{name: array}`; see
  [Quick start](../quickstart.md#a-model-file).

## Try next

- Run it on another device: `python examples/tutorials/01_hello.py --device simulator --nenv 8 --steps 500`
  (needs the `simulator` extra; see [Install](../install.md#the-nki-simulator)).
- Start every environment from a keyframe of the file with `robot.keyframe(name)`:
  [Keyframes](../guide/robotics.md#keyframes).
- Put environments back in their start state with `sim.reset`: [Resets](../guide/state.md#resets).
- Drive the joints instead of letting the humanoid fall: [Actuation and PD control](../topics/actuation.md),
  then `examples/tutorials/02_parallel_rl.py` for a parallel loop.
- The ideas behind Scene, Sim and environments: [Concepts](../concepts.md).
- The physics behind this tutorial: [Rigid bodies](../topics/rigid.md) and [Contact](../topics/contact.md).
- API pages: [`ns.Scene`](../api/scene.md), [`ns.Sim`](../api/sim.md), [`ns.Entity`](../api/entity.md),
  [`ns.asset`](../api/asset.md), [`ns.assets`](../api/assets.md).
- Something failed? [What the first errors mean](../faq.md#what-do-the-first-errors-mean).
- The next tutorial in the series: [Tutorial 2](02-visualize.md).
