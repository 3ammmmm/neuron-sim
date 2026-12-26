# Tutorial 9: Robotics tools

**Goal:** move an arm's tip to a different target in every environment with one inverse kinematics call,
drop a quadruped on stairs of rising difficulty, and load a USD stage and an MJCF file straight into a Sim.

## What you will learn

- How to solve inverse kinematics for a batch of environments with `Entity.inverse_kinematics`.
- How to read the answer (`IKResult`) and hold it with position servos.
- How to make tiled rough ground with `ns.terrain.grid` and add it with `Scene.add_terrain`.
- How to start a robot on a chosen tile, and measure its height above the ground under it.
- How to load a USD stage with `ns.usd.load`, and trace a joint limit back to its USD joint.
- How to load an MJCF file with `ns.Sim`.

Everything runs on the reference device (`device="cpu"`), which needs only the base install. Run the
program from the repository root: it reads `examples/assets/arm6.xml` and
`examples/assets/slider_pendulum.usda`.

## The full program

```python
import numpy as np

import neuron_sim as ns

NENV = 3

# 1. Inverse kinematics: a six-joint arm reaches one target per environment.
scene = ns.Scene()
scene.add_plane()
arm = scene.add_robot("examples/assets/arm6.xml", name="arm", fixed_base=True, kp=20.0, kv=2.0)
sim = scene.build(nenv=NENV, device="cpu")

angle = np.linspace(0.0, 2.0 * np.pi, NENV, endpoint=False)
targets = np.stack([0.35 * np.cos(angle), 0.35 * np.sin(angle), np.full(NENV, 0.5)], axis=1)  # (NENV, 3)
start = np.array([0.0, 0.4, 0.9, 0.0, 0.6, 0.0])                # a bent arm, in get_qpos order
result = arm.inverse_kinematics("hand", pos=targets, local_pos=(0.0, 0.0, 0.02),
                                init_qpos=start, iters=200, apply=True)
print("converged:", result.converged, "error (m):", result.error)
tip = arm.get_sites_pos("hand_tip")[:, 0]                       # (NENV, 3)
print("tip to target (m):", np.linalg.norm(tip - targets, axis=1))

arm.control_dofs_position(result.qpos)                          # the servos hold the answer
sim.step(100)
sim.forward()
print("tip drift (m):", np.linalg.norm(arm.get_sites_pos("hand_tip")[:, 0] - tip, axis=1))

# 2. Terrain: a quadruped dropped on stairs, one difficulty level per environment.
terrain = ns.terrain.grid(("flat", "random_uniform", "pyramid_stairs"), levels=NENV,
                          tile_size=(2.0, 2.0), horizontal_scale=0.1, seed=1)
scene = ns.Scene(dt=0.002)
scene.add_terrain(terrain)
dog = scene.add_robot(ns.asset("quadruped"), name="dog", world=False,
                      kp=35.0, kv=0.65, force_range=(-18.0, 18.0))
sim = scene.build(nenv=NENV, device="cpu")

dog.set_qpos(dog.keyframe("standing")["qpos"], zero_velocity=True)
dog.set_pos(terrain.origins[:, 2] + (0.0, 0.0, 0.3), zero_velocity=True)   # env r above tile (r, 2)
hinges = [name for name in dog.joints if dog.joint(name).type == "hinge"]
legs = dog.dofs(hinges)
dog.control_dofs_position(dog.get_dofs_position(legs)[0], legs)          # hold the standing angles
sim.step(500)

pos = dog.get_pos()                                             # (NENV, 3), the chassis
ground = terrain.height_at(pos[:, 0], pos[:, 1])                # (NENV,)
for r in range(NENV):
    print(terrain.kinds[r][2], terrain.difficulties[r][2], "above ground (m):", pos[r, 2] - ground[r])
print("sphere contact verified on:", ns.terrain.contact_shapes()["sphere"])

# 3. Model files: a USD stage and an MJCF file, each straight into a Sim.
usd_sim = ns.usd.load("examples/assets/slider_pendulum.usda", nenv=NENV, device="cpu")
usd_sim.step(200)
for row, source in sorted(ns.usd.limit_sources(usd_sim, 0).by_row.items()):
    print("limit row", row, source.name, source.side)

mjcf_sim = ns.Sim("examples/assets/arm6.xml", nenv=NENV, device="cpu")
print("entities:", mjcf_sim.entities(), "joints:", mjcf_sim.names("joint"))
```

Each part has a fuller example with command-line flags and a `summary.json` output. The terrain example
drops a ball on every tile instead of a quadruped:

```bash
python examples/robotics/inverse_kinematics_arm.py --nenv 8 --iters 200 --steps 100
python examples/terrain/terrain_grid.py --nenv 4 --steps 500
python examples/usd/usd_import.py --steps 400
```

<!-- figure: the arm in each environment with its hand_tip on the target circle, one frame per environment
side by side, after the solve of `python examples/robotics/inverse_kinematics_arm.py --nenv 8`. The example
writes only summary.json: add a scene camera and render the solved pose as in Tutorial 2. -->

## The program, part by part

### 1. Inverse kinematics

```python
arm = scene.add_robot("examples/assets/arm6.xml", name="arm", fixed_base=True, kp=20.0, kv=2.0)
result = arm.inverse_kinematics("hand", pos=targets, local_pos=(0.0, 0.0, 0.02),
                                init_qpos=start, iters=200, apply=True)
```

- `arm6.xml` is a six-joint arm made for the examples. Its bodies, base to tip, are `shoulder`, `upper`,
  `fore`, `wrist` and `hand`. `kp=20.0` gives every joint a position servo.
- `targets` is `(NENV, 3)`: one world-frame target per environment, on a circle 0.35 m around the base.
- `"hand"` is the link to move. `local_pos` is the point in the hand's frame that should reach the target:
  here 2 cm out, where the file puts the site `hand_tip`.
- `init_qpos` is the starting pose. With every joint at zero the arm points straight up, where the solver
  has no sideways direction to follow, so the program starts from a bent arm.
- The solver runs damped least squares in every environment at once, for at most `iters` steps.
- `apply=True` writes the answer into the simulation with zero velocities, then runs `sim.forward()`.
  With `apply=False` (the default) the state is left as it was.

The answer is an `IKResult`, one row per environment:

- `result.qpos`: `(NENV, arm.n_qpos)`, the best joint positions found.
- `result.error`: `(NENV,)`, the remaining error in metres and radians.
- `result.converged`: `(NENV,)` bool, `error <= tol` (default `tol=1e-4`).
- `result.pos_error`, `result.rot_error` and `result.iterations` give more detail.

A target out of reach ends with `converged` false and the closest pose found.

```python
tip = arm.get_sites_pos("hand_tip")[:, 0]
arm.control_dofs_position(result.qpos)
sim.step(100)
sim.forward()
```

- `get_sites_pos` returns `(n, k, 3)` site positions from the last kinematics pass; `[:, 0]` keeps the one
  site asked for.
- The arm has hinges only, so its `qpos` columns are its dofs. `result.qpos` can go straight to the servos.
- A position servo pushes only when there is an error, so gravity pulls the tip a little off target. The
  last line prints that drift.
- Positions read after a step describe the start of that step. `sim.forward()` brings them up to date.

### 2. Terrain for a legged robot

```python
terrain = ns.terrain.grid(("flat", "random_uniform", "pyramid_stairs"), levels=NENV,
                          tile_size=(2.0, 2.0), horizontal_scale=0.1, seed=1)
scene.add_terrain(terrain)
```

- `ns.terrain.grid` makes one column of tiles per kind and one row per difficulty level. Difficulty grows
  along +Y, from 0 to 1 by default.
- `horizontal_scale` is the spacing of the height samples in metres. `seed` fixes every random choice.
- `ns.terrain.KINDS` lists the nine built-in kinds. `ns.terrain.difficulty_params(kind, difficulty)` shows
  what a difficulty means for a kind, for example the step height of stairs.
- `scene.add_terrain` adds the grid as one fixed height field, centred on the origin. It returns the
  terrain's name, not an entity.

```python
dog = scene.add_robot(ns.asset("quadruped"), name="dog", world=False,
                      kp=35.0, kv=0.65, force_range=(-18.0, 18.0))
dog.set_qpos(dog.keyframe("standing")["qpos"], zero_velocity=True)
dog.set_pos(terrain.origins[:, 2] + (0.0, 0.0, 0.3), zero_velocity=True)
```

- The quadruped file brings its own height-field floor. `world=False` leaves it out, so the robot stands
  on this terrain.
- `terrain.origins[r, c]` is the centre of tile `(r, c)`, with the terrain height there. Column 2 is the
  stairs, so `terrain.origins[:, 2]` is `(NENV, 3)`: environment `r` starts 0.3 m above stairs of level `r`.
- `set_pos` takes `(n, 3)` or `(3,)` and moves the free base. A robot without a free joint raises
  `ControlError`.
- The program reads the standing angles back with `get_dofs_position` and sends them as servo targets.

```python
pos = dog.get_pos()
ground = terrain.height_at(pos[:, 0], pos[:, 1])
```

- `terrain.height_at(x, y)` is the bilinear height anywhere, in terrain-centred coordinates. The terrain
  sits at the origin here, so world and terrain coordinates are the same.
- The quadruped's feet are spheres. `ns.terrain.contact_shapes()` maps each shape to the devices on which
  its height-field contact is verified. Ellipsoids and cylinders have no height-field contact on any
  device: a model where one can touch the terrain is refused at build.

### 3. USD and MJCF files

```python
usd_sim = ns.usd.load("examples/assets/slider_pendulum.usda", nenv=NENV, device="cpu")
for row, source in sorted(ns.usd.limit_sources(usd_sim, 0).by_row.items()):
    print("limit row", row, source.name, source.side)
```

- The stage holds a ball on a limited vertical slider and a paddle on a hinge. The ball falls toward its
  lower limit. Once it rests there, the loop prints `/Slider:transZ lower`; before that there is no active
  row and nothing is printed.
- `ns.usd.load` returns a reset Sim. `ns.Sim(stage, ...)` does the same, and `ns.usd.compile(stage)` gives
  only the `mujoco.MjModel`.
- Joint names are prim paths with an axis suffix, such as `/Slider:transZ`.
- `ns.usd.limit_sources(sim, env)` names the USD joint and side (`"lower"` or `"upper"`) of every active
  limit row of one environment. Row numbers are valid for the current step only.
- Only USDA text is read. Export a binary `.usd`, `.usdc` or `.usdz` stage as `.usda` first.
- `ns.Scene` does not read USD. Use `ns.Sim` or `ns.usd.load` for a stage.

```python
mjcf_sim = ns.Sim("examples/assets/arm6.xml", nenv=NENV, device="cpu")
```

- `ns.Sim` takes an MJCF or URDF path, MJCF text, a USDA stage or a `mujoco.MjSpec`.
- Without a scene, `mjcf_sim.entities()` lists the named bodies whose parent is the world: here
  `("shoulder",)`. `mjcf_sim.entity("shoulder")` gives the same handle methods as a scene robot.
- To mix a file with other things, use `scene.add_robot`, which takes the same sources except USD.

### The other `ns.robotics` helpers

- `ns.robotics.inverse_kinematics(arm, "hand", pos=targets)` is the same solver, with the entity first.
- An orientation target goes in `quat` as `(w, x, y, z)`. A list of links solves several targets together.
- `ns.robotics.pose_error(pos, quat, target_pos=None, target_quat=None)` returns the `(..., 6)` error the
  solver uses: position difference, then rotation vector.
- `scene.add_drone` adds a quadrotor and returns a `ns.robotics.Drone`. Its rotors follow a
  `ns.robotics.RotorModel`, and `ns.robotics.drone_spec` builds the drone model on its own.

```python
# arm: the arm of part 1. hand_up: the hand's frame aligned with the world frame.
hand_up = (1.0, 0.0, 0.0, 0.0)
err = ns.robotics.pose_error(arm.get_links_pos("hand")[:, 0], arm.get_links_quat("hand")[:, 0],
                             target_quat=hand_up)               # (NENV, 6); first three are 0 here

scene = ns.Scene()
scene.add_plane()
drone = scene.add_drone(pos=(0.0, 0.0, 0.3))
sim = scene.build(nenv=NENV, device="cpu")
drone.set_rotor_speeds([drone.hover_speed()] * drone.n_rotors)   # rad/s, the speed that carries its weight
sim.step(100)
```

### When something is wrong

- A target of the wrong shape raises `ShapeError`.
- Selecting the dofs of a ball or free joint for the solver raises `ControlError`.
- A world geom of the robot file that a sensor or actuator names, left out by `world=False`, raises
  `SceneError`.
- A USD feature the reader does not handle raises `UnsupportedModelError`; a malformed stage raises
  `InvalidArgumentError`.

## Try next

- [Robotics guide](../guide/robotics.md): every argument of the solver, terrains, drones and
  reinforcement-learning batches.
- [USD import](../guide/usd.md): what a stage may hold, and deformable bodies from USD.
- [Tutorial 3: Control a robot](03-control.md): PD servos and keyframes in more depth.
- [`ns.robotics` API](../api/robotics.md), [`ns.terrain` API](../api/terrain.md) and
  [`ns.usd` API](../api/usd.md).
- [`ns.Entity` API](../api/entity.md) and [`ns.Scene` API](../api/scene.md).
- [Contact](../topics/contact.md): height-field contact by shape and device.
- [Known limits](../known-limits.md) and [Devices](../devices.md): what changes on `"simulator"` and
  `"trainium"`.
