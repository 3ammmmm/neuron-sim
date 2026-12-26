# Tutorial 3: Control a robot

**Goal:** make a quadruped stand on its keyframe pose and swing its legs on PD position servos, in a batch
of environments, while you read the tracking error and the joint forces.

## What you will learn

- How to give every joint a PD position servo with `kp`, `kv` and `force_range` in `Scene.add_robot`.
- How to start from a pose stored in the robot file (a keyframe).
- How to pick joints by name and get their dof indices.
- How to send position targets with `control_dofs_position`, a different target in each environment.
- How to read joint positions, joint forces and the body height back.

Everything runs on the reference device (`device="cpu"`), which needs only the base install.

## The full program

This is a short version of `examples/tutorials/03_pd_control.py`, without its command-line flags and
`summary.json` output.

```python
import numpy as np

import neuron_sim as ns

LEGS = ("front_right", "front_left", "hind_right", "hind_left")
JOINTS = [f"{part}_{leg}" for leg in LEGS for part in ("abduction", "hip", "knee")]
AMPLITUDE = np.tile([0.0, 0.15, 0.3], len(LEGS))   # swing per joint (rad): hips and knees only
FREQUENCY = 2.0                                     # Hz
NENV, STEPS = 4, 400

# 1. Scene: the quadruped with a position servo on each of its twelve joints.
scene = ns.Scene(dt=0.002)
dog = scene.add_robot(ns.asset("quadruped"), name="dog", fixed_base=False,
                      kp=35.0, kv=0.65, force_range=(-18.0, 18.0))

# 2. Build, then look at what can be controlled.
sim = scene.build(nenv=NENV, device="cpu")
print("dofs:", dog.dof_names)
print("control:", {name: kinds for name, kinds in dog.control_kinds().items() if kinds})

# 3. Start pose: the file's "standing" keyframe, the body lifted to 0.3 m.
print("keyframes:", dog.keyframes)
standing = dog.keyframe("standing")
dog.set_qpos(standing["qpos"], zero_velocity=True)
dog.set_pos([0.0, 0.0, 0.3], zero_velocity=True)
dofs = dog.dofs(JOINTS)
stand = dog.get_dofs_position(dofs)[0]              # (12,): the standing angles, in JOINTS order

# 4. Control loop: a sine around the standing pose, one phase per environment.
phase = 2 * np.pi * np.arange(NENV) / NENV
for step in range(1, STEPS + 1):
    t = step * sim.timestep
    target = stand + AMPLITUDE * np.sin(2 * np.pi * FREQUENCY * t + phase)[:, None]   # (NENV, 12)
    dog.control_dofs_position(target, dofs)
    sim.step()
    if step % 50 == 0:
        error = dog.get_dofs_position(dofs) - target                # (NENV, 12) rad
        force = np.abs(dog.get_dofs_force(dofs)).max(axis=1)         # (NENV,) N m
        height = dog.get_pos()[:, 2]                                 # (NENV,) m
        rms = np.sqrt(np.mean(error ** 2, axis=1))
        print(step, np.round(rms, 3), np.round(force, 2), np.round(height, 3))
```

Run the full example from the repository root:

```bash
python examples/tutorials/03_pd_control.py
python examples/tutorials/03_pd_control.py --device trainium --nenv 64 --steps 1000
```

<!-- figure: tracking RMS and body height per environment against step, plotted from the "log" entries of
03_pd_control_out/summary.json written by `python examples/tutorials/03_pd_control.py` -->

## The program, part by part

### 1. The scene and the PD gains

```python
scene = ns.Scene(dt=0.002)
dog = scene.add_robot(ns.asset("quadruped"), name="dog", fixed_base=False,
                      kp=35.0, kv=0.65, force_range=(-18.0, 18.0))
```

- `ns.Scene(dt=0.002)` starts an empty world with a 2 ms time step.
- `ns.asset("quadruped")` is the path of a robot file shipped with the package.
- The file brings its own height-field floor (bumps up to 5 cm), so this scene adds no plane.
- `fixed_base=False` gives a free joint to any top-level body that has none. The quadruped's body already
  has a free joint, so it stays free to fall and walk.
- `kp=35.0` asks for a position servo on every hinge and slide joint. Each servo is named like its joint.
  The file's own actuators on those joints are removed.
- A position servo applies `kp * (target - q) - kv * qdot`. So `kp` is the stiffness (N m per rad) and `kv`
  the damping (N m per rad/s).
- `force_range=(-18.0, 18.0)` clips each servo's force to 18 N m either way.
- These are the same gains and limit as the file's own servos, so the robot behaves as its file intends.

Each of `kp`, `kv` and `force_range` also takes one value per joint, or a mapping from joint name to
value. A mapping for `kp` must cover every joint that gets a position servo. Stiffer knees, for example,
in place of the `add_robot` call above (a second robot named `"dog"` in the same scene raises `SceneError`):

```python
kp = {joint: 50.0 if joint.startswith("knee") else 35.0 for joint in JOINTS}
dog = scene.add_robot(ns.asset("quadruped"), name="dog", fixed_base=False,
                      kp=kp, kv=0.65, force_range=(-18.0, 18.0))
```

The gains are fixed at build time and are the same in every environment.

### 2. Build and look

```python
sim = scene.build(nenv=NENV, device="cpu")
print("dofs:", dog.dof_names)
print("control:", {name: kinds for name, kinds in dog.control_kinds().items() if kinds})
```

- `scene.build` compiles the scene once and returns the `Sim` with `NENV` copies of the world.
- `dog` works only after the build: it is bound to that `Sim`.
- `dog.dof_names` lists the dofs in order. The free joint's six dofs come first, named `"<joint>:<k>"`.
- `dog.control_kinds()` maps each dof name to the kinds of actuator that drive it. The comprehension keeps
  only the driven dofs; each of the twelve leg joints should show `("position",)`.

### 3. Start from a keyframe

```python
standing = dog.keyframe("standing")
dog.set_qpos(standing["qpos"], zero_velocity=True)
dog.set_pos([0.0, 0.0, 0.3], zero_velocity=True)
dofs = dog.dofs(JOINTS)
stand = dog.get_dofs_position(dofs)[0]
```

- A scene keeps the keyframes of a robot file on the entity. `dog.keyframes` lists their names.
- `dog.keyframe(name)` returns `{"qpos": ..., "qvel": ...}` in the order of `get_qpos` and `get_qvel`.
- `set_qpos(..., zero_velocity=True)` writes the pose in every environment and zeroes the velocities.
- The keyframe stands the body at 0.21 m. `set_pos` moves the free base to 0.3 m instead, so the robot
  drops onto the bumps.
- `dog.dofs(JOINTS)` turns joint names into dof indices, in the order given. Names work with or without
  the `"dog/"` prefix. An unknown name raises `UnknownNameError` and suggests close names.
- `get_dofs_position(dofs)` returns an `(NENV, 12)` array of joint angles in radians. All rows are equal
  here, so `[0]` keeps one row: the standing angles, `(abduction, hip, knee) = (0, 0.5, 1.0)` per leg.

### 4. Send targets and read back

```python
target = stand + AMPLITUDE * np.sin(2 * np.pi * FREQUENCY * t + phase)[:, None]
dog.control_dofs_position(target, dofs)
sim.step()
```

- `sim.timestep` is the time step in seconds, so `t` is the simulated time.
- `phase` has one value per environment. `[:, None]` makes the sine `(NENV, 1)`, so `target` is
  `(NENV, 12)`: each environment swings its legs with its own phase.
- `control_dofs_position(target, dofs)` writes the targets into the position servos of those dofs.
  A target can also be `(12,)`, the same in every environment.
- `sim.step()` advances every environment by one step. `sim.step(n)` advances by `n`.

Reading the state back:

- `get_dofs_position(dofs) - target` is the tracking error per joint.
- `get_dofs_force(dofs)` is the generalized force the actuators applied to each dof in the last step,
  `(NENV, 12)`. Each leg joint has one servo here, so this is the servo force, within `force_range`.
- `dog.get_pos()` is the `(NENV, 3)` position of the free base; column 2 is the height.

### Useful variations

- Leave out `dofs` to drive every dof that has a position servo: `dog.control_dofs_position(target)`.
- Drive one joint by name: `dog.control_dofs_position([0.8], "knee_front_left")`.
- Drive some environments only: `dog.control_dofs_position(stand, dofs, env_ids=[0, 1])`.
- Control only some joints: `add_robot(..., kp=35.0, joints=["hip_front_left", "knee_front_left"])`. The
  other joints keep the file's own actuators.
- Mix kinds per joint with `control={"knee_front_left": "velocity"}` and drive that joint with
  `control_dofs_velocity`; a velocity servo uses `kv` as its gain, so `kv` must be above 0. A `"force"`
  joint is a motor, driven with `control_dofs_force`. See `examples/actuation/control_modes.py`.

### When something is wrong

- A dof with no actuator of the asked kind raises `ControlError`. The message names the dof and the kinds
  it has.
- A target of the wrong shape raises `ShapeError`.
- `joints` or `force_range` without `kp`, `kv` or `control` raises `SceneError`.

## Try next

- [Actuation and PD control](../topics/actuation.md): every argument of the PD servos, the drives of
  `ns.actuation.Options` and per-environment gains.
- [Robotics guide](../guide/robotics.md): keyframes, sites, joints by name and inverse kinematics.
- [`ns.Entity` API](../api/entity.md): every method used above.
- [`ns.Scene` API](../api/scene.md): `add_robot` and `build`.
- [Devices](../devices.md): what changes on `"simulator"` and `"trainium"`.
