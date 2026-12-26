# FAQ

Short answers to common questions, each with a pointer to the page that says more.

## Which device should I start with?

The reference device, `device="cpu"`. It needs only the base install, runs anywhere Python runs, and supports
float64 and almost every host-run term and variant. The exceptions need the simulator: the cable topic and
its advance variants, the terms of links that include a cable, the rigid term `resident_mocap_sequence`,
five queries that have no NumPy reference, and the render tool `render_world_pose`. Move to `"simulator"` to run the NKI kernels on a CPU, and to
`"trainium"` on a Trainium instance. The same code runs on all three. See [Devices](devices.md).

## Do I need a Trainium instance to develop?

No. The reference device and the NKI simulator both run on an ordinary machine (the simulator on Linux, or
in WSL2 on Windows). Develop and test there, then run the same script with `device="trainium"`. See
[Install](install.md).

## Can I run on a GPU?

No. Trainium is the only accelerator. Without one, use the reference device or the simulator.

## Why is the first trainium step slow?

The first step on trainium compiles the step's kernels and loads them onto the device. Later steps reuse
them. `scene.build(..., device="trainium")` does this during the build (its `warmup`, on by default on
trainium), so the first `sim.step()` after the build does not wait. A plain `ns.Sim` compiles at its first
`sim.step()`.

## How do I look at my simulation?

- `sim.camera(name).render()` returns rgb, depth, segmentation and normal images of every environment as
  NumPy arrays.
- `ns.VideoWriter` writes frames to a video file, or to PNG files without `imageio`;
  `camera.start_recording()` and `camera.stop_recording(path)` collect them for you.
- `ns.preview(sim, env=0)` draws one environment with MuJoCo's own renderer, for debugging.

There is no interactive viewer. See the [Quick start](quickstart.md) and [Rendering](guide/rendering.md).

## Why is my path-traced image black?

The path tracer uses no headlight and no ambient light, and its default background is black. A model with no
light and no emissive material renders black. Add a light (`scene.add_light`, or
`ns.render.PathLight` in `ns.render.PathTrace(lights=...)`), an emissive material, an environment
(`PathTrace(environment=...)`) or a background colour (`PathTrace(background=...)`). Also check that the geoms
you expect are in a visible geom group: groups 3 to 5 are hidden by default. See
[Rendering](guide/rendering.md).

## How do I add or move a camera?

Add cameras before the build with `scene.add_camera(name, pos=..., lookat=..., resolution=(width, height))`.
All cameras of a scene share one resolution. After the build, move one with
`camera.set_pose(pos=..., lookat=...)`, for every environment or for some (`env_ids=`); the new pose shows at
the next step, or at once with `camera.render(refresh=True)`. A camera from a model file can be moved only
when it sits on a mocap body.

## What does an operator status mean?

Each operator has one status, copied from a fixed table in its declaration:

- **verified on Trainium**: exercised on Trainium by a test;
- **verified in the NKI simulator**: its kernel was verified in the NKI simulator, not on Trainium;
- **reference only**: no kernel of it was verified in the simulator or on Trainium.

A `"reference"` operator that is host code with no kernel reads **host code, no kernel**, and one with an
unverified kernel and no NumPy reference reads **kernel not verified, no reference**. Both still have status
`"reference"`.

Running an operator never changes its status. `ns.ops.get(name).verified` gives it in words. See
[Concepts](concepts.md) and the [operator catalogue](operators/index.md).

## Why was my option or term refused on trainium?

Many terms and step variants run on the host, around or inside the step, on the reference device and the
simulator. The trainium step program has no kernel for them, so attaching them on trainium raises an error that
names them. Run that configuration on `"cpu"` or `"simulator"`, or leave the option out. [Devices](devices.md)
lists the host-run parts by topic.

## Why does `envs_per_partition` raise?

`ns.envs_per_partition(G)` with G above 1 packs G environments into each partition of the fused step. It is
never dropped silently: anything that cannot run it raises. That covers a step that does not fit in on-chip
memory (the error names the largest G that fits), a model the fused step cannot build, and topic extensions
and renders. On trainium, dynamics queries, inverse dynamics, inverse kinematics and indexed resets with a
pose stream also need G = 1. `sim.forward()` and `scene.build(...)` work with any G: on the simulator the
forward runs with one environment per partition, and on trainium packed state is copied through the host. See
[Speed and benchmarks](guide/speed.md).

## How do I reset only some environments?

Pass their row indices: `sim.reset(env_ids=[3, 7])`. The other environments do not change. `qpos=`, `qvel=`
and `keyframe=` choose the start state, and `policy=` takes a reset policy such as
`ns.reset.JointUniform(pos=0.1)` or your own function `policy(sim, env_ids, start, episodes)`. See
[State, resets and randomisation](guide/state.md).

## How do I save and resume?

`sim.save(path)` writes the state of every environment, and `sim.restore(path)` reads it back into a Sim with
the same model, dtype and Options. `sim.get_state()` and `sim.set_state(state)` do the same in memory.
`sim.fork(path)` and `ns.load(path, like=sim)` make a new Sim with the saved state. See
[State, resets and randomisation](guide/state.md).

## Where are the benchmark numbers?

Speed numbers are published with each release, together with the method: the hardware, the solver settings,
the scene and environment count, and how the results were checked. The benchmark scripts are in
`tools/bench/` (`tools/bench/README.md` describes the scenes, the timing and the commands). See
[Speed and benchmarks](guide/speed.md).

## What is the licence?

See `LICENSE` in the root of the source tree: today the source is available for reference only. Files adapted
from other projects keep their original copyright lines and say where they come from; `THIRD_PARTY_NOTICES.md`
lists them.

## What do the first errors mean?

The errors a new user meets first: what was done, what is printed and what to do. Text that depends on the
call is shown as `...`. Most of these errors are subclasses of `ns.Error`; the ones that are not say so.
[Concepts](concepts.md#errors) lists every error class.

### An unknown device name

You passed a device name that is not one of the three, such as `gpu`, to `ns.Sim`, `scene.build` or
`ns.GymBatch`. You see:

```text
neuron_sim.errors.DeviceError: Unknown device '...'; expected 'cpu', 'simulator' or 'trainium' (also accepted: 'reference', 'trn')
```

`ns.ops.run` says `device must be 'cpu', 'simulator' or 'trainium' (also accepted: 'reference', 'trn'), not '...'`.

What to do:

- Use one of those names; case does not matter.
- float64 runs on `"cpu"` only. On the other two devices `dtype=np.float64` raises
  `ns.errors.InvalidTypeError` with the message `device "..." requires float32`.
- `python -m neuron_sim.ops.toolchain --require` takes `reference`, `simulator` or `trainium`, not `cpu` or
  `trn` (see [Install](install.md#check-the-install)).

### An unknown model name

You asked `ns.asset` for a name that does not ship with the package, such as `robot_arm`. You see a builtin
`FileNotFoundError`, not an `ns.Error`:

```text
FileNotFoundError: no shipped model named '...'; available names: ...
```

`scene.add_robot` with such a name raises `ns.errors.SceneError` with the message
`no file or shipped model named '...'; shipped models: ...`.

`ns.Sim` takes a path or MJCF text, not a model name. `ns.Sim("humanoid")` raises
`ns.errors.InvalidArgumentError`:

```text
neuron_sim.errors.InvalidArgumentError: no file named 'humanoid'; ns.Sim takes a path or MJCF text: for the shipped model pass ns.asset('humanoid')
```

A name that is not shipped gets the list of accepted inputs and, when one is close, a `did you mean` hint that names the closest shipped model.

What to do: pick a name from `ns.assets.names()` (`"arm"`, `"humanoid"`, `"quadruped"`, `"drone"`, ...), or
pass the path of your own MJCF or URDF file.

### An array of the wrong shape

You called `arm.set_dofs_position(np.zeros(16))` on the quick start's arm, which has 16 environments and 24
hinge dofs. You see:

```text
neuron_sim.errors.ShapeError: position must have shape (16, 24) or (24,), got (16,)
```

The source formats it as `... must have shape (n, k) or (k,), got ...`. The first word is the argument:

- `position` and `velocity`: `set_dofs_position` and `set_dofs_velocity`;
- `target` and `force`: `control_dofs_position`, `control_dofs_velocity` and `control_dofs_force`;
- `qpos`, `qvel`, `ctrl`, `pos` and `quat`: `set_qpos`, `set_qvel`, `control`, `set_pos` and `set_quat`.

What to do:

- Pass `(n, k)` values, one `(k,)` row used in every environment, or one number.
- `n` is the number of selected environments: `len(env_ids)`, or `nenv`.
- `k` is the number of selected dofs. With `dofs=`, it is `len(entity.dofs(dofs))`. Without it,
  `set_dofs_position` selects every hinge and slide dof, and `control_dofs_position` every dof that has a
  position actuator. `entity.dof_names` lists the dof names.
- When `n` equals `k`, an `(n,)` array is taken as one value per dof, not one per environment. For one value
  per environment, pass shape `(n, 1)`.

`sim.write` is stricter: every value must be a NumPy array of the Sim's dtype and of shape
`(len(env_ids), ...)` of the field. `np.zeros(...)` makes float64, so on a float32 Sim
`sim.write(ctrl=np.zeros((16, nu)))` raises:

```text
neuron_sim.errors.InvalidTypeError: ctrl must be a NumPy array with dtype float32; got dtype float64. Convert it with np.asarray(value, dtype=np.float32)
```

A wrong shape raises `ns.errors.ShapeError` with the message `... must have shape (...), got (...)`.

### A handle used before the build

You called `arm.get_qpos()` or `camera.render()` on a handle that `scene.add_robot` or `scene.add_camera`
returned, or read `scene.sim`, before `scene.build(...)`. You see one of:

```text
neuron_sim.errors.NotBuiltError: entity '...' is not built yet; call scene.build() first
neuron_sim.errors.NotBuiltError: camera '...' is not built yet; call Scene.build() first
neuron_sim.errors.NotBuiltError: deformable '...' is not built yet; call scene.build() first
neuron_sim.errors.NotBuiltError: the scene is not built yet; call scene.build() first
```

What to do: build the scene first; the handles work from then on. The opposite mistakes raise
`ns.errors.SceneError`:

```text
neuron_sim.errors.SceneError: the scene is already built; call ... before build(), or make a new Scene
neuron_sim.errors.SceneError: the scene is already built; build() runs once per Scene. Use scene.sim, or make a new Scene
```

The first comes from an `add_*` call after the build, the second from a second build.

### An unknown entity, joint, camera or field name

You called `sim.entity("am")`, `arm.joint("wrist")`, `sim.camera("frnt")` or `sim.read("qpos2")`. You see,
for example:

```text
neuron_sim.errors.UnknownNameError: unknown entity '...'; did you mean '...'? Entities: ...
neuron_sim.errors.UnknownNameError: entity '...': unknown joint '...'; did you mean '...'? Joints: ...
neuron_sim.errors.UnknownNameError: unknown camera '...'; the model has no cameras; add one with Scene.add_camera or a <camera> element in the model
neuron_sim.errors.FieldError: unknown field '...'; did you mean '...'? Fields: ...
```

- A part of an entity (joint, dof, link, site, keyframe) is named with the entity first.
- Without a close name, the `did you mean` part is left out.
- `sim.joint` and `sim.sensor` also take a short name. When several full names end with it, they raise
  `joint name '...' is ambiguous: it ends '...', '...'; give the full name` (`sensor name` for a sensor),
  where the list after `it ends` holds the full names that end with the short name.

What to do: use a listed name. The names inside a robot file work with or without the entity prefix
(`"rh_WRJ1"` or `"arm/rh_WRJ1"`). The lists: `sim.entities()`, `sim.cameras()`, `sim.fields()`, and on an
entity `links`, `joints`, `dof_names`, `sites` and `keyframes`.

### A missing optional package

OpenGL, for `ns.preview`:

```text
neuron_sim.errors.DependencyError: could not create an OpenGL context for the preview (...); on a machine without a display set MUJOCO_GL=egl or MUJOCO_GL=osmesa before MuJoCo is imported
```

Start Python with the variable set, for example `MUJOCO_GL=egl python my_script.py`.

trimesh, for surface meshes other than OBJ and STL (`scene.add_deformable(..., mesh="part.ply")`):

```text
neuron_sim.errors.DependencyError: ...: reading '...' files needs the optional package trimesh; install it with: pip install trimesh. OBJ and STL files are read without it.
```

Install trimesh, or convert the file to OBJ or STL.

imageio, for video files. `ns.VideoWriter("run.mp4")` and `camera.stop_recording("run.mp4")` do not raise.
They warn, then write `run_frames/frame_00000.png`, `frame_00001.png`, ...:

```text
UserWarning: could not write ... (imageio with ffmpeg is not available); writing PNG frames to ... instead. pip install imageio[ffmpeg] to write video files
```

Run `pip install "imageio[ffmpeg]"` to get MP4 files.

SciPy, for `ns.contact.Options(nonconvex=True)`. `ns.Sim(...)` or `scene.build(...)` with that option stops
with:

```text
neuron_sim.errors.DependencyError: contact Options(nonconvex=...) splits meshes with SciPy, which is not installed; install the mesh extra: pip install ".[mesh]" (in the root of the source tree) or pip install scipy
```

Install the `mesh` extra (`pip install ".[mesh]"` in the root of the source tree) or `pip install scipy`.

The NKI toolchain, on `"simulator"` or `"trainium"`. A call that needs a kernel raises `ToolchainMissing`, a
`ModuleNotFoundError` from `neuron_sim.ops`, not an `ns.Error`:

```text
neuron_sim.ops.registry.ToolchainMissing: ...: the kernel role is NKI code and the NKI toolchain cannot be imported on this machine (...). Listing, metadata and the NumPy references that do not import a kernel work without it. ... Install: pip install ".[...]" --extra-index-url https://pip.repos.neuron.amazonaws.com (in the root of the source tree; see docs/install.md)
```

The part after the first sentence says what is wrong with `nki`, `neuronx-cc` or `nrtpy`, and gives the
install command. Run it, then `python -m neuron_sim.ops.toolchain --require simulator` (see
[Install](install.md#troubleshooting)).

A Sim or a built scene raises the same `ToolchainMissing`. On `"simulator"` its first step or forward raises
it. On `"trainium"` `ns.Sim(...)` or `scene.build(...)` raises it as soon as the state is placed on the device:

```text
neuron_sim.ops.registry.ToolchainMissing: device="simulator" runs '...' as NKI kernels, and the NKI toolchain cannot be imported on this machine (...). ... Install: pip install ".[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com (in the root of the source tree; see docs/install.md). Check with: python -m neuron_sim.ops.toolchain --require simulator. device="cpu" runs the same model without the toolchain.
neuron_sim.ops.registry.ToolchainMissing: device="trainium" runs the kernels through the Neuron runtime nrtpy, which cannot be imported (...). ... Install: pip install ".[trn]" ...
```

On a machine without a Trainium device, `device="trainium"` raises `ns.errors.DeviceError` instead:

```text
neuron_sim.errors.DeviceError: device="trainium" needs a Trainium instance (/dev/neuron0 not found); use device="simulator" or device="cpu" on this machine, or check it with python -m neuron_sim.ops.toolchain --require trainium
```

### A feature that does not run on this device

A cable body on `"cpu"`: `scene.build(device="cpu")` raises

```text
neuron_sim.errors.SceneError: cable body '...': ... does not run on device 'cpu'; it runs on 'simulator', 'trainium'. A cable runs on the simulator and on trainium: build the scene with device='simulator' or device='trainium'.
```

A host-run term or variant on `"trainium"`: attaching it raises `NotImplementedError` with a message that names
it and, in most topics, the devices it runs on. See
[Why was my option or term refused on trainium?](#why-was-my-option-or-term-refused-on-trainium) and
[Devices](devices.md).

### A term given as one name

You wrote `ns.rigid.Options(terms="noninertial_frame_load")`, without the comma that makes a tuple. Attaching
it raises `ns.errors.OptionsError` (also a `ValueError`):

```text
neuron_sim.errors.OptionsError: rigid Options.terms: terms is a tuple of operator names or ops.Use values, not str 'noninertial_frame_load'; write terms=('noninertial_frame_load',) with the comma
```

An unknown term name, or a name that is not selected through `terms`, raises `ns.errors.OptionsError` that
says why and, when there is one, the call that selects it. An item that is neither a name nor an `ns.ops.Use`
(`terms=(3,)`) raises `ns.errors.InvalidTypeError` (also a `TypeError`). Terms given as a generator,
`map(...)` or `iter(...)` can be read only once, so they raise `ns.errors.OptionsError` too: write
`terms=tuple(...)` or a list. Every topic checks its terms this way
in `sim.attach`, before anything is attached; the Options of cloth, constraint, coupling and render check one
name or one `ns.ops.Use` given alone as soon as they are made.
