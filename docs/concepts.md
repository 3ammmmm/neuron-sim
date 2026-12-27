# Concepts

This page explains the main ideas of the engine: scenes and simulations, environments, devices, physics
topics and their `Options`, terms, queries and tools, several topics in one simulation, coupling links,
operators and errors. Code on this page uses `import neuron_sim as ns` and runs on the reference device.

## Scene and Sim

A simulation is made in two phases: compose, then build.

- **`ns.Scene`** composes. It records robots (`add_robot`), shapes (`add_plane`, `add_box`, `add_sphere`,
  `add_capsule`, `add_cylinder`, `add_mesh`), cameras (`add_camera`), lights (`add_light`), terrains
  (`add_terrain`), drones (`add_drone`), deformable bodies (`add_deformable`) and topic Options
  (`add_options`) in a MuJoCo model specification. It holds no simulation state.
- **`scene.build(nenv, device, dtype, warmup=...)`** compiles the model once and returns an `ns.Sim`. Every
  handle that an `add_*` method returned is bound to that Sim. On trainium, `warmup` (on by default there)
  runs one step and puts the state back, so the step program is compiled during the build. A scene is built
  once; `scene.sim` is the Sim afterwards.
- **`ns.Sim`** owns the batch: `nenv` copies of one model, stepped together on one device. Every array has the
  environment axis first. A Sim can also be made directly from a model file:
  `ns.Sim(path, nenv=16, device="cpu", dtype=np.float32, options=[...])`. `sim.timestep` is its time step in
  seconds, the model's `<option timestep>`.

Handles:

- `sim.entity(name)` returns the `ns.Entity` of a robot or object (the same object `add_robot` returned). It
  looks up links, joints, dofs and actuators by name, reads and writes that entity's part of the state, and
  turns joint targets into controls (`control_dofs_position`, `control_dofs_velocity`,
  `control_dofs_force`). For a body added with `add_deformable` it returns an `ns.DeformableEntity`.
- `sim.camera(name)` returns the `ns.Camera` of a camera: images, poses and recordings.
- `sim.entities()` and `sim.cameras()` list the names.

## Environments: `env_ids` and `labels`

- **`env_ids`** are row indices into the batch, `0` to `nenv - 1`. `sim.read`, `sim.write`, `sim.reset`,
  `sim.clone` and the entity and camera methods take them. Rows come back in the order given.
- **`labels`** are identities, one unique nonnegative integer per environment. `sim.save(path, labels=...)`
  stores them, and `sim.restore(path, labels=...)` maps the saved rows onto this Sim's rows by them.
  `selected=` (a boolean mask of rows) chooses which rows are restored.

See [State, resets and randomisation](guide/state.md).

## Devices in short

`device="cpu"` is the reference device: the NumPy reference on the host (`"reference"` is also accepted).
`"simulator"` runs the NKI kernels in the NKI simulator on the host, and `"trainium"` (also `"trn"`) runs
them on a NeuronCore. A device is never replaced by another: when something cannot run on the chosen device,
the call raises. [Devices](devices.md) has the details.

## Physics topics and `Options`

Each physics topic is a package with an `Options` class and a `Solver` handle:

| Topic | What it adds |
|---|---|
| `ns.solver` | the constraint solver: Newton or CG of the model, PGS, TGS, NoSlip, sleeping |
| `ns.rigid` | the rigid integrator, per-environment body tables, rigid load terms |
| `ns.randomize` | body mass, centre of mass, inertia and contact material per environment, drawn again on every reset |
| `ns.contact` | contact materials, analytic cones on boxes, non-convex meshes |
| `ns.constraint` | maximal-coordinate loop graphs, constraint queries |
| `ns.actuation` | drives, explicit actuator models, implicit PD control |
| `ns.mpm`, `ns.sph`, `ns.pbd`, `ns.fem`, `ns.cloth`, `ns.cable` | deformable bodies |
| `ns.coupling` | links between topics |
| `ns.sensors` | sensor timing (sample and hold, delays), batch views, tactile and contact queries |
| `ns.render` | raster images in the step, lighting, shadows, textures, the path tracer |

A rigid simulation needs no Options: the model file says everything. Options are given in one of these ways:

- `ns.Sim(source, ..., options=[ns.rigid.Options(...), ns.render.Options(...)])`;
- `ns.Scene(options=[...])` or `scene.add_options(...)`, attached when the scene is built;
- `sim.attach(*options)`, once per Sim, before the first step or forward that should see them.

`scene.add_deformable(...)` makes the Options of its body for you. After attaching,
`sim.solver("<topic>")` returns the topic's handle, which reads, writes and resets the topic's own state:

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=4, device="cpu", options=[ns.rigid.Options(integrator="rk4")])
rigid = sim.solver("rigid")
```

Each topic page lists the main fields of its `Options`. The [API reference](api/index.md) has every field.

## Terms

A term is an operator that runs on every step, before or after it, or after a reset. It is named in the
`terms` field of its topic's `Options`, either by name or as `ns.ops.Use(name, constant=value, ...)` with its
constants. A constant left out keeps its default; one without a default must be given.
`sim.configure(name, constant=value)` changes the constants of an attached term for the following steps.
Terms are not rolled back together: when a term or the step itself fails, the terms that already wrote keep
their writes (see [A step that fails part way](guide/state.md#a-step-that-fails-part-way)).

```python
import numpy as np
import neuron_sim as ns

push = ns.ops.Use("disturbance_event",                  # a rigid load term and its constants
                  start=np.array([10]), stop=np.array([20]), body_id=np.array([1]),
                  local_pos=np.zeros((1, 3)), force=np.array([[0.0, 50.0, 0.0]]), torque=np.zeros((1, 3)))
sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu",
             options=[ns.rigid.Options(integrator="implicitfast", terms=[push])])
sim.step(50)                                            # the push acts in steps 10 to 19
sim.configure("disturbance_event", start=np.array([60]), stop=np.array([70]))
sim.step(30)                                            # and again in steps 60 to 69
```

## Queries

A query computes a value from the current state and returns it. It does not change the simulation.

```python
# sim: the humanoid Sim of the snippet above
qfrc = sim.query("inverse")                             # inverse dynamics of the current state, (nenv, nv)
```

Values that the state does not provide are given as keyword arguments: `sim.query(name, **arguments)`.

## Tools

A tool does host work on the simulation, such as saving or restoring the state a topic carries, or laying
out shards: `sim.tool(name, **arguments)`. For example, with PBD attached, `sim.tool("pbd_restart")` returns
the checkpoint of the last PBD step, and `sim.tool("pbd_restart", snapshot=checkpoint)` restores it.

## How an operator is reached

Every public operator of a physics topic has one row in its topic's table, `ns.<topic>.Solver.OPERATORS`.
The row says how the operator is reached:

| Row | How it runs | What you write |
|---|---|---|
| `step` | inside the simulation step | nothing, or the `Options` field that selects it, such as `ns.rigid.Options(integrator="rk4")` |
| `before`, `after` | on every step, before or after it | `Options(terms=["name"])` |
| `reset` | after `sim.reset`, for the reset environments | `Options(terms=["name"])` |
| `query` | on request; returns a value | `sim.query("name", ...)` |
| `tool` | on request; host work | `sim.tool("name", ...)` |
| `standalone` | not composed into a simulation | `ns.ops.run("name", ...)`; the row gives the reason |

An operator named in `terms` that is reached another way is refused, and the message says how to reach it:
the `Options` field that selects it, `sim.query`, `sim.tool` or `ns.ops.run`. `sim.query` and `sim.tool`
refuse a row of another kind and name its kind.

The public operators of each topic table, by how they are reached (terms are before, after and reset rows):

<!-- catalogue:reach -->

| Topic | In the step | Terms | Queries | Tools | By name |
|---|---|---|---|---|---|
| actuation | 134 | 1 | 0 | 12 | 2 |
| cable | 25 | 30 | 2 | 4 | 5 |
| cloth | 30 | 25 | 0 | 3 | 3 |
| constraint | 44 | 0 | 3 | 6 | 9 |
| contact | 44 | 0 | 8 | 1 | 6 |
| coupling | 55 | 46 | 1 | 10 | 0 |
| fem | 31 | 28 | 3 | 2 | 4 |
| mpm | 60 | 19 | 3 | 12 | 3 |
| pbd | 24 | 78 | 0 | 3 | 2 |
| render | 41 | 14 | 4 | 23 | 8 |
| rigid | 21 | 8 | 4 | 0 | 7 |
| sensors | 23 | 0 | 50 | 7 | 9 |
| solver | 87 | 10 | 0 | 12 | 14 |
| sph | 29 | 31 | 6 | 11 | 5 |
| **Total** | **648** | **290** | **84** | **106** | **77** |

<!-- /catalogue:reach -->

The [operator catalogue](operators/index.md) gives the row of every operator.

## Several topics in one Sim

Several topics can be attached to one Sim. They advance inside one step, in this order: `solver`, `rigid`,
`randomize`, `contact`, `constraint`, `actuation`, `mpm`, `sph`, `pbd`, `fem`, `cloth`, `cable`, `coupling`,
`sensors`, `render`.

- Each topic is attached once. A second `Options` of the same topic is refused.
- A field name that two topics declare (`dt`, `position`, ...) is stored in the batch as `<topic>_<name>` for
  each of them. `sim.read` and `sim.fields()` use the stored names; each `sim.solver("<topic>")` keeps the
  names its topic declared.
- Two topics are refused together when they write the same field, both replace the same stage of the step
  (the solver, the integrator, the actuation or the acceleration), or both declare the same render input or
  `qfrc_coupling`. The message names both topics.

## Coupling links

`ns.coupling.Link` joins topics. There are two kinds of link:

- **A link with arrays** has its own coupling step, for example `ns.coupling.Link("fem", "rigid", **arrays)`.
  The link carries the arrays of its deformable side and advances it, so that topic is not attached on its
  own. A Sim has at most one such link.
- **A link without arrays**, such as `ns.coupling.Link("fem", "pbd")`, joins two topics that are both
  attached. Its terms exchange forces, positions or heat between them before or after the step. A Sim may
  have any number of these.

`ns.coupling.Options(link, ..., terms=..., temperature=..., variant=..., slider=...)` switches on more of a
link. In a scene, `add_deformable(..., attach=...)` and `add_deformable(..., couple=...)` make the links for
you. The pairs and triples, and which of them run on trainium, are on the [Coupling](topics/coupling.md)
page.

## Operators and `ns.ops`

Every feature is an operator: a kernel, its NumPy reference and the code that binds them to a model. Each is
registered by name and can be found, inspected and called directly, whether or not a simulation uses it.

```python
import neuron_sim as ns

ns.ops.list()                      # every public operator name; internal=True adds the building blocks
ns.ops.list("mpm")                 # the operators of one topic
ns.ops.find("heat")                # search names and summaries
op = ns.ops.get("kinematics")      # the declaration; imports no kernel code
op.summary, op.status, op.verified
```

`op.status` is `"chip"`, `"simulator"` or `"reference"`, and `op.verified` says the same in words:

- **verified on Trainium**: exercised on Trainium by a test;
- **verified in the NKI simulator**: its kernel was verified in the NKI simulator, not on Trainium;
- **reference only**: no kernel of the operator was verified in the simulator or on Trainium.

Two kinds of `"reference"` operator read differently:

- **host code, no kernel**: the operator is host code and has no kernel to verify;
- **kernel not verified, no reference**: it has a kernel that was not verified and no NumPy reference.

A status is copied from a fixed table in the operator's declaration; running an operator never changes it.
`ns.ops.run(name, *args, device=...)` calls an operator with the arguments of its own entry function;
`ns.ops.signature(name, device)` shows them. The default device of `ns.ops.run` is the reference device.
The [operator catalogue](operators/index.md) lists every operator.

## Errors

Most wrong use raises a subclass of `ns.Error`. Each class also derives from the builtin exception that fits the
mistake, so `except ValueError` and `except KeyError` catch them too:

| Class | Also a | Raised for |
|---|---|---|
| `ns.errors.InvalidArgumentError` | `ValueError` | an argument with the right type and a wrong value |
| `ns.errors.DeviceError` | `ValueError` | an unknown device name, or `"trainium"` on a machine without a Trainium device; also inverse kinematics on a device it cannot use, and a reset policy before the batch is on trainium |
| `ns.errors.FieldError` | `ValueError` | an unknown or read-only batch field |
| `ns.errors.ShapeError` | `ValueError` | an array of the wrong shape |
| `ns.errors.OptionsError` | `ValueError` | Options attached, configured, queried or run the wrong way, including a bad value in a topic's `Options` |
| `ns.errors.SceneError` | `ValueError` | a scene that cannot be composed or built as asked |
| `ns.errors.ControlError` | `ValueError` | an entity control that cannot act on the given dofs |
| `ns.errors.CameraError` | `ValueError` | a camera, render or preview used the wrong way |
| `ns.errors.StateError` | `ValueError` | a state that cannot be saved or restored |
| `ns.errors.SettingError` | `ValueError` | a speed setting with a wrong value, or one that cannot run with this Sim as asked |
| `ns.errors.InvalidTypeError` | `TypeError` | an argument of the wrong type or dtype |
| `ns.errors.OutOfRangeError` | `IndexError` | an environment id or other index out of range |
| `ns.errors.UnknownNameError` | `KeyError` | an unknown entity, joint, dof, link, site, keyframe, camera or sensor name |
| `ns.errors.NotAttachedError` | `KeyError` | `sim.solver(topic)` for a topic that is not attached |
| `ns.errors.UnsupportedModelError` | `NotImplementedError` | a MuJoCo feature the engine does not support |
| `ns.errors.UnsupportedSettingError` | `NotImplementedError` | a speed setting that cannot run this kind of call or Sim |
| `ns.errors.NotBuiltError` | `RuntimeError` | a scene handle used before `scene.build` |
| `ns.errors.DependencyError` | `ImportError` | a missing optional package or OpenGL context |

`DeviceError` to `SettingError` derive from `InvalidArgumentError`, and `NotAttachedError` from
`UnknownNameError`. Messages for unknown names suggest close matches and list the valid names.

A bad value in a topic's `Options` raises `ns.errors.OptionsError` (a `ValueError`), and a value of the wrong
type raises `ns.errors.InvalidTypeError` (a `TypeError`). Every topic starts the message the same way,
`<topic> Options.<field>: ...`, naming the field the value was given in:

```text
neuron_sim.errors.OptionsError: cable Options.parameters: cable_axial_implicit iterations must be a positive integer
```

A bad constant of a term names the term and the constant after the field:
`fem Options.terms: fem_rayleigh_loss beta: expected finite values >= 0, got -1.0`.

Some errors are not an `ns.Error`:

- A host-run term or variant attached on trainium, or `ns.cable.Options` attached on `"cpu"`, raises
  `NotImplementedError` with a message that names it.
- `ns.asset(name)` with a name that is not a shipped model raises `FileNotFoundError`; the message lists the
  shipped names. `ns.assets.path` and `ns.assets.files` do the same, and `ns.assets.model_path` (or a name
  with a file suffix) lists the shipped files.
- `ns.ops` has three errors of its own: `ToolchainMissing` (a `ModuleNotFoundError`: a kernel needs a toolchain
  package that is missing), `DeviceUnavailable` (a `NotImplementedError`: the operator has no entry on that
  device) and `MissingOperator` (a `LookupError`: no operator has that name).

The [FAQ](faq.md#what-do-the-first-errors-mean) quotes the first errors a new user meets and says what to do.
