# neuron-sim

neuron-sim is a batched physics and rendering engine for AWS Trainium. One model is copied into many
environments, and all of them are stepped together, with the environment axis first in every array. Features
are written as NKI kernels, and most have a NumPy reference beside the kernel, so a step runs on the reference
device (NumPy on the host), in the NKI simulator or on a NeuronCore. The exceptions, such as the cable step,
are listed in [known limits](known-limits.md).

```python
import neuron_sim as ns

sim = ns.Sim(ns.asset("humanoid"), nenv=16, device="cpu")   # 16 environments on the reference device
sim.step(100)
qpos = sim.read("qpos")["qpos"]                              # NumPy array, shape (16, nq)
```

## What it covers

- **Scenes and robots.** Compose a scene from MJCF or URDF files and simple shapes with `ns.Scene`, then
  build one `ns.Sim`. Handles for robots and cameras: [Quick start](quickstart.md), [Concepts](concepts.md).
- **Rigid bodies.** MuJoCo-style rigid-body dynamics with the Euler, `implicitfast` and RK4 integrators:
  [Rigid bodies](topics/rigid.md).
- **Contact and constraints.** Primitive, convex mesh and height-field contact; equality, limit, friction and
  contact constraints; Newton, CG and other solvers: [Contact](topics/contact.md),
  [Constraints and solver](topics/constraints.md).
- **Actuation.** MuJoCo actuators, PD control from `Scene.add_robot` and other actuator models:
  [Actuation and PD control](topics/actuation.md).
- **Deformable bodies.** MPM, SPH, PBD, FEM, cloth and cables, added with `scene.add_deformable`:
  [Deformable bodies](guide/deformables.md), [MPM](topics/mpm.md), [SPH](topics/sph.md),
  [PBD](topics/pbd.md), [FEM](topics/fem.md), [Cloth](topics/cloth.md), [Cables](topics/cable.md).
- **Coupling.** Deformable bodies joined with rigid bodies and with each other: [Coupling](topics/coupling.md).
- **Sensors.** MuJoCo sensors, tactile pads and range scans: [Sensors](topics/sensors.md).
- **Rendering.** Raster cameras with rgb, depth, segmentation and normal images, and a path tracer:
  [Rendering](guide/rendering.md).
- **Robotics.** Inverse kinematics, terrain, drones and `ns.GymBatch`: [Robotics](guide/robotics.md).
- **State.** Save, restore, fork and clone environments, reset policies and randomisation:
  [State, resets and randomisation](guide/state.md).
- **USD import.** Rigid stages and deformable inputs from USDA text: [USD import](guide/usd.md).
- **Speed settings.** Fused steps, packed environments and benchmarking: [Speed and benchmarks](guide/speed.md).

## Operators

Every feature is an operator: a kernel, its NumPy reference and the code that binds them to a model. Each
one is registered by name, so it can be listed, inspected and called on its own with `ns.ops`. Each operator
has one status: verified on Trainium, verified in the NKI simulator, or reference only.

<!-- catalogue:total -->

The engine has 1,764 operators: 1,319 public (342 verified on Trainium, 796 verified in the NKI simulator, 181 reference only) and 445 building blocks.

<!-- /catalogue:total -->

The [operator catalogue](operators/index.md) lists every operator with its status and how it is reached.

## Where to start

1. [Install](install.md) the package. The reference device needs only NumPy and MuJoCo.
2. Work through the [Quick start](quickstart.md).
3. Follow the path table at the end of the quick start, [Next steps](quickstart.md#next-steps): for a first
   batch, a parallel RL loop, PD control, cameras, deformable bodies, path tracing, save and restore, resets
   and randomisation, and speed, it names the file to run and the page to read.
4. Read [Concepts](concepts.md) and [Devices](devices.md).
5. Run the [examples](examples.md). The five tutorials in `examples/tutorials/` are a good first set.
6. Look up names in the [Python API](api/index.md) reference, and common questions and the first error
   messages in the [FAQ](faq.md).

## Status

- The project is pre-release. The version is in `neuron_sim/__init__.py` (`ns.__version__`).
- While the version is 0.x, the public interface may change between minor releases.
- Test and benchmark results for each device are published with each release (see the
  [release process](release-process.md)).
- [Known limits](known-limits.md) lists what the engine does not do today.
- The licence is in `LICENSE`. Files adapted from other projects keep their original headers; see
  `THIRD_PARTY_NOTICES.md`.
