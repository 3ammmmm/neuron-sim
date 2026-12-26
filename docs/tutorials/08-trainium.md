# Tutorial 8: running on Trainium

**Goal:** run one box-stack batch on the device of your choice, check it against the reference device, and
time it with the speed settings.

What you will learn:

- what the three devices are, and what changes when you switch from one to another;
- which speed settings go around the creation of the Sim, and which go around `sim.step`;
- how to see which route a step took, and why a setting was dropped;
- roughly how large a scene fits one device;
- how to find and report a result that differs between devices.

The program runs on every device. On `"cpu"` it needs only the base install. `"simulator"` needs the
`simulator` extra and `"trainium"` a Trainium instance with the `trn` extra (see [Install](../install.md)).

## Before you start: the three devices

| `device=` | What runs | dtype |
|---|---|---|
| `"cpu"` (also `"reference"`) | the NumPy reference of every operator, on the host | float32 or float64 |
| `"simulator"` | the NKI kernels in the NKI simulator, on the host CPU | float32 |
| `"trainium"` (also `"trn"`) | the NKI kernels on a NeuronCore; the state stays in device memory | float32 |

Check what this machine can run. The report names the cpu device `reference`:

```bash
python -m neuron_sim.ops.toolchain                       # versions, and "ready" or why not per device
python -m neuron_sim.ops.toolchain --require trainium    # exit status 1 when trainium cannot run
```

## The full program

Save it as `trainium_tour.py` and run `python trainium_tour.py trainium`. The first argument is the device and
the optional second one the number of environments, for example `python trainium_tour.py simulator 8` (the
simulator is slow, so use few environments there).

```python
import sys
import time

import mujoco
import numpy as np
import neuron_sim as ns

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"     # "cpu", "simulator" or "trainium"
NENV = int(sys.argv[2]) if len(sys.argv) > 2 else 256    # 128 per NeuronCore on two cores
CHECK_STEPS = 10      # steps compared with the reference device
TIMED_STEPS = 200     # steps of 2 ms in the timed loop


def make_sim(device):
    # 1. The shipped box stack, with islands off so the Newton settings can act.
    model = mujoco.MjModel.from_xml_path(str(ns.asset("boxstack")))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    # 2. Placement settings go around the creation of the Sim. Only trainium reads ns.shards.
    with ns.shards(2):
        sim = ns.Sim(model, nenv=NENV, device=device)
    # Every environment pushes the loose box towards the stack at its own speed.
    loose = sim.entity("loose")
    push = np.zeros((NENV, loose.n_dofs))
    push[:, 0] = -np.linspace(0.0, 0.5, NENV)
    loose.set_qvel(push)
    return sim


sim = make_sim(DEVICE)
reference = make_sim("cpu")
print(sim)

# 3. The same steps on both devices, then the largest qpos difference of each environment.
sim.step(CHECK_STEPS)
reference.step(CHECK_STEPS)
qpos = sim.read("qpos")["qpos"].astype(np.float64)
qpos_reference = reference.read("qpos")["qpos"].astype(np.float64)
difference = np.abs(qpos - qpos_reference).max(axis=1)
worst = int(difference.argmax())
print(f"after {CHECK_STEPS} steps: largest |qpos difference| {difference[worst]:.3g} in environment {worst}")

# 4. Step settings around sim.step: compile first, then time.
with ns.fused(), ns.balance_engines(), ns.convergence_exit():
    sim.warmup()
    start = time.perf_counter()
    sim.step(TIMED_STEPS)
    sim.read("qpos")                      # the read waits for the device
    elapsed = time.perf_counter() - start
print(f"{NENV * TIMED_STEPS / elapsed:,.0f} environment steps per second on {sim.device}")

# 5. How the timed steps ran.
run = sim.last_run()
print("execution:", run["execution"], "| path:", run.get("path"), "| fallback:", run.get("fallback_reason"))
print("settings ignored:", run["settings_ignored"])
print("host segments:", sim.accounting()["host_segments"])
```

<!-- figure: the terminal output of the program on a Trainium instance, from `python trainium_tour.py trainium`
(the Sim line, the qpos difference, the rate and the route lines), captured on the first chip run -->

## The program, part by part

### 1. The model

- `ns.asset("boxstack")` is the path of a shipped model: three stacked boxes and a loose box, Newton solver,
  50 iterations.
- MuJoCo models solve with constraint islands by default. With islands on, the Newton switches
  (`convergence_exit`, `dense_inertia`, `matrix_engine_hessian`) are dropped. Turning islands off on the
  `mujoco.MjModel` before `ns.Sim(...)` lets them act.
- `sim.entity("loose")` is the handle of the loose box. `set_qvel` takes `(nenv, n_dofs)`: one push per row.

### 2. Making the Sim: what the device changes

```python
with ns.shards(2):
    sim = ns.Sim(model, nenv=NENV, device=device)
```

- `device` is the only thing that changes between devices. The model, the arrays you read and the API stay
  the same. `sim.device` gives back `"cpu"`, `"simulator"` or `"trainium"`.
- A device is never replaced by another. When something cannot run on the chosen device, the call raises and
  says why.
- The simulator and trainium run float32 only. A float64 Sim there raises `ns.errors.InvalidTypeError`.
- On trainium the state is placed in device memory when the Sim is created. `sim.read` and `sim.write` copy
  rows between the device and the host, so read what you need, not every field every step.
- On trainium, Options that select host-run terms and step variants are refused when attached, with a message
  that names them. [Devices](../devices.md#host-run-parts-refused-on-trainium) lists them by topic.
- A few parts run on some devices only: cables have no NumPy step, and a few queries are kernels with no NumPy
  reference. [What runs where](../devices.md#what-runs-where) has the full list.

Two settings decide how trainium places the state, so they go around the creation of the Sim:

- `ns.shards(cores)` splits the batch across the first `cores` NeuronCores of one chip. Here 256 environments
  become 128 on each of two cores. `ns.shards()` with no count uses every core of one chip (8 at LNC=1, 4 at
  LNC=2). Without it a batch uses one core. More cores than one chip has, or than are visible, raises
  `ns.errors.SettingError` when the Sim is created.
- `ns.envs_per_partition(G)` packs `G` environments into each SBUF partition, so one launch covers 128 × `G`
  environments per core. On the simulator it is read at every step, so keep it around the steps too.
- The reference device and the simulator ignore `ns.shards`. The reference device ignores every setting, which
  is why the same script runs everywhere.
- A sharded or packed Sim must be physics only: topic extensions and renders raise
  `ns.errors.UnsupportedSettingError`.

### 3. Comparing with the reference device

- Both Sims start from the same state and take the same steps, so their `qpos` should agree up to float32
  rounding.
- `difference` holds the largest coordinate difference of each environment; `worst` is the row to look at.
- A stack of boxes in contact is sensitive: small differences grow over many steps. Compare a few steps first,
  then more.
- This check runs the plain route. Repeat it inside the step settings to check them too.
  `balance_engines` is bit-identical. `convergence_exit` equals the fixed-round solve at the same tolerance.
  `dense_inertia` and `matrix_engine_hessian` stay within the solver tolerances but are not bit-identical.

### 4. Step settings and the warm-up

```python
with ns.fused(), ns.balance_engines(), ns.convergence_exit():
    sim.warmup()
```

- `ns.fused()` asks trainium to run the whole step as one program where the model allows it. Here the two
  switches below already make the step one fused program, so `ns.fused()` matters when no other step setting
  is in force.
- `ns.balance_engines()` issues every second copy and fill of the fused step on the GpSimd engine.
- `ns.convergence_exit()` stops the fused Newton solve once every environment of a launch has converged.
- `ns.substeps(K)` (not used here) groups `K` steps into one launch; `sim.read` then sees only the group
  boundaries.
- On trainium the first step compiles the step program. `sim.warmup()` runs one step and puts the state back,
  so that time is not in the timed loop. Call it inside the settings, so it compiles the program you time.
  `scene.build` does this for you on trainium: its default `warmup=None` means on for trainium, off elsewhere.
- The `sim.read` at the end waits for the device, so the timer sees the finished work.

The [speed settings page](../guide/speed.md#the-settings) lists every setting, where it goes and what it does
to the results. For a measurement you can publish, use the benchmark in `tools/bench/`
([Benchmarking](../guide/speed.md#benchmarking)); this program is a quick look.

### 5. Seeing how it ran

- `run["execution"]` is `"reference"`, `"simulator"` or `"chip"`, or `"mixed"` on trainium when some segments
  ran on the host.
- `run.get("path")` is `"step"`, `"groups"` or `"segments"` when the step was fused or grouped, and
  `run.get("fallback_reason")` says why it fell back.
- `run["settings_ignored"]` is `None`, or why a setting in force was dropped. On cpu it is always `None`.
- `sim.accounting()` counts the kernel launches and copies of the last call, per segment and per device;
  `host_segments` is the number of segments that ran on the host.

### 6. How large a scene fits one device

All numbers below are estimates from reading the code. None has run on a chip yet. `scene.build` counts the
real bytes and raises `ns.errors.SceneError` with the sizes when a scene does not fit.

- **Rigid batches.** One environment sits in one SBUF partition of 212,984 bytes. A core has 128 partitions,
  so one launch covers 128 × `G` environments, and `ns.shards` multiplies that by the cores of one chip.
- **A single environment costs as much as 128.** It is padded to a full launch, so add environments rather
  than leave lanes empty.
- **The largest `G` for your model** comes from building the fused step on the host (needs the `simulator`
  extra):

```python
import mujoco
import neuron_sim as ns
from neuron_sim.runtime import loader
from neuron_sim.runtime.fused import fused_step

model = loader.put_model(mujoco.MjModel.from_xml_path(str(ns.asset("humanoid"))))
print(fused_step.max_envs_per_partition(model))      # at most limit=8; 0 when even one environment does not fit
```

- **Deformables** (from [Known limits](../known-limits.md#deformable-bodies) and the
  [design note](../design/device-scene-size.md)):

| Topic | One environment per partition | Larger scenes, one environment per launch |
|---|---|---|
| MPM (`MpmElastic`) | at most 434 particles on the smallest grid | up to 25,600 particles spread over a core; bricked or streamed paths beyond that |
| FEM (elastic) | about 380 tetrahedra on the simulator, 550 on trainium | wide path up to 73,216 tetrahedra; a streamed path beyond, bounded by device memory |
| SPH | at most 32 particles without boundary samples (31 on trainium) | uncoupled liquids: cell-sorted step, about 300,000 fluid and boundary particles |

- The MPM spread, bricked and streamed paths, the FEM wide and streamed paths and the SPH cell-sorted step have
  not yet run on the simulator or a chip.
- The reference device has no size limit. A scene too large for a kernel device runs there.

### 7. Reporting a mismatch

When a result on the simulator or trainium differs from `"cpu"`:

1. Run the same script on all three devices. Simulator and trainium agree, cpu differs: look at the kernel.
   Only trainium differs: the chip. An operator's status says where it was checked (`ns.ops.get(name).verified`).
2. Make it small: the fewest environments and steps that still show it. Note the first step and the row
   (`worst` above) where it appears.
3. Save the start state with `sim.save("mismatch-start.bin")` before stepping, so the case can be replayed.
4. Collect the machine report, `python -m neuron_sim.ops.toolchain --json`, and print `sim.last_run()` and
   `sim.accounting()` after the step that differs.
5. Open an issue on the [project repository](https://github.com/neuron-sim/neuron-sim/issues) with the script,
   the saved state, the two printouts, the instance type and the largest difference per field.

<!-- figure: the largest qpos difference of each environment against the environment index, from `difference`
in step 3 of `python trainium_tour.py trainium`, captured on the first chip run -->

## Try next

- Time every setting on its own: `python examples/speed/speed_settings.py --device trainium --nenv 256 --steps 200`.
- Every device rule in one place: [Devices](../devices.md).
- Settings, routes and the benchmark: [Speed and benchmarks](../guide/speed.md).
- What does not fit or does not run yet: [Known limits](../known-limits.md).
- Size limits of the deformable topics: [MPM](../topics/mpm.md), [SPH](../topics/sph.md), [FEM](../topics/fem.md).
- Errors you may meet: [FAQ](../faq.md#why-was-my-option-or-term-refused-on-trainium).
- Setting up the instance: [Install](../install.md#a-trainium-instance).
- API pages: [`ns.Sim`](../api/sim.md), [speed settings](../api/settings.md), [`ns.errors`](../api/errors.md),
  [`ns.ops`](../api/ops.md), [`ns.asset`](../api/asset.md).
