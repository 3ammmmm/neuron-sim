# Device scene size for SPH, MPM and FEM: design note

Status: steps 1 to 16 of section 5.1 are written, with tests: exact bounds in the three builders, the FEM trim,
the MPM trim, the rolled MPM node loops, the runtime mode with P partitions per environment, the matrix-engine
exchange ops, the FEM wide layout, stages and builder path (steps 7 to 9), the MPM bucketed transfer and wide
kernel that the MPM builder picks for a scene too large for one partition (steps 10 and 11), the MPM particle
streaming from HBM with the multi-brick wide step that keeps its own bucket order (step 12), the FEM stages
streamed from HBM (step 13) and the SPH cell-sorted path (steps 14 to 16). Section 1.6 gives the limits steps 1
to 4 set; section 5.3 lists what steps 5 and 6 offer and what the FEM steps call; section 5.4 gives the FEM path
of steps 7 to 9, section 5.5 the MPM path of steps 10 and 11, section 5.6 the streamed FEM path of step 13,
section 5.7 what else runs on the FEM wide path (the FEM-rigid link on the simulator, body loads and damping,
partial reset) and what it refuses, section 5.8 the bricked MPM path and section 5.9 the streamed MPM path of
step 12; sections 5.10 to 5.12 give the SPH cell-sorted path: the data contract and its NumPy reference model
(step 14, section 5.10), the five stage kernels at P = 128 (step 15, section 5.11) and the builder and Sim
wiring (step 16, section 5.12). An uncoupled liquid too large for the all-pairs step takes that path on every
device. None of steps 1 to 16 has run yet, not on the NKI simulator and not on a chip. No chip run backs any
number in this note.

- Sections 1 and 2 describe the limit before steps 1 to 4 and what it means for a user; section 1.6 the
  limit after them.
- Section 3 compares the options, section 4 gives the recommendation and section 5 the step plan.
- Section 5.3 gives the API of steps 5 and 6 that the FEM and MPM steps call; section 5.4 the FEM path; section
  5.5 the MPM path of steps 10 and 11; section 5.6 the streamed FEM path; section 5.7 the FEM wide path's
  coverage (link, terms, history, reset); sections 5.8 and 5.9 the bricked and streamed MPM paths of step 12;
  section 5.10 the SPH data contract of step 14; section 5.11 the SPH stage kernels of step 15; section 5.12 how
  step 16 picks and runs the SPH cell-sorted path.
- Section 6 says what the first release should say if the work is not done by then.

How to read the numbers:

- **(est.)** is an estimate from reading the emitters and the builders. Nothing was run to produce it.
- **(exact)** is a field count the builder already computes the same way, or, in section 1.6, the host
  replay of the kernel's tile allocations that the builder refuses on (not yet checked against a kernel build).
- "Partition" means one SBUF partition. "Core" means one NeuronCore at the repo's logical-core setting of 1.
- n = particles, N = grid nodes or mesh nodes, T = tetrahedra, b = SPH boundary samples.
- The reference device is `device="cpu"`. It has no size limit and is not discussed further.

Short answer:

- On the simulator and trainium, one environment of an MPM, SPH or elastic FEM scene lives in one SBUF
  partition of 212,984 bytes. A core has 128 partitions, so it runs 128 small scenes, never one big one.
- Before steps 1 to 4 the real limits were lower than the builders said: about 41 SPH particles (the builder
  said 89), about 180 MPM particles, about 300 to 420 FEM tetrahedra (the builder admitted up to 626) (est.).
- After steps 1 to 4 (written, not yet run) the builders refuse on an exact replay of each kernel: 32 SPH
  particles (31 on trainium), 434 MPM particles on the smallest grid, about 384 FEM tetrahedra on the
  simulator and 552 on trainium for a bar (section 1.6).
- After steps 7 to 9 (written, not yet run) a larger elastic FEM mesh takes a wide path on the simulator and
  trainium: one environment over the 128 partitions of a launch, up to 73,216 tetrahedra (section 5.4). Meshes
  that fit one partition keep today's kernels.
- After steps 10 and 11 (written, not yet run) an MPM scene too large for one partition is spread over the
  128 partitions of a core: at most 25,600 particles on the smallest grid, or grids of up to 59 x 59 x 59
  nodes for 125 to 1,000 particles (section 5.5). The dense exchange of one brick, not the memory, bounds
  scenes with many particles and many nodes.
- After step 12 (written, not yet run) a scene beyond that is cut into bricks when a plan fits (about 27,000
  particles for compact bodies on a 20 x 20 x 20 grid, or 8,000 on 43 x 43 x 43; section 5.8), and otherwise
  streamed from HBM: grids of up to 59 x 59 x 59 nodes, and particles up to about 10.7 million on a small grid
  by the HBM estimate, fewer on larger grids because of the exchange limit (about 1.0 million on 32 x 32 x 32
  under the placeholder of 100,000,000 exchange instructions per step; section 5.9).
- After step 13 (written, not yet run) a still larger elastic mesh without `attach=` streams from HBM: the same
  wide fields stay in device memory and five stage kernels walk them through SBUF a few rows at a time, so SBUF
  no longer grows with the mesh (section 5.6). The limits become HBM (about 824 bytes per tetrahedron and 184
  per node per environment, plus 200 bytes per tetrahedron of mesh tables once; about 12 million tetrahedra for
  one environment on a 12 GiB core, est.), the mesh order (a group's window must fit one partition) and time.
- After steps 14 to 16 (written, not yet run) an uncoupled SPH liquid too large for the all-pairs step takes the
  cell-sorted step: boundary samples become boundary particles, the slots are sorted by cell and each particle
  keeps a padded neighbour list. On the simulator and trainium one environment spans the 128 partitions of a
  launch and lives in HBM: about 690 bytes per slot (fluid or boundary particle) at the default list width, so a
  60,000-particle tank with about 15,500 boundary particles takes about 52 MB per environment. Only the sort
  keeps per-slot columns in SBUF, so one environment holds up to about 300,000 slots (est.; the build counts the
  exact bytes). Coupled scenes keep the all-pairs step (section 5.12).
- Memory is not the only wall. The kernels are unrolled per particle, pair, node or element at build time,
  so the instruction count grows with the scene, for SPH with the cube of the particle count.
- Recommendation: fix the bounds now, then add a "partitions per environment" mode so one scene can use the
  whole core, with particle-grid and node-element exchange on the matrix engine. FEM first, MPM second,
  then streaming from HBM. SPH needs a new solver path with a cell-sorted neighbour search and comes last.
- The plan estimated about 54k to 90k FEM tetrahedra and 44k to 170k MPM particles per core with state in SBUF,
  and millions once state is streamed from HBM, in 8,000 to 13,000 lines (est.). As written: 73,216 FEM
  tetrahedra and about 27,000 MPM particles with state in SBUF (sections 5.4 and 5.8), millions streamed, and
  about 19,500 lines for steps 1 to 13 with tests (section 5.1).

## 1. The limit today

### 1.1 The budget

| Memory | Size | Source |
|---|---:|---|
| SBUF per partition, usable | 212,984 B | `conv.CAPACITY` (`runtime/conv.py:32`), the toolchain's trn2 figure |
| SBUF per core, usable | 27,261,952 B (26.0 MiB) | 128 x 212,984; the physical size is 28 MiB |
| HBM per core | about 12 GiB (est.) | 96 GiB per trn2 chip over 8 cores; a chip run must confirm one core's share |

- 24 MiB of SBUF is the previous chip generation. trn2 has 28 MiB, of which 26 MiB is usable.

### 1.2 Why one environment sits in one partition

The tile model puts the environment on the partition axis:

- `Context.temp(rows, width)` makes a tile of shape `(128, G, rows, width)`. It costs `4 * G * rows * width`
  bytes in every partition. `rows` counts one environment's particles, pairs, nodes or tetrahedra.
- G (`envs_per_partition`) packs more environments into a partition. Nothing spreads one environment over
  several partitions.
- A `Tile` slices rows and columns only. No emitter can address a partition range, and no deformable kernel
  issues a cross-partition op. Gathers and scatters over particles, nodes or elements stay inside one
  partition.

Three accounting effects make it tighter:

- `Context.slot_bytes` adds up every slot ever created, retired ones included (`conv.py:86-88`). A freed slot
  is reused only by a later tile of the same shape and dtype. The kernel builders refuse on that sum, so the
  need is the sum of distinct slots, not the live peak. (Since step 3 the MPM step kernel places tiles by
  address, first fit, and refuses on the highest address it uses.)
- `Kernel.batches` pads a batch to 128·G environments with copies of environment 0 (`conv.py:412-420`). One
  environment is computed 128 times.
- HBM fields are stored in 128-row batches (`device.py:23, 110-112`; `resident_plan.py:31-32`). One
  environment is stored 128 times. For FEM that alone caps a 12 GiB core at about 190k tetrahedra (est.).

Where the mapping is written into the code:

| Layer | Places |
|---|---|
| Tile model | `conv.py`: `Context.temp`, `Tile`, `_view`, `execute_ops`, `gather_static` / `scatter_add_static` |
| Launch | `conv.py`: `Kernel.batches`, `Kernel.simulate`, `_dispatch` (batch = 128·G environments) |
| Layout | `layout.py`: `tile_shape`, `bytes_per_partition`, `pad`; `FieldSpec.tile = "env"` is an unused hook |
| Device data | `device.py`: `_ROWS = 128`, `batch_rows`, `_input`, `upload`, `_launch`, `_movement` |
| Resident plans | `resident_plan.py`: `Tensor.size`, `_leaf` (G = 1, 128 rows), `_compile`, `_allocate`, `Bound` |
| Launcher | `launcher.py`: `_resident_kernel` and `_run_program` row checks; G > 1 refused for resident topics |
| SPH | `sph_step_entry.py`, `sph_resident.py`, `step_sph/host.py`, `coupling/sph_rigid/sph_rigid_step.py` |
| MPM, FEM | `mpm_step_entry`, `mpm_resident.py`, `fem_step_entry.py`, `fem_resident.py`, `step_fem.py` |
| Builders | `build_sph.py`, `build_mpm.py`, `build_fem.py`: `_PARTITION_BYTES` and the refusals |
| Sharding | `runtime/shard`, `sph_shard_layout`, `mpm_shard_layout`: split whole environments across cores only |

### 1.3 SPH

The SPH step is all-pairs. Every particle pair is a candidate, and every boundary sample pairs with every
particle. Bytes per environment, with p = n(n-1)/2 pairs and c = pair capacity (c = p for n up to 129):

```
bytes ≈ 4·[ (2(22+P)+15)·n + 2p + 6b + 9w + 3q
            + max( n² + 10p,               # neighbour-cache moment
                   (c+1)·n + ~15c,         # density terms, missing from build_sph._device_bytes
                   ~35q + 16c ) ]          # boundary moment
```

P = parameters per particle (2), w = walls, q = n·b boundary pairs. Trainium adds raw port tiles on top.

| Scene | Builder bound | Real limit (est.) |
|---|---:|---:|
| No boundary samples | 89 particles | about 41 particles (205,756 B at n = 41) |
| 66 boundary samples (the example's box) | 29 particles | under 29: the boundary moment needs 2-2.3x the bound |
| Device scene of `examples/sph/liquid_in_box.py` | 12 particles, 66 samples | fits |

- The missing term: `sph_fluid_step._poly6` keeps one `(n, 1)` density tile per pair slot live until
  `_accumulate`. That is `4·(c+1)·n` bytes, about `2n³`. At n = 89 the scene needs at least 1.70 MB.
- Instruction count, probably the first wall: `sph_density._accumulate` sorts ascending by selection sort,
  about `2(c+1)c` vector instructions. That is 8.8k at n = 12, 330k at n = 29, 1.35M at n = 41 and 30.7M at
  n = 89 (est.). The neighbour cache adds about 35 per pair.
- HBM: about 280 B per particle, 72 B per pair (36·n² bytes), 64 B per capacity slot, 12 B per boundary pair.
  Five of the pair fields belong to the periodic path and are unused here.

### 1.4 MPM

Frame per environment (exact; `build_mpm._frame_units`): `604·n + 88·N + 60·planes + 4` bytes.

| Part | Words | Bytes |
|---|---:|---:|
| Per particle: history 26, inputs 7, identity 1, scratch 117 | 151 | 604 |
| Per node: position, force, mass, momentum, velocities, impulse | 22 | 88 |
| Per boundary plane | 15 | 60 |
| Kernel temporaries, distinct slots (est., ±30%) | about 130 per particle, 4 to 11 per node | about 520 / 16 to 44 |

| Scene | Frame | Particles that fit |
|---|---:|---:|
| Device jelly: 125 particles, 7 x 7 x 9 grid (441 nodes), 7 planes | 114,732 B | fits |
| Smallest grid (4³), frame only | | 343 |
| Smallest grid, with temporaries (est.) | about 1,124 B per particle | about 180 |
| Reference-device jelly: 1,000 particles, 23³ grid (12,167 nodes) | 1,675,120 B | refused (7.9x) |

- Scratch is part of the step's outputs (`mpm_step_state._binding` writes history and the cleared scratch), so
  it stays live until the final copy out. Only 34 words per particle are history and inputs.
- 24 words per particle carry no physics in the elastic step: affine, plastic ratio, bulk, viscosity, stress,
  pressure, abnormal, particle id. Grid position (3 words per node) can be computed from origin and spacing.
- Instruction count: `mpm_elastic_step._deposit` and `mpm_stress_scatter.emit` loop over every grid node,
  unrolled, about 23 instructions per node, each over n x 8 elements. On a 23³ grid that is about 280k
  instructions and O(n·N) work (est.).

### 1.5 FEM (elastic)

The simulator and trainium run different kernels with different footprints. One builder bound covers both.

| Kernel | Peak (est.) | Tetrahedra that fit (est.) |
|---|---|---:|
| Builder bound (`_TET_WORDS`, `_NODE_WORDS`) | 340 B per tet + 136 B per node | up to 626; about 536 for the beam |
| Simulator, `fem_step_entry` (one fused kernel) | 664 B per tet + 88 B per node | about 304 (beam) to 312 |
| Trainium, `fem_resident`, `material` stage | about 504 B per tet | about 420 |

- The simulator peak falls in the scatter of `fem_nodal_step`. The 45 words per tet of viscous intermediates,
  `first_piola` and two temporaries are never released.
- The trainium `material` stage never releases `rate`, `stress` and the matrix product (`fem_resident.py:56-61`).
- The mesh constants (geometry, corner coordinates) are broadcast into all 128 partitions and into the NEFF.
- A mesh between the real limit and the builder bound passes `scene.build` and fails when the kernel is built.
- Instruction count: connectivity is one instruction per element, about 64 vector instructions per
  tetrahedron, so about 3M at 50k tetrahedra (est.).

### 1.6 After steps 1 to 4 (written, not yet run)

The builders now refuse on a host replay of each kernel's tile allocations, the count the kernel build makes:

- SPH (`build_sph._device_need`): the `Context.slot_bytes` of `sph_step_entry` (simulator) and `sph_resident`
  (trainium), which those kernels refuse above one partition, and the per-step instruction count (refused
  above 1,000,000; the bytes always run out first today).
- MPM (`build_mpm._step_bytes`): the first-fit address peak of the trimmed `mpm_step_entry`, which the kernel
  refuses above one partition. Inputs load when a stage needs them, outputs are copied out when final,
  `affine` and `plastic_ratio` go HBM to HBM, five unread ports are dropped and the grid position is three
  lattice lines.
- FEM (`build_fem._step_bytes`): the `Context.slot_bytes` of the trimmed `fem_step_entry` (simulator) and of
  the largest `fem_resident` stage (trainium): the SBUF the kernels declare. The kernels refuse only on their
  live bytes, so this bound is the stricter one.

Bytes per environment (exact, host replay; G = 1):

| Topic | Before (builder bound) | After |
|---|---|---|
| SPH | lower bound, 89 particles with no samples | no closed form; 32 particles (31 trn) with no samples |
| MPM | frame only: 604 n + 88 N + 60 P + 4 | stage peak: about 488 n, or 132 N on a large grid |
| FEM, simulator | 340 T + 136 N | 492 T + 128 N |
| FEM, trainium | 340 T + 136 N | max(164 T + 24 N, 372 T, 280 T + 72 N, 80 N) |

The FEM slot sum before the trim was 924 T + 176 N + 16 on the simulator and 552 T at the largest trainium
stage; the MPM slot sum before the trim was 1,068 n + 204 N + 60 P + 60. The MPM node term is 64 N without
boundary planes.

| Scene | Before | After |
|---|---:|---:|
| `liquid_in_box` device scene, 12 particles, 66 samples | 79,376 (bound) | 189,852 sim, 204,628 trn |
| `liquid_in_box` device scene since step 1, 8 particles, 52 samples | | 98,940 sim, 107,228 trn |
| Device jelly, 125 particles, 7 x 7 x 9 grid, 7 planes | 114,732 (frame) | 85,820 |
| Test block, 64 particles, 11 x 11 x 11 grid, 7 planes | 156,208 (frame) | 187,512 |
| Reference-device jelly, 1,000 particles, 23³ grid | 1,675,120 (frame) | 1,847,672 (refused) |
| Beam 0.05, 192 tetrahedra, 81 nodes | 76,296 (bound) | 104,832 sim, 71,424 trn |
| Beam 0.025, 1,536 tetrahedra, 425 nodes | 580,040 (bound) | 810,112 sim, 571,392 trn (refused) |

Largest scenes that fit:

| Topic | Before (builder bound / real, est.) | After |
|---|---|---|
| SPH, no samples | 89 / about 41 | 32 sim, 31 trn |
| SPH, 66 samples | 29 / under 29 | 13 sim, 12 trn |
| MPM, smallest grid (4³), 7 planes | 343 / about 180 | 434 |
| MPM, 125 particles | 1,557 nodes / 387 (slot replay) | about 1,350 nodes (8 x 13 x 13 fits) |
| FEM bar 0.1 x 0.1 m at 0.05 m | about 536 / about 304 sim, 420 trn | 384 sim (0.8 m), 552 trn (1.15 m) |

Instructions: the SPH replay counts them exactly (13,864 per step for the 8-particle example, 537,688 at 32
particles). The FEM trim takes the simulator step from 56 T + 9 N + R + S + 804 to 36 T + R + S + 726
vector-side instructions (R, S: copy runs of the corner gathers and the load scatter). The rolled MPM node
loops take the deposit and force scatter from 23 instructions per node in the program to two loops of 14
and 11 instructions (25 executed per node); grids of more than 64 nodes roll by default.

Still to confirm with a run: the simulator-marked tests that compare each replay with the kernel build
(`sbuf_estimate`), the bit-exact tests of the FEM and MPM trims and of the rolled loops, the trn2 compile of
the rolled loops inside `nl.no_reorder()`, the explicit-address tiles and the HBM-to-HBM copies, and the
trn2 compile allocation of the three example scenes.

## 2. What a user can and cannot do on device today

Can:

- Run up to 128 small scenes per core in one launch, for example a batch of RL environments.
- Since steps 10 and 11 (written, not run): run one MPM scene over a whole core when it does not fit one
  partition, up to 25,600 particles or about 200,000 grid nodes (section 5.5). The other topics are as below.
- Since step 12 (written, not run): run a larger MPM scene with bricks (section 5.8) or with its particles
  streamed from HBM (section 5.9), up to about 10.7 million particles on a small grid or 162,688 on
  59 x 59 x 59 nodes (est., HBM and exchange limits), one environment per launch.
- Run the device scenes of the examples: jelly (125 MPM particles), `liquid_in_box` (12 SPH particles,
  66 boundary samples; 8 particles and 52 samples since step 1), the beam at resolution 0.05 (192
  tetrahedra, 81 nodes).
- Get a `SceneError` with the sizes and bytes when a scene passes the builder bound.
- Since steps 14 to 16 (written, not run): run one uncoupled SPH liquid larger than one partition on the
  cell-sorted step, one environment over the 128 partitions of a launch: up to about 300,000 fluid and boundary
  particles per environment (est.), as many environments as the HBM of a core holds (section 5.12). Not with
  terms, step variants, term state, the frame or the sph-rigid link; on the simulator and trainium one external
  force per environment (gravity with one particle mass).
- Since steps 7 to 9 (written, not yet run): run one elastic FEM scene larger than one partition, up to
  73,216 tetrahedra, on the wide path, one environment per launch. The beam at 0.025 (1,536 tetrahedra) and
  `examples/fem/beam.py --large` (52,728 tetrahedra) take it. With gravity, material damping and partial reset;
  with `attach=` on the simulator only (section 5.7). Not with history materials, FEM terms or step options, or
  `ns.envs_per_partition` above 1.
- Since step 13 (written, not yet run): run an elastic FEM mesh beyond the wide path, without `attach=`, on the
  streamed path: the 98,304-tetrahedron box takes it, with up to 152 environments in 12 GiB of HBM (est.); one
  environment of about 12 million tetrahedra fits that memory if the mesh numbers neighbours close (section 5.6).

Cannot:

- Run one coupled SPH scene (`couple=`) larger than one partition: the sph-rigid link runs on the all-pairs step
  only. Before steps 10 to 12 the same held for MPM (the 1,000-particle jelly), before steps 7 to 9 for FEM (the
  beam at 0.025) and before steps 14 to 16 for every SPH scene of more than a few tens of particles.
- Trust a scene just under the bound. The bounds are low for SPH and FEM, so such a scene can still fail
  with a capacity error when the kernel is built.
- Get more speed from one environment. A single environment is padded to 128 and computed 128 times; the
  127 extra lanes are free capacity only if the user adds environments.
- Use the eight cores of a chip for one scene. Shards split environments, not scenes.

The way out today is the reference device, which has no size limit.

## 3. Options compared

### 3.1 Primitives

Already used in the repo:

| Primitive | Example site |
|---|---|
| `nl.fori_loop(..., unroll=False)` with `nl.ds` HBM slices | `render/core/ray/kernel.py:256-262`, raster `_windows` |
| Indirect DMA with `scalar_offset` | `render/core/raster_device.py:45-117`, `batch_camera` |
| Per-partition indirect gather from HBM (`vector_offset`) | `shadow_resident.py:165`, `environment_clone` |
| `nc_matmul` into PSUM, `accumulate=` over blocks | `solver/newton/hessian_matrix_engine.py` (`te_hessian`) |
| `nc_transpose` | `hessian_matrix_engine`, `mpm_periodic_transfer:316`, `observation_stats` |
| One-hot by `iota` + `tensor_scalar(equal)`; matrix-engine one-hot gather | `observation_stats`, `wavefront_face` |
| Ones-matmul sum over partitions, broadcast to 128 partitions | `group_observation_stats`, raster `outer` |
| `tensor_partition_reduce`, `tensor_tensor_scan`, `nc_n_gather` | `sph_visco_remap`, `render_visibility` |
| Blocked match / deposit scatter inside a partition | `mpm_periodic_transfer._scatter` |
| Address-based SBUF allocation (first fit) | `render/core/raster_setup/kernel.py::ResidentContext` |
| Multi-stage HBM plans with scratch tensors | `resident_plan.Plan` / `Stage` / `Tensor` |
| One environment over many lanes | `render/pathtrace/pathtrace_device/static.py` (`Lanes.per_env`) |

Not in the repo, each needing a simulator check and then a chip run before anything relies on it:

- An indirect DMA write with a per-partition `vector_offset` destination.
- `dma_compute` read-modify-write scatter (indices must be unique within one DMA).
- A device sort, and compaction for particle migration.
- Runtime loops inside the `conv.Context` emission model.
- Multi-core exchange (`sendrecv`, collectives).

### 3.2 The options

| Change | Files, lines (est.) | Scene size, one core | Primitives | Risk |
|---|---|---|---|---|
| A. Exact bounds | 3 builders, tests, docs; ~200 | none; refusals honest | none | low |
| B. Trim and roll, P = 1 | MPM, FEM ~450; SPH ~2,500 | 1.5-2x per env, x128 envs | fori_loop, allocator | low |
| C. P partitions per env | runtime 800, exchange 350, FEM 950, MPM 1,850 | FEM 54-90k; MPM 44-170k | matmul | medium |
| D. Stream state from HBM | MPM +450; FEM ~1,100; SPH 3,300-5,000 | millions, time-bound | indirect DMA, sort | high |
| E. Regions with halos | ~14 files; 1,300-2,500 | SPH 1.3-2k; MPM 8-30k | compaction (absent) | high |
| F. Dense block pairs, SPH | not sized; close to D | as D | matmul | high |
| G. Several cores per env | not sized | beyond one core | collectives (absent) | high |

The files behind each line count are listed with the steps in section 5.1.

Scene size per option and solver, one environment on one core (est.):

| Option | SPH particles | MPM particles | FEM tetrahedra |
|---|---:|---:|---:|
| Today, builder bound | 89 / 29 | 343 (frame only) | 626 |
| Today, real | about 41 / under 29 | about 180 | about 304 sim, 420 trn |
| After steps 1-4 (exact, not run) | 32 / 13 | 434 | 384 sim, 552 trn |
| After steps 7-9 (exact, not run) | 32 / 13 | 434 | 73,216 (P = 128) |
| After steps 10-11 (exact, not run), P = 128, one brick | | 25,600 | |
| After step 12 (not run), bricks / streamed from HBM | | about 27,000 / about 10.7M (HBM est.), about 1.0M on 32^3 | |
| After step 13 (SBUF exact, HBM est., not run) | | | about 12M by memory, one environment |
| After steps 14-16 (est., not run), P = 128, cell-sorted | about 300k slots (sort stage SBUF) | | |
| B | 150-350 (SPH rewrite) | 300-800 | 600-700 |
| C, P = 128 | needs a new neighbour search | 44k (full frame) to 170k (trimmed) | 54k (90k with B) |
| D | 2.5M (with pair outputs) to 20M by memory | 0.5-5M at 0.1-1 s per step | about 18M by memory |
| E | 1.3k-2k | 8k-30k | not studied |

Notes per option:

- **A. Exact bounds.**
  - SPH: add `(c+1)·n + 12c` and the trainium ports to `build_sph._device_bytes`; optionally refuse on an
    instruction estimate too.
  - FEM: 166T + 22N words on the simulator, the per-stage maximum (`material`, about 126T) on trainium.
  - MPM: temporaries per particle and per node, not the frame alone.
  - Best: replay the `Context` arithmetic on the host so the bound equals what the kernel build counts.
- **B. Trim and roll, today's layout.**
  - MPM: export history only; release stencil, stress and slot force when consumed; move `mpm_step_entry` to
    the address-based allocator; drop the unused ports; compute grid position. Roll the per-node loops, or
    reuse the blocked deposit of `mpm_periodic_transfer._scatter`. About 300 lines.
  - FEM: release dead tiles in `fem_step_entry` and `fem_resident._material`; copy each output out as soon as
    it is produced; replace the `_bad_env` row loops with column reductions. About 100-150 lines.
  - SPH: the same idea is a rewrite: stream `_accumulate`, use `nc_n_gather` instead of match loops, add
    runtime loops to `Context`, capacity from the expected neighbour count (about 26 per particle), optional
    pair outputs. About 2,500 lines across about 10 kernels. Right for many small SPH environments only.
  - Bit-exact tests stay as they are.
- **C. P partitions per environment, state in SBUF.**
  - Generalise G into P: P = 1 is today, P = 128 is one environment per core, 128/P environments per launch.
    The builder picks the smallest P that fits.
  - Per-particle and per-element maths is elementwise. Laid particle-major, `(128, ceil(n/128), width)`, the
    existing emitters run unchanged with `rows = ceil(n/128)`. Padding uses the existing valid fields.
  - Only the coupling stages are new: node-to-corner gather and corner-to-node scatter (FEM), particle to grid
    and grid to particle (MPM). Both become one-hot matrices on the matrix engine with PSUM accumulation. FEM
    schedules are static and built on the host. MPM needs particles kept in fixed-capacity buckets per grid
    brick, re-sorted on the host when a bucket overflows.
  - Summation order changes, so wide paths are tested to a tolerance. A non-finite value in a 0/1 matmul
    poisons a whole block, so values are cleaned first and the bad flag carried separately.
  - Total particles per core do not grow: 128 x 343 is about 1 x 44k. C trades environment count for scene
    size. Only D raises the total.
- **D. Stream state from HBM.**
  - MPM: wrap C's particle stage in `nl.fori_loop` over HBM blocks (the `ray/kernel.py` pattern), grid in
    SBUF up to about 217k nodes, then node tiles from HBM.
  - FEM: stream each `fem_resident` stage. `material` and `advance` need no indirection; `deform` needs the
    indirect gather; `reduce` a fixed-order gather-sum or a read-modify-write scatter.
  - SPH: a new path. Particles in HBM, sorted by cell with a radix sort (one-hot histograms on the matrix
    engine, scan offsets, indirect scatter). Contiguous neighbour blocks loaded per 128-particle target block.
    Pair maths on the Vector engine with the existing emitters. A new deterministic order contract with its
    own reference model. Boundary samples become boundary particles, so the n x b pair list goes away.
  - Needs per-field row counts in HBM (no 128-row padding): 100-150 lines.
  - Time sets the practical size: about 10-20 ms per substep per 100k SPH particles, about 2 ms per step per
    1M tetrahedra from FEM traffic alone (est.).
- **E. Regions with halo exchange.** Each partition owns a region plus a halo; particles migrate between
  partitions each step. It keeps today's per-region footprint and instruction blow-up, halos are 2-3 times
  the local count on regions this small, and migration needs compaction with no precedent. Not recommended.
- **F. Dense block pairs for SPH on the matrix engine.** Static shapes and a deterministic order, but only
  4-10% of evaluated pairs are useful, fp32 matmul runs at a quarter of bf16 speed, and bit parity with the
  reference is impossible. Keep only its contiguous block loading, inside D.
- **G. Several cores per environment.** Only for scenes beyond one core's HBM or time budget. Later.

## 4. Recommendation

1. **A before the first release.** The SPH and FEM bounds admit scenes that fail at kernel build. Fix the
   bounds and the "89" in the docs.
2. **B for MPM and FEM.** Cheap, keeps the runtime, about 1.5-2x per environment, and removes the O(n·N)
   instruction wall that would block every later step. Do the SPH rewrite only if RL needs more than a few
   tens of SPH particles per environment.
3. **C's runtime mode (P partitions per environment) with per-field HBM row counts.** Shared by all three
   solvers. Keep P = 1 for batched small scenes.
4. **FEM at P = 128 first.** Connectivity is static, so it proves the runtime mode and the matrix-engine
   exchange without runtime binning. About 54k tetrahedra, 75-90k with B.
5. **MPM at P = 128 next,** built from the start as the body of a streaming loop, then **D for MPM**
   (particles from HBM, grid in SBUF). About 100k-170k particles in SBUF, millions streamed.
6. **SPH last, as D's new path.** All-pairs SPH does not survive any layout change.
7. **The builder picks the path** by size, on the same device. A scene that fits one partition keeps today's
   kernels.

Skip E and F. Leave G until a scene outgrows one core.

## 5. Step plan

### 5.1 Steps written and checked without hardware

Checks available without a chip:

- The NKI simulator checks numerics against the reference.
- `Kernel.compile()` without a device runs the trn2 compiler's SBUF allocator; `_allocated_bytes` reads it.
- `kernel.sbuf_estimate`, `kernel.live_peak` and `cx.instructions` give the build-time counts.

Steps 1 to 16 are written (not yet run on the simulator or a chip).

| # | Step | Lines (est.) | Check |
|---:|---|---:|---|
| 1 | Exact bounds (A); fix "89" in the docs. **Written; not run** | 200 | bound against `slot_bytes` and the compile |
| 2 | FEM trim, vectorised `_bad_env` (B). **Written; not run** | 150 | bit-exact tests pass, `live_peak` drops |
| 3 | MPM trim, address allocator, unused ports dropped (B). **Written; not run** | 200 | simulator vs reference |
| 4 | MPM rolled node loops (B). **Written; not run** | 100 | equality, `cx.instructions` |
| 5 | Runtime mode P, per-field HBM row counts (C). **Written; not run** | 800 | stubbed runtime tests |
| 6 | Matrix-engine exchange ops. **Written; not run** | 350 | simulator against a host model |
| 7 | FEM wide layout and schedules. **Written; not run** | 250 | every corner covered exactly once |
| 8 | FEM wide stages at P = 128. **Written; not run** | 600 | tolerance against the reference |
| 9 | FEM builder path and refusal with P, docs, large beam. **Written; not run** | 100 | compile at about 50k tets |
| 10 | MPM bucketed transfer: model, brick planner, re-bucketing. **Written; not run** | 650 | tolerance |
| 11 | MPM wide kernel at P = 128; builder picks the path. **Written; not run** | 1,200 | both paths agree |
| 12 | MPM particle streaming from HBM (D), and bricks (5.8). **Written; not run** | 4,400 | equality; compile |
| 13 | FEM streaming of each stage (D). **Written; not run** | 1,100 | equality, compile |
| 14 | SPH data contract and reference model (D). **Written; not run** | 1,000 | reference tests |
| 15 | SPH kernels (D). **Written; not run** | 1,700 | simulator against step 14 |
| 16 | SPH wiring, large liquid scene, docs (D). **Written; not run** | 600 | end-to-end simulator |

What each step touches:

1. `build_sph.py`, `build_mpm.py`, `build_fem.py`, the MPM, SPH and FEM topic pages, known limits.
2. `fem_step_entry.py`, `fem_resident.py`, `fem_mass_load`: releases and early output copies.
3. `mpm_step_state.py`, `mpm_step_entry`, `mpm_resident.py`: history-only outputs, early releases,
   `ResidentContext`, grid position computed.
4. `mpm_elastic_step._deposit`, `mpm_stress_scatter`: `nl.fori_loop` or the blocked deposit of
   `mpm_periodic_transfer._scatter`.
5. `conv.py` (`Kernel.batches`, `simulate`), `layout.py` (`tile_shape`, `pad`, the `FieldSpec.tile` hook),
   `device.py`, `resident_plan.py`, `launcher.py`.
6. A new `execute_ops` module: one-hot build, `nc_matmul` with accumulate, `nc_transpose`, PSUM copy, NaN
   cleaning, partition OR. Modelled on `hessian_matrix_engine` and `wavefront_face`.
7. New `fem_wide_layout.py`: mesh ordering, chunk map, gather and scatter schedules, a host model.
8. `fem_resident.py`, `step_fem.py`. The simulator runs the same staged kernels. Test on the 1,536-tet beam
   and a voxel block of a few thousand tetrahedra.
9. `build_fem.py`, docs, examples.
10. New `mpm_spatial_step` package: reference model, brick and bucket planner, host re-bucketing on overflow.
    As written, a brick is a run of node rows, not a box of the grid (section 5.5).
11. The new kernel with rolled loops over bricks, `mpm_resident.py`, `build_mpm.py`; as written also
    `mpm_step_entry.build`, `mpm_step_state.py`, `step_mpm.prepare` and the MPM attach.
12. The MPM wide kernel: blocks from HBM with `fori_loop` and `nl.ds`, double buffering. As written, a new
    `mpm_stream_step` package (section 5.9), and the multi-brick wide step with re-bucketing on the device in
    `mpm_wide_step`, `mpm_spatial_step`, `mpm_step_state` and the MPM solver (section 5.8); `build_mpm` picks
    between them.
13. `fem_resident.py`: `material` and `advance` first, then `deform` and `reduce`. As written (section 5.6): a
    new host planner `fem_stream_layout.py`, five streamed stages, the gathers on the matrix engine over node
    windows and `reduce` as a fixed-order gather-sum in node order; `build_fem` and `step_fem` pick it by size.
14. `build_sph.py`, `sph_step_state.py`, `sph_batch_state`: padded neighbour lists, optional pair outputs,
    boundary particles, a vectorised reference model that fixes the order. As written: the new `sph_sorted_step`
    unit and `build_sph.py` (section 5.10).
15. A new SPH package: cell key and radix sort, cell ranges and block lists, density, forces, integrate with a
    skin-based re-sort.
16. `sph_resident.py`, `step_sph`, the sph-rigid link, an HBM refusal in `build_sph.py`. As written: a new
    `step_sph_sorted` beside `step_sph`, `sph_resident.py`, `solver.py`, the link's refusal, `build_sph.py`
    (section 5.12).

The line counts are the plan's estimates, made before any step was written, except row 12: the plan gave 450
lines for the streaming alone, and step 12 as written also holds the bricks with re-bucketing on the device (about
3,000 lines of code and 1,400 of tests added by its commit).

Totals, tests included. The plan (est.): steps 1-4 about 650 lines; steps 5-9 about 2,100; steps 10-13 about
3,400 (streaming only in step 12); steps 14-16 about 3,300; about 9,500 lines in the middle case, 8,000 to 13,000
across the studies' ranges. As written (lines added by each step's commit, docs left out, later fixes not
counted): steps 1-4 about 2,700; steps 5-9 about 5,800; steps 10-13 about 11,000 (step 13's commit includes the
wide-path coverage of section 5.7); about 19,500 for steps 1 to 13, twice the plan for all sixteen. Steps 14-16
are still the plan's 3,300 (est.).

### 5.2 Steps that need a chip run

Steps 4, 8, 11, 12 and 13 are written without these answers, so each gate below now stands between a written
step and trusting it on a chip; for step 15 it still comes before the step is written.

Gate on the matrix-engine exchange (steps 8, 11, 12 and 13, written; their wide stages run on trainium):

- fp32 `nc_matmul` with 0/1 operands: bit-exact or not, and how it carries NaN and Inf.
- PSUM accumulation over many blocks, bank limits, `nc_transpose` accuracy.
- Fixed cost of a matmul and a transpose against the Vector engine; step time at P = 128 against P = 1.
- The decision: accept tolerance-based tests, or move the gather to DMA.

Gate on the rolled and streaming loops (steps 4, 12 and 13, written):

- A rolled `fori_loop` with dynamic operands and dynamic-offset DMA: correctness and per-iteration overhead.
- DMA and compute overlap (double buffering is not shown anywhere in the repo), HBM bandwidth.
- NEFF instruction count, compile time and load time for large programs.

Gate on indirect DMA and SPH (step 15, not written; step 13 as written gathers on the matrix engine and needs
none of it, section 5.6):

- Indirect scatter with a per-partition `vector_offset` destination: first in the simulator, then on a chip.
- Descriptor throughput of per-particle window gathers against contiguous block loads (decides the SPH loader).
- `dma_compute` read-modify-write ordering across DMA queues.
- Hardware against simulator numerics: the LUT reciprocal and rsqrt, scan determinism, fp32 matmul counts
  (exact below 2²⁴).

Also on the chip:

- How much HBM one core can allocate, and runtime allocation of tensors of hundreds of MB.
- Real SBUF allocation and spills against the host compile's figure.
- One environment per core against today's 128-environment batching, to set where the builder switches path.
- One environment per core under `ns.shards(8)`, with timing per core.
- Milliseconds per substep at 10k, 100k and 1M particles or tetrahedra.
- The confirm runs for today's example sizes (jelly, `liquid_in_box`, beam) on the simulator and trainium,
  still open from the device-fit work.

### 5.3 Steps 5 and 6 as written: what FEM and MPM call

Steps 5 and 6 are written and pass the static checks. Their stubbed runtime tests and their simulator tests
against the host models are written and wait for a first run. Nothing is confirmed on a chip. Both are opt-in:
P = 1 keeps every kernel, layout, build key and number of today.

The model:

- P is the number of partitions per environment. It divides 128; P = 1 is today. With P > 1 a launch covers
  128 / P environments and the batch loop runs ceil(nenv·P/128) times. G and P never both exceed 1.
- The builder records P on the model. Each field says how it sits on the device through `FieldSpec.tile`:
  - `"env"`: one partition per environment, always P = 1. Every physics field today.
  - `"wide"`: element k of environment e sits in partition e·P + k % P, row k // P. The tile is
    `(128, 1, ceil(n/P), width)`. The padding past n holds `FieldSpec.tile_fill` (None: copies of element 0).
  - `"replicated"`: the environment's value in each of its P partitions.
  - `"compact"`: one HBM row per environment, 128 / P rows per batch (the per-field row count).
- A wide field's padding holds its fill only as uploaded or written from the host. Once a kernel writes the
  field, the padding is whatever that kernel left there. Kernels clear it with `layout.wide_valid` and never
  rely on it. Fields no kernel writes (index tables, validity masks) keep their fill.
- A kernel port declares the same placement as the stored field, fill included. Launches and resident plans
  refuse a mismatch before anything runs.
- The exchange ops use the same element order. Index tables hold local slots (the slot in environment 0); the
  ops add each partition's environment base on the device. So one environment's index table is the same in
  every launch position, and the copies of environment 0 that pad the last launch touch only their own
  partitions.

What the FEM and MPM steps call, in order:

1. Pick P before `bind_batch`: `P = layout.choose_partitions(lambda P: need(P) <= conv.CAPACITY)`, then
   `model = layout.with_partitions(model, P)`.
2. Mark state. Per-element, per-node and per-particle FieldSpecs get `tile="wide"`. Validity fields add
   `tile_fill=0`; index fields add `tile_fill=exchange_ops.static.NONE`. Per-environment values such as `dt` get
   `"replicated"` or `"compact"`. A non-`"env"` FieldSpec cannot have a `tile_tail`.
3. Build kernels with `cx = conv.Context(1, partitions=P)` and wide tiles `cx.temp(cx.wide_rows(n), width)`.
   Per-element emitters run unchanged on them.
4. Make kernels with `conv.Kernel(..., partitions=P, port_tiles={port: "wide" | "replicated" | "compact"},
   port_fills={wide port: fill})`. A port left out is `"replicated"`. Then
   `exchange_ops.kernel.check_index_ports(kernel, index_ports)`.
5. Resident scratch values: `resident_plan.Tensor(shape, dtype, layout.Placement(P, "wide", fill))`. Kernel port
   shapes are `(spec.rows, prod(spec.row_shape))`.
6. Exchange (from `neuron_sim.runtime.exchange_ops`):
   - Host: `static.index_table(targets, P)` (local slots), `static.gather_schedule(index, source_rows)`,
     `static.scatter_schedule(index, target_rows)`, `static.pack` / `unpack` for tests.
   - FEM gather, per corner j: `kernel.emit_gather(cx, corner_x.cols(3*j, 3), node_x, corners.cols(j), schedule)`.
   - FEM scatter: `kernel.emit_scatter(cx, node_f, [(corner_f.cols(3*j, 3), corners.cols(j)) for j in
     range(4)], schedule, add=False)`.
   - MPM: particle to grid is `emit_scatter` with one term per stencil node; grid to particle is `emit_gather`.
   - Width is at most 512 per op; the caller splits wider tiles with `Tile.cols`.
   - With P < 128 several environments share a block, and one non-finite value poisons every output of its
     block. Run `kernel.emit_clean` on the source of every exchange (gather `nodes`, scatter term `items`),
     carry `bad`, and reduce it with `kernel.emit_partition_or`. Only P = 128 with a source known finite may
     skip it.
   - Lower with `kernel.execute_ops(slots, cx.ops)`, which hands every other op to `conv.execute_ops`.
     `kernel.sbuf_bound(cx)` adds the transpose identity to the live peak.
7. Host models and simulator tests: `layout.Placement(P, tile, fill).spread` / `join`,
   `layout.batch_count(nenv, 1, P)`, and `exchange_ops.reference` (`gather`, `scatter`, `onehot` with
   `partitions=P`, `clean`, `partition_or`).

Paths that still assume 128 rows per batch and refuse or must avoid placed fields: the packed and sharded
indexed reset (`step_index_reset._check_packed_layout` refuses them by name; the one-core resident reset
writes placed history fields on the host), dynamics queries, renders, and resident extensions with packed
physical leaves (`bind_batch` refuses them). The chip questions of section 5.2 gate step 8, plus these from
steps 5 and 6: loading a compact port (128 / P rows broadcast over the environment's partitions), device tensors
whose first dimension is not 128, the tail merge of the last partial batch on wide fields, host writes of one
environment into a placed field, and `tensor_scalar` with a per-partition operand on the base shift.

What the FEM steps 7 to 9 call (section 5.4 gives the path):

- Item 1: P is 1 or 128 (`build_fem._path_partitions`), recorded by `step_fem._prepare` under
  `layout.PARTITIONS`; `layout.choose_partitions` is not used.
- Item 2: `step_fem._wide_fields` marks every per-node and per-element field `"wide"`, `valid` with fill 0.
- Items 3 to 5: `Context(1, partitions=P)`, `Kernel(..., partitions, port_tiles, port_fills)` and placed
  `resident_plan.Tensor`s in `fem_resident._kernel` and `_build_wide`.
- Item 6: `fem_wide_layout.build(tets, nnode, P, order='none')` and `check`; `index_tile` (or
  `fem_resident._wide_constant(mesh.corners, P, NONE)`) for the physical corner table; `emit_gather(...,
  layout.gather[j])` per corner and `emit_scatter(..., layout.scatter)` with four terms; `emit_clean` and
  `emit_partition_or` when P < 128. Another order needs the fields stored with `to_wide` and read back with
  `from_wide`.
- Item 7: `Placement.spread` / `join` in `fem_step_entry._run_program` and the tests.

### 5.4 Steps 7 to 9 as written: the FEM path by size

Written with tests, not yet run. FEM is the first user of steps 5 and 6. A mesh that fits one partition keeps
today's kernels, build keys and numbers; nothing below runs for it.

The path. `build_fem._path_partitions(ntet, nnode, device)` is the one rule, and `step_fem._partitions` calls it:

- cpu, and a mesh whose step fits one partition (`build_fem._step_bytes`): P = 1, today's kernels, unchanged.
- A larger elastic mesh on the simulator or trainium: the wide stages at P = 128, one environment per launch,
  when they fit (`build_fem._wide_step_bytes`, a host replay of the four wide `fem_resident` stage kernels,
  each stage's `Context.slot_bytes` plus the 512-byte transpose identity in the two stages that gather).
- Beyond both, since step 13: the streamed stages, also at P = 128 (section 5.6). `scene.build` refuses only a
  mesh beyond them too (windows past one partition in the mesh's order, or environments past HBM) with a
  `SceneError` that gives the sizes, the bytes per partition and the most tetrahedra that fit on the wide path;
  `step_fem.enable` raises `CapacityError` with the streamed figures before any kernel is built. A mesh beyond
  one partition with `attach=` runs the FEM-rigid link wide on the simulator up to the wide bound, and is
  refused on trainium (section 5.7).

Who sets P:

- `scene.build` passes `ns.fem.Options(mesh, state, partitions=128)` for the wide path, and no `partitions`
  otherwise.
- `ns.fem.Options` made by hand: `partitions=None` (the default) or 1 keeps P = 1 whatever the size, as before
  steps 7 to 9. 128 asks for the wide path; since step 13 a mesh whose wide stages do not fit gets the
  streamed stages, and one beyond those raises `CapacityError` at attach, before any kernel is built. cpu
  ignores it.
- `step_fem.enable` picks by size with the rule above.
- P > 1 is refused at attach for material history, FEM terms and the `stress`, `nodal` and `advance` options
  (`step_fem._prepare`). P > 1 with `ns.envs_per_partition` above 1 is refused only when the kernels are built
  (G is set at step time).

Step 7, `fem/core/fem_wide_layout.py` (host only, NumPy and `exchange_ops.static` / `reference`):

- `build(tets, nnode, P, order='none')` gives a `FemWideLayout`: `corners` (local node slots, `(T, 4)`),
  `gather[j]` (the node blocks each element block reads, per corner) and `scatter` (the element blocks each
  node block sums). `check(layout)` replays the one-hot matrices of one launch and refuses unless every corner
  is read once and added once, padding reaches nothing and no hit crosses environments.
- `index_tile(layout)` is the physical `(128, tet_rows, 4)` corner table of one launch, padded with `NONE`; it
  equals `layout.Placement(P, "wide", NONE).spread` of the table and `fem_resident._wide_constant`.
- `gather` / `scatter` are host models of the exchanges (equal to `nodes[:, tets]`, signed zeros aside, and to
  `np.add.at` to float32 rounding); `exchange_counts` gives the matmul counts beside the dense counts.
- `order='auto'`, `'rcm'` and `'nodes'` renumber elements and nodes to shrink the schedules (the 1,536-tetrahedron
  beam at P = 128: 66 / 68 matmuls for the gathers / the scatter with `'auto'`, 192 / 192 dense). Step 8 uses
  `'none'`, the mesh's own order, because the runtime stores every wide field in mesh order. Any other order
  needs every wide field uploaded with `to_wide` and read with `from_wide`, and `check` cannot catch a mix-up.

Step 8, `fem_resident`, `fem_step_entry`, `step_fem`:

- `fem_resident.build` on a model with `layout.partitions(model) > 1` builds the four stages wide: every port a
  `"wide"` field (`valid` pads with 0), constants laid out wide, the corner table loaded as a constant (so
  `check_index_ports` has no port to check). `deform` gathers the corner positions and velocities
  (`emit_gather`, one per corner); `reduce` gathers the corner accelerations and sums the corner masses, loads
  and forces into the nodes (`emit_scatter`, four terms); `material` and `advance` are today's emitters on
  `ceil(n / 128)` rows. Stages lower through `exchange_ops.kernel.execute_ops`; `sbuf_peak` is the slot sum
  plus the identity, and a stage refuses above one partition.
- Trainium: `step_fem._resident_items` stores the FEM fields wide (`_wide_fields`) and runs the resident
  program. Simulator: `fem_step_entry.build` returns a `conv.LocalPlan` that launches the same four stage kernels
  on host data (`_run_program`, `Placement.spread` / `join` per launch).
- With P < 128 (tests only) every exchange source is cleaned first and an environment with a non-finite source
  gets NaN in that exchange's outputs. Per-element values follow today's kernels; node sums agree to float32
  rounding of the summation order.

Step 9, `build_fem` (table: exact host replay, not yet checked against a kernel build):

| Scene | Rows (elements, nodes) | Largest wide stage, bytes per partition |
|---|---:|---:|
| Beam 0.025, 1,536 tetrahedra, 425 nodes | 12, 4 | 5,744 (`reduce`) |
| `examples/fem/beam.py --large`, 52,728 tetrahedra, 10,388 nodes | 412, 82 | 153,264 (`material`) |
| Box 0.4 x 0.1 x 0.1 m at 6.25 mm, 98,304 tetrahedra, 18,785 nodes | 768, 147 | 285,696 (streams, step 13) |

The `material` stage, 372 bytes per row of 128 tetrahedra, binds from a few hundred rows on: up to 73,216
tetrahedra (572 rows) fit, fewer once the mesh has more than about 86,000 nodes (69,632 at 100,000 nodes).

Known gaps, not fixed:

- The simulator and trainium choose by their own one-partition kernel, so a mid-size mesh can differ: the
  0.85 m bar at 0.05 m (408 tetrahedra) is wide on the simulator and one partition on trainium. A test runs
  both programs in the simulator against the reference.
- `step_fem._partitions` imports `build_fem` inside the function, the only physics module that reaches the
  builder layer. Moving the replays into `fem/core` would need function-level imports in `build_fem` (the layer
  table does not let `deformables` import `fem` at module level) and keep two homes for one replay; left as is.
- On trainium no coupling link reads the wide fields: the FEM-rigid link is refused beyond one partition there
  (section 5.7), and joining links have no terms there. Partial reset is covered in section 5.7.

Still to confirm with a run: every NumPy test of `test_fem_wide_layout.py`; the simulator tests of the corner
gather and scatter, of the wide program against the reference (beam, block, the 408-tetrahedron bar, another
topic declared, P = 32 sharing), and of the replay against the wide stages' `sbuf_peak`; the reference-path
tests of `test_build_fem.py`; the chip questions of section 5.2 (fp32 0/1 matmul, PSUM chains,
`nc_transpose`); the trn2 compile of the large beam and its time per step against P = 1.

### 5.5 Steps 10 and 11 as written: the wide MPM path

Written and statically checked; their NumPy tests, simulator tests and the builder's reference-path tests wait
for a first run. Nothing is confirmed on a chip.

How the path is chosen (`build_mpm._device_path`, on the simulator and trainium, `MpmElastic` only):

1. Today's step fits one partition (`_step_bytes` at most 212,984): today's kernel, today's numerics, the same
   numbers. The device jelly and every scene that fitted before keep their path.
2. Otherwise the wide step at P = 128 when it fits: `_wide_bytes` (an exact first-fit replay of
   `mpm_wide_step.kernel`, the nc_transpose identity included) at most 212,984, and `_wide_instructions` (the
   exchange ops' own count) at most 1,000,000 per step. `numerics` adds `mpm_partitions` = 128.
3. Otherwise the wide step with several bricks that keeps its own bucket order (step 12, section 5.8) when a
   brick plan fits.
4. Otherwise the streamed step (step 12, section 5.9) when it fits.
5. Otherwise a `SceneError` with the sizes, the rows per partition, the bytes, the instructions, the most
   particles on this grid, why the closest brick plan and the streamed step do not fit, the largest near-cubic
   grid for these particles and the most streamed particles on this grid.

Why always P = 128 and not the smallest P that fits (section 5.3, item 1):

- The builder declares no brick rows, so the step runs one brick: every particle row meets every node row.
  The exchange costs about 48 instructions per pair, `48 * ceil(n/P) * ceil(N/P)` per launch, and a batch takes
  `ceil(nenv * P / 128)` launches. The total falls as P grows, and the bytes per partition fall too.
- The FEM builder takes P = 128 for its wide path as well, so a model with both wide steps stores one P.
- Smaller P stays available: the kernel, the replays and the exchange ops take any P that divides 128, and
  tests cover P = 32.

Why one brick (on this path; section 5.8 gives the bricked path of step 12):

- Several bricks need the particles in bucket order at every step. A particle that moves more than `drift`
  cells from its bucket's home is a stray: the step flags it in `abnormal` and loses its exchange outside the
  window. `mpm_spatial_step.host.rebucket` restores the order on the host, but no step loop calls it, and the
  runtime has no host stage between two device steps (on trainium the batch stays resident).
- With one brick any order is correct, at the cost of the dense exchange above.
- Bricks become useful once something re-buckets between steps: a host stage in the runtime, or a device sort.
  Step 12 does it on the device: the bricked step moves the particles between buckets itself (section 5.8).

API, consistent end to end:

- `mpm_wide_step.static`: `PARTITIONS = "mpm_partitions"`, `ROWS = "mpm_brick_rows"`, `DRIFT`; `partitions(model)`
  reads only the MPM setting (stat or numeric), never the model-wide P. `of(model)` gives the `Bricks`.
- `mpm_step_entry.build(m)` returns the wide kernel when `partitions(m) > 1`, for the simulator, the dispatch and
  the resident program alike. Its build refuses a model whose stored P (`layout.partitions`) differs.
- `mpm_step_state.build` marks the particle and node fields `"wide"` (`particle_valid` pads with 0) and the plane
  fields `"replicated"` when `partitions(model) > 1`.
- `step_mpm.prepare(model, device)` applies `layout.with_partitions(model, P)` on "sim" and "trn" (cpu keeps the
  model) and refuses a model that already stores another P > 1. `ns.mpm.Options.attach` passes it as the
  `Attachment.prepare` hook; `step_mpm.enable` calls it. The attach refuses stages, terms and fibres with P > 1.
- `build_mpm`: `_step_bytes`, `_wide_bytes`, `_wide_instructions`, `_path_partitions`, `_device_partitions`;
  `build` checks that the Sim's model declares the P it chose.
- `mpm_spatial_step` (internal, reference): `static.plan_bricks`, `host.plan`, `host.rebucket`, `host.prepare`,
  `reference.run` and `advance`, on the slot layout `128 * (f // P) + f % P` that the kernel uses.

Numbers (exact replay, P = 128, one brick, 7 planes):

| Scene | Path | Bytes per partition | Exchange instructions |
|---|---|---:|---:|
| Device jelly, 125 particles, 7 x 7 x 9 | today's kernel | 85,820 | |
| 125 particles, 9 x 13 x 13 | wide | 2,880 (231,096 on one partition) | 775 |
| cpu jelly, 1,000 particles, 23 x 23 x 23 | wide | 15,120 (1,847,672 on one) | 37,203 |
| `--large` jelly, 8,000 particles, 19 x 19 x 27 | wide | 70,040 | 233,608 |
| 10,010 particles, 22 x 22 x 22 (the kernel's test scene) | wide | 84,428 | 319,423 |
| 24,389 particles, 4 x 4 x 4 | wide | 203,100 | 10,876 |
| 27,000 particles, 4 x 4 x 4 | streamed (section 5.9) | 224,300 wide | 11,996 |
| 1,000 particles, 83 x 83 x 83 | refused | 590,432 | 1,720,423 |

- About 1,060 bytes per row of 128 particles (twice today's step per particle: the `(rows, 64)` items, their
  cleaned copy and the finite mask live together) and about 131 per row of 128 nodes.
- Bounds: 25,600 particles on the smallest grid (bytes); 59 x 59 x 59 nodes for 125 to 1,000 particles
  (bytes); 32 x 32 x 32 for 10,000 particles (instructions). Section 3.2's 44k to 170k assumed bricks and the
  trimmed frame; one brick and the cleaned items halve the particle bound.
- Results agree with today's step to float32 rounding (the node sums add in another order); a non-finite
  value gives NaN where today's step may hold an infinity.

Known gaps:

- One environment per launch at P = 128, so 128 environments take 128 launches. Chip timing decides whether a
  mid-size scene should rather stay at a smaller P with several environments per launch.
- The indexed reset (`step_index_reset`) resets wide history fields on the host, as for FEM (section 5.7);
  the other MPM device segments keep one partition per environment, so a wide scene runs only the step and
  that reset.
- No other operator, term or fibres on the wide path; no G > 1.

Runs still needed:

- Simulator: every test of `tests/mpm/core/test_mpm_spatial_step.py` and `test_mpm_wide_step.py`; the builder's
  `test_wide_bytes_are_what_the_wide_kernel_build_counts` (`sbuf_estimate == _wide_bytes`, and the exchange
  count within the kernel's instructions); the wide path against cpu through `scene.build`; the `--large`
  example.
- Chip: the section 5.2 gate (fp32 0/1 `nc_matmul` exactness and NaN, PSUM chains, `nc_transpose`, the base
  shift), the trn2 compile of a program of up to 1,000,000 exchange instructions, a multi-row `nl.ds` copy
  inside `nl.fori_loop` (bricks only), and time per step at P = 128 against today's kernel.

### 5.6 Step 13 as written: FEM stages streamed from HBM

Written with tests, not yet run. A mesh that fits one partition, and a mesh whose wide stages fit, never reach
it: the streamed path is taken only when `build_fem._wide_step_bytes` passes one partition, for an elastic mesh
without `attach=`.

The path by size, `build_fem._path(ntet, nnode, device)`:

- `"one"`: cpu, or the step fits one partition (`_step_bytes`). Today's kernels.
- `"wide"`: the four wide stages fit (`_wide_step_bytes`). Section 5.4.
- `"stream"`: beyond that. `_path_partitions` gives 128 for both `"wide"` and `"stream"`, because the fields are
  stored the same way (`layout.Placement(128, "wide")`, mesh order); no per-field HBM row counts are needed.

Who records it:

- `scene.build` passes `ns.fem.Options(mesh, state, partitions=128)` as for the wide path. At attach,
  `step_fem._prepare(..., partitions=128, stream=None)` picks by size: `step_fem._stream_blocks(mesh, nenv)`
  returns None when the wide stages fit, else the builder's blocks, recorded under
  `model.stat[step_fem.STREAM_KEY]` (a plain 5-tuple). `stream=False` keeps the wide stages; a
  `fem_stream_layout.Blocks` sets them (128 partitions only). Any other value is a `ValueError`.
- `step_fem.enable` picks the same way. `fem_resident.build` and `fem_step_entry.build` give the streamed
  stages when the model carries the blocks; the simulator runs the same five stage kernels as trainium through
  the staged plan.

The host plan, `fem/core/fem_stream_layout.py` (NumPy only):

- `Blocks(elements=4, nodes=2, rows=64, buffers=2, slack=256)`: element rows per gather group, node rows per sum
  group, rows per material and advance group, SBUF tile sets, and the most rows a window may add past the
  narrowest one to cut loop segments.
- `plan(layout, blocks)` needs P = 128 and `order="none"`. Each pass splits its rows into groups; each group of
  an exchange pass reads one window of source rows; the schedules are the union over the groups, relative to the
  window, so one op stream serves every group; groups form segments in which the target and window starts are
  affine in the loop counter.
- `check(plan)` refuses a group whose items meet a row outside its window or its schedules. `mesh_plan(tets,
  nnode, blocks)` is the checked plan, kept for the last meshes, so the builder, `step_fem` and the kernel build
  plan one mesh once.
- `gather` / `scatter` are host models of the device's group order; they equal `fem_wide_layout.gather` /
  `scatter` exactly, up to the sign of zero, for finite values.

The five stages (`fem_resident._build_stream`):

| Stage | Pass | Reads | Exchange |
|---|---|---|---|
| `stream_deform` | element groups | position, velocity (window), valid; corner table, gradients | corner gather |
| `stream_material` | rows | `_material` on 64-row groups | none |
| `stream_load` | element groups | density, acceleration (window), valid; corner table, vertices | corner gather |
| `stream_reduce` | node groups | element mass, load and forces (window), fixed; corner table (window) | gather-sum |
| `stream_advance` | rows | `_advance` on 64-row groups | none |

- Each stage builds one `Context(1, 128)` op stream for one group. The launch runs each segment as one unrolled
  group or as `nl.fori_loop` with one group per buffer set; a counter tile holds the group's base and a
  `fem_rebase` op (one Vector `tensor_scalar` per row) moves the corner table's local slots onto the window.
- `deform` and `load` gather on the matrix engine (step 6 ops), not by indirect DMA. `reduce` is a fixed-order
  gather-sum in node order: no read-modify-write and no cross-queue ordering. The indirect-DMA items of the
  section 5.2 gate are not needed by this path.
- Each stage declares `buffers` x its slot bytes, plus the transpose identity in the two gathering stages, and
  refuses above one partition. With finite inputs every value equals the wide stages', the node sums up to the
  sign of a zero. A NaN or an infinity in a window row reaches every group whose union schedule visits its
  block, within the environment.
- The mesh tables (corner table, gradients, geometry, material, vertices) are embedded as `nl.shared_constant`
  and sliced per group with `nl.ds`, about 200 bytes per tetrahedron in the kernels' constants.

The builder (`build_fem`, exact SBUF replay, HBM estimate):

- `_stream_choice(tets, nnode)` tries the blocks `(4, 2, 64)`, `(2, 1, 32)`, `(1, 1, 16)`, each with window slack
  256 then 0, each with two buffers then one, and takes the first whose five stages fit one partition
  (`_stream_stage_bytes`, the stages' `sbuf_peak` tile by tile). None of it grows with the mesh, only with the
  windows, which follow how far apart the mesh numbers neighbours.
- `_stream_hbm_bytes(ntet, nnode)`: per environment, 206 words per element slot (124 stored fields, 82 handed
  on between stages) and 46 per node slot (26 and 20), that is about 824 bytes per tetrahedron and 184 per
  node; once, 50 words per element slot of tables, about 200 bytes per tetrahedron. Against `_HBM_BYTES`, 12 GiB
  per core (est.: 96 GiB per trn2 chip over 8 cores).
- `scene.build` refuses with the windows and stage bytes when no blocks fit, or with the HBM bytes and the most
  environments that fit when `nenv` does not; `step_fem._stream_blocks` raises `CapacityError` with the same.

| Scene (HBM est.) | Per environment | Tables | Environments in 12 GiB |
|---|---:|---:|---:|
| Box 0.4 x 0.1 x 0.1 m at 6.25 mm, 98,304 tetrahedra, 18,785 nodes | 84,465,152 B | 19,660,800 B | 152 |
| 1,000,000 tetrahedra, 180,000 nodes | 857,190,912 B | 200,012,800 B | 14 |
| One environment | | | about 12 million tetrahedra |

Known limits, not fixed:

- The `reduce` window spans about one layer of the mesh's elements, so a voxel cross-section beyond roughly
  100 x 100 cells does not fit one partition and is refused with the windows and bytes (est.). Length is
  limited only by HBM and time.
- A mesh numbered at random has windows near the whole mesh and is refused; the voxel mesher numbers
  neighbours close. The streamed path needs the mesh's own order (`order="none"`), like the wide path.
- `attach=` has no streamed path: an attached mesh beyond the wide bound is refused on both devices. History
  materials, FEM terms and step options are refused as on the wide path. Gravity, damping, partial reset and
  the indexed reset of wide fields work as on the wide path (same fields, same placement).
- Groups run one after another, one launch per environment; time per step is not measured.

Runtime change requested (not made; `runtime/resident_plan.py` is outside this step): read-only constant
tensors as resident program inputs, uploaded once per model and shared by all environments, so the streamed
mesh tables can move from embedded constants to HBM ports.

Still to confirm with a run: the NumPy tests of `tests/fem/core/test_fem_stream_layout.py`; the host and
simulator tests of `tests/fem/core/test_fem_stream_stages.py` (program shape, `sbuf_peak` equal to the replay,
streamed stages equal to the wide stages on the block and the beam, a Sim step against the reference, the
trainium program in the simulator, one group per pass); the streamed tests of `test_build_fem.py`; the compiled
test `test_compiled_streamed_stages_match_the_simulator` (trn2 compile of `nl.fori_loop` with `nl.ds` slices of
shared HBM and of `nl.shared_constant`). On a chip: rolled loops with dynamic-offset DMA and their overhead,
whether two buffers overlap loads with compute, HBM bandwidth and time per step, how much HBM a core can
allocate, NEFF size with the embedded tables (about 200 MB at 1M tetrahedra), compile time at 100k to 1M
tetrahedra.

### 5.7 Wide-path coverage as written: the FEM-rigid link, terms, history, reset

Written with tests, not yet run. Scenes that fit one partition keep today's kernels and numbers: every change
below is taken only when the FEM model records P > 1 (`layout.PARTITIONS`), which only a mesh beyond one partition
gets.

What runs on the wide path:

| Feature | Simulator | Trainium |
|---|---|---|
| Elastic advance with body load (gravity, `set_acceleration`) | yes (step 8) | yes (step 8) |
| Material damping (`bulk_damping`, `shear_damping`) and the stress state the advance writes | yes | yes |
| Material history fields the elastic advance carries unchanged | yes, bits kept | yes, bits kept |
| `sim.reset(env_ids=...)` | yes (host arrays) | yes: `device.write` lays an environment's rows out by placement |
| Indexed reset naming wide history fields (`step_index_reset`) | yes (host arrays) | yes: reset on the host |
| FEM-rigid link (`attach=`) | yes, wide | refused at build, with the reason |
| FEM terms, `stress`, `nodal`, `advance` options | refused at attach | refused at attach |
| Link heat term `fem_rigid_heat`, `temperature`, link variants | refused at attach | refused (link refused) |
| `FemPlastic`, `FemViscoelastic` (history advance) | one partition; refused beyond it at build | refused (as before) |

The FEM-rigid link on the simulator (`coupling/fem_rigid`):

- `fem_rigid_step.extension(..., partitions=None)`: None or 1 keeps P = 1; 128 is the wide path
  (`_link_partitions`: elastic advance only, simulator only; cpu ignores it). `scene.build` passes 128 through
  `ns.coupling.Link("fem", "rigid", ..., partitions=128)` when the mesh takes the wide path. The material model
  carries `layout.PARTITIONS`, so `fem_step_entry.build` gives the staged form of the four wide stages.
- `fem_rigid_step._build` with P > 1 (G = 1, no history, no variant): the material response is the staged plan;
  the exchange is `fem_rigid_exchange.kernel._build_wide`; the commit is `_wide_nodal` (the masked corner forces
  summed into the nodes with `fem_resident._scatter_corners`, then `fem_nodal_step`'s node update on wide rows);
  the field sums are `_wide_adder` (elementwise on `ceil(width / 128)` rows, so the same bits as `_adder`). The
  body-sized kernels (point motion, wrench merge, generalized load) are unchanged.
- The wide exchange keeps the links and the bodies in every partition (`"replicated"` ports, today's
  `fem_rigid_attachment._links` unchanged) and the mesh nodes wide. A bound link reads its four corner nodes
  with one gather per corner (every partition of a link row reads the same node, so the material points are
  today's values); the link force goes back with one scatter of four terms whose index is live only in
  partition `r % 128` of link row `r`, so each link adds once. Node sums add in the matrix engine's order:
  float32 rounding, not bit for bit. Its bytes per partition grow with the links (every partition holds them
  all); `scene.build` refuses a scene whose exchange does not fit (`_check_wide_links`, on a simulator Sim), and
  `fem_rigid_step.extension` raises `CapacityError` for hand-made links. `scene.build` also replays the commit
  kernel's bytes (`build_fem._wide_commit_bytes`, 116 per element row, 104 per node row and 1,024); they pass
  the wide stages' only for a mesh with far more node rows than element rows.
- Known cost of the wide exchange: each gather or scatter matmul carries one link row, so 127 of the 128 lanes
  idle. About 40 instructions per link for the gathers (four corners, position and velocity) and 8 per link
  for the scatter, every launch, one launch per environment. Bytes are checked, the instruction count is not;
  scenes with many attached nodes will feel it.
- Non-finite values in the wide exchange: its sources are not cleaned (P = 128, as in `fem_resident`), so a
  non-finite node makes NaN every material point that reads its 128-node block, and a non-finite link force,
  held in every partition of its row, makes NaN all 128 nodes of each block it adds into, not only its four
  corners. It stays within the environment.
- Trainium: `_build_resident` and `_link_partitions` refuse P > 1. The link's resident program
  (`fem_rigid_resident.frame`) reads rigid fields stored one partition per environment and would read FEM fields
  stored over 128; `device._check_placements` and `resident_plan.build` refuse that mix.

Terms and history:

- Gravity is the advance's `acceleration` input and damping its viscous stress; both are in the wide stages.
- Every FEM term holds the whole mesh in one partition (kernels, or a host advance with kernels).
  `ns.fem.Options.attach` refuses any term with P > 1 by name (`fem/solver._refuse_wide_terms`); before, the heat
  terms without term state were not refused and would have failed at their first launch.
- The simulator's history advance is one kernel with one environment per partition (`fem_step_entry`
  `emit_history`), not a host advance as the builder said. Its tables alone take 204 bytes per tetrahedron and
  48 per node (exact lower bound of its live bytes), so `build_fem._check_history` refuses a history mesh above
  one partition on the simulator; the 1,536-tetrahedron beam needs 333,744 bytes.

Runtime changes the trainium link needs (not made; `runtime/conv.py`, `layout.py` and `resident_plan.py` are
outside this step):

- A movement in one resident program between a default-placement field (one environment per partition, batches
  of 128) and a P = 128 placement: environment `e` is row `e % 128` of batch `e // 128` on one side and its own
  batch on the other. Or: let a P > 1 kernel read a default-placement per-environment field as `"compact"`.
- `resident_plan.build` accepting leaves of different P in one program, with the batch loop of each leaf.
- Then `fem_rigid_resident.frame` can bridge the rigid snapshot into replicated link and body ports and run the
  wide exchange, node update and staged material leaves.

Still to confirm with a run: the simulator tests of `tests/fem/core/test_fem_wide_reach.py` (wide exchange
against the reference and today's kernel, wide node update, body load and damping, partial reset) and
`test_wide_attached_beam_follows_the_reference` in `tests/api/deformables/test_build_fem.py`; the in-memory
trainium reset tests; a trn2 compile of the wide exchange (its gathers transpose replicated rows).

### 5.8 Step 12 as written: bricks that keep their own order

Written and statically checked; no test has run. Nothing is confirmed on the simulator or a chip.

What it is: the wide step (section 5.5) with several bricks, the particles kept bucketed by brick between steps by
the step itself. The setting `mpm_rebucket` = 1 (a stat of 1 or True, or a numeric of 1) beside `mpm_partitions`
and `mpm_brick_rows` turns it on (`mpm_wide_step.static.Bricks.rebucket`, `rebucketed(model)`). One brick, and
several bricks without the setting, keep the instructions of section 5.5; only this path is new. Each particle
exchanges only with its brick's window (home plus halo), so a step costs about `48 * particle_rows * window`
exchange instructions per brick instead of `48 * R * M`.

Kernel (`mpm_wide_step.kernel._emit_rebucketed`, which `emit` calls when `Bricks.rebucketed` holds), before the
stencil:

- Homes: the base node of each particle, by the stencil's own arithmetic (`_base`), gives its home brick. An
  active particle homed in another brick at most `band` bricks away is a mover. `band` is
  `max(1, ceil(reach / (rows * 128)))`, at most `count - 1`: the step moves every particle that left its home
  brick, so one cell of motion per step never takes a particle farther.
- Pairing, one runtime loop over the bricks: the movers homed in brick `h` (over the `2 * band + 1` buckets
  around it) and the empty slots (invalid particles) of bucket `h` are each ranked in slot order. The rank is an
  exclusive prefix count: two `nc_matmul` with constant 0/1 matrices (partitions before, and same environment)
  and two Vector adds per row (`_rank`, op `wide_rank`). Two scatters write each side's slots into rank order; two
  gathers pair rank `i` with rank `i`. Movers past the last empty slot stay.
- Move, one runtime loop: per bucket one gather of the fields of `static.MOVED` (33 words) from a stack padded with
  `band` empty buckets, each float field cleaned with its own flag. A slot that keeps its particle keeps its bits.
  The step writes the moved inputs and `particle_id` back, so the binding is `mpm_step_state.REBUCKETED`.

Then the stages of section 5.5 on the moved particles, with the per-particle work of both transfers done one
bucket at a time inside the brick loops, and those outputs written to HBM per bucket (`store_rows`, a DMA at a
runtime row offset). A particle the step could not move keeps its slot; when its stencil has left the window it is
a stray, flagged in `abnormal`, as before.

Reference and host: `mpm_spatial_step.reference.rebucket` models the pairing exactly, `move` the gather (NaN for a
moved field with a non-finite component), `step` the whole step. The host fallback is
`mpm_spatial_step.host.repair` (strays only, swap with an inactive slot whose bucket's window holds the stencil)
and `arrange` (plan from scratch).

Sim: `ns.mpm.Solver` gives and takes the per-particle fields in particle order (by `particle_id`) on a
re-bucketing model, so body views keep their runs. `write` re-buckets on the host; `rebucket()` repairs the
environments flagged in `abnormal`. The attach puts the given state in bucket order and makes
`particle_id` a permutation: a slot with `-1` (empty) gets an unused id, ascending in slot order; an id out of
range or held twice is an error. The order lives in the batch fields, so `Sim.step`, reset, clone and save/restore
carry it with no extra code.

Sizing (`mpm_spatial_step.static`): `rebucket_instructions` gives `(program, step)`, the exchange in the program
(each loop body once) and per step, as the emitters count it; `rebucket_bytes` is a bound on the peak (every tile
that may be live in each stage, loop scratch counted twice), not a first-fit replay; `plan_rebucket` picks the
brick rows of the fewest instructions per step within the bytes, a program limit and an optional step limit.

Builder (`build_mpm`): the bricked path sits between the one-brick wide path and the streamed path, and is tried
whenever the one-brick wide step does not fit, by bytes or by instructions (the step with re-bucketing works one
bucket at a time, so it can fit where the one-brick bytes do not):

- `_brick_plans` plans the bricks from the bodies' particles in the simulation's dtype: for every node-row count
  that gives a different number of bricks, `plan_bricks` sizes the buckets (the fullest brick plus a quarter, in
  whole rows), with `rebucket` set. The plans are ranked as `plan_rebucket` ranks them: fewest step
  instructions, then bytes, then rows.
- `_bricked_need` is `(rebucket_bytes, *rebucket_instructions)`; `_bricked_fits` holds when the bytes fit one
  partition, the program 1,000,000 and the step 100,000,000 (`_STREAM_STEP_LIMIT`). The first plan that fits and
  whose `nenv` environments of slots fit the HBM of a core (`_stream_hbm_bytes`, est.) is taken.
- `numerics` declares `mpm_partitions` = 128, `mpm_brick_rows`, `mpm_rebucket` = 1 and, as `mpm_nparticle`, the
  slots of all buckets. The frame (`_frame`) puts the bodies' particles first and spare invalid slots with no
  mass after them, numbers `particle_id` in that order and sorts every environment into bucket order
  (`host.plan`). `build` refuses a Sim model whose slots, brick rows, drift or `mpm_rebucket` differ.
- The sizes are a bound, not a replay: the simulator test checks `sbuf_estimate <= rebucket_bytes`.

Numbers (builder, 7 planes; the bytes are the `rebucket_bytes` bound):

| Scene | Plan | Slots | Bytes, up to | Exchange, program / step | Environments (HBM est.) |
|---|---|---:|---:|---:|---:|
| 8,000-particle jelly at 0.01 m, 43 x 43 x 43 | 2 bricks of 311 rows | 11,520 | 203,304 | 843,504 / 1,686,843 | 459 |
| 27,000-particle cube, 20 x 20 x 20 | 21 bricks of 3 rows | 48,384 | 198,064 | 31,029 / 648,309 | 214 |
| 27,000-particle cube, 21 x 21 x 21 (the test's) | 19 bricks of 4 rows | 53,504 | 210,136 | 35,095 / 663,835 | 194 |

- The 8,000-particle jelly would need 1,882,233 exchange instructions per step with one brick; the 27,000-particle
  cubes would need about 224,000 bytes per partition. From 460 environments the jelly is streamed instead, and it
  is refused from 540.
- Compact bodies at two particles per cell reach about 27,000 particles: 29,791 particles on 21 x 21 x 21 are
  already streamed. The `--huge` jelly's smallest plan needs 706,216 bytes, so it streams.

Why not 44k to 170k (section 3.2): the step keeps whole, per slot, the moved state (20 words), the stencil (48)
and the window slots (8). The buckets all have the size of the fullest one plus 25 %, so a compact body leaves
about 40 % of the slots empty. Bytes bind first, then instructions. The next gains, in order: the stencil per
bucket inside both loops instead of whole (about 48 words per slot less), the move in field groups instead of
one padded stack, and gather and scatter schedules for the pairing.

Runs still needed:

- Simulator: `tests/mpm/core/test_mpm_rebucket.py` (the kernel against `reference.step` over four steps with
  particles crossing bricks; a particle beyond the band; ports and loops, and `sbuf_estimate <=
  rebucket_bytes`); the builder's `test_bricked_bytes_bound_what_the_rebucketed_kernel_build_counts` and
  `test_bricked_jelly_steps_on_the_simulator`; a simulator run of the 27,000-particle cube on 21 x 21 x 21.
- Chip: `store_rows` (an HBM DMA at an `nl.ds` row offset inside `nl.fori_loop`), the `wide_rank` lowering
  (integer-index slicing of a tile to `(128, rows)` for `nc_matmul`), the trn2 compile, time per step against
  the one-brick wide step, and the resident program (`mpm_resident`) with the moved inputs written back.

### 5.9 Step 12 as written: the streamed MPM path

Written and statically checked; no test has run. Nothing is confirmed on the simulator or a chip. The numbers
below come from the builder's own replay (`_stream_bytes`, `_stream_instructions`, `_stream_hbm_bytes`), evaluated
on the host; no kernel build backs them yet.

What it is: the wide step (section 5.5) with the particles left in HBM. The grid stays in SBUF for the whole step.
The particles pass through it a block of particle rows at a time, in two runtime loops (`nl.fori_loop`, block rows
by `nl.ds`): particle to grid into the node sums, then the grid update once, then grid to particle with the
results written back to HBM. So the particle count no longer enters the bytes per partition; only the grid, the
block and the number of tile sets do.

How the path is chosen (`build_mpm._device_path`, on the simulator and trainium, `MpmElastic` only):

1. to 3. as in section 5.5: today's step, the wide step with one brick, then the bricked path of section 5.8.
   Every scene that fitted today's step or the wide step keeps its path and numbers; a scene goes on to the
   streamed step only when no brick plan fits.
4. Otherwise the streamed step at P = 128 when `_stream_choice` finds a block: two sets of block tiles first, then
   one, and the most rows per block of `_STREAM_TRIES` (64 down to 1) whose replayed bytes (`_stream_bytes`) fit
   212,984 and whose program (`_stream_instructions`, the body once per tile set, once per leftover block and once
   for the tail) stays within 1,000,000 exchange instructions. The step itself is refused above
   `_STREAM_STEP_LIMIT` = 100,000,000 exchange instructions, counted with blocks of one row on one tile set: with
   one brick every particle row still meets every node row, about 48 instructions per pair. That limit is a
   placeholder until chip timing exists. The streamed step also needs `nenv` environments of its frame in the HBM
   of one NeuronCore: `_stream_hbm_bytes` (the step frame in the wide layout, read and written, about 1.2 kB per
   particle) against `_HBM_BYTES` = 12 GiB (est., 96 GiB per trn2 chip over 8 cores).
5. Otherwise the `SceneError` of section 5.5, item 5.

On the streamed path `numerics` adds `mpm_stream_rows` and `mpm_stream_buffers` next to `mpm_partitions` = 128,
and `build` checks that the Sim's model declares the same three.

Kernel (`mpm_stream_step.kernel`, reached through `mpm_step_entry.build` when the model streams):

- The same emitters as `mpm_wide_step.kernel` for every particle value, so the stencil and the integer and
  boolean outputs equal the wide step's.
- Particle ports are block tiles: each body loads the block rows it reads (`stream_load`, a `(128, 1, rows,
  ...)` HBM tensor sliced on its row axis) and stores what it writes once per block (`stream_store`).
- Grid to particle recomputes the stencil from the inputs instead of reading back the first loop's outputs, so no
  HBM tensor is read after it is written in the same launch.
- Double buffering: each body's tiles sit above a floor in one contiguous range; set B is that range moved up by
  its span. Each iteration of the runtime loop lowers the loads of both sets first, then the compute and stores
  of each, so the load of block j + 1 can overlap the work of block j under `nl.no_reorder`.
- A tail block (when the rows per block do not divide the particle rows) gets its own body with tail-sized tiles,
  lowered without a loop. Blocks the loop leaves over run on set 0.
- With several bricks (`mpm_brick_rows`) a block is one bucket and its window is copied in and out of scratch
  tiles with an offset counter per set, as the wide kernel's brick loop does; the node sums then add in the wide
  step's order exactly. The builder streams with one brick only: `mpm_stream_step.static.stream` refuses bricks
  with re-bucketing, and without it nothing keeps the bucket order between steps (section 5.5, why one brick).

Results: with one brick the node sums add one block after another, so they agree with the wide step and today's
step to float32 rounding. With one block, or with bricks, they equal the wide step bit for bit.
`mpm_stream_step.reference` is the NumPy model of the block order (the bucketed model of `mpm_spatial_step` with
the blocks as bricks).

Numbers (builder replay, P = 128, one brick, 7 planes; HBM est.):

| Scene | Block rows, sets | Bytes per partition | Exchange, program / step | HBM per environment | Environments |
|---|---|---:|---:|---:|---:|
| 27,000 particles, 4 x 4 x 4 | 64, 2 | 144,704 | 12,041 / 12,041 | 32,755,720 | 393 |
| `--huge` jelly, 97,336 particles, 40 x 40 x 58 | 8, 2 | 96,328 | 873,321 / 26,559,997 | 134,109,192 | 96 |
| 1,000,064 particles, 12 x 12 x 12 | 64, 2 | 145,276 | 90,689 / 5,316,449 | 1,208,500,232 | 10 |

- The bytes per partition do not grow with the particles: 27,000 and 1,000,064 particles on small grids need
  about the same. The grid is bounded about as on the wide path: up to 59 x 59 x 59 nodes for any particle count
  the exchange allows.
- The particles are bounded by the HBM estimate (about 1.2 kB per particle and environment) and by the step
  limit (about `48 * R * M` exchange instructions per step). Most particles in one environment (exact figures of
  `_most_stream_particles`; sections 1 to 3 round the HBM figure to about 10.7 million): 10,666,112 on 4 x 4 x 4
  and 10,665,856 on 12 x 12 x 12 (HBM), 2,708,352 on 23 x 23 x 23, 1,018,496 on 32 x 32 x 32, 419,584 on
  43 x 43 x 43 and 162,688 on 59 x 59 x 59 (the step limit).

Runs still needed:

- Simulator: `tests/mpm/core/test_mpm_stream_step.py`; the builder's
  `test_stream_bytes_are_what_the_streamed_kernel_build_counts` (`sbuf_estimate == _stream_bytes`) and
  `test_streamed_cube_steps_on_the_simulator` (27,000 particles against cpu).
- Chip: `nl.fori_loop` with HBM slices by `nl.ds` on a reshaped HBM tensor, explicit-address tiles moved by a set
  offset inside the loop, whether the loads really overlap the compute under `nl.no_reorder`, the trn2 compile of
  the program, time per step, and the HBM a core gives one launch (to replace the 12 GiB estimate).

### 5.10 Step 14 as written: the SPH data contract and reference model

Written with NumPy tests, not yet run. Step 16 (section 5.12) chooses this path for a scene the all-pairs step
cannot hold; every scene it can hold keeps today's all-pairs kernels, build keys and numbers.

Where it lives:

- A new internal unit `sph_sorted_step`, status `"reference"`:
  - `static`: the contract, `SortedDimensions` (sizes and the cell grid), the field names `SORTED_STATE`,
    `SORTED_CACHE`, `SORTED_INPUT`, `SORTED_OUTPUT`, `SORTED_PAIR_OUTPUTS`, `sorted_fields(model)` and
    `check_sorted_layout(model, specs, data)`; and the index arithmetic (cells, keys, the sort, cell ranges,
    boundary particles);
  - `reference`: the model (`build`, `rebuild_mask`, `density_terms`, `forces`, `evaluate`, `run`, `fold`).
- `sph_step_state` (status `"chip"`) is not touched: its all-pairs names ran on a chip, the sorted ones have not
  run anywhere, so they live in the unit whose status says so. (Step 14 first appended them to
  `sph_step_state`; the integration moved them.)
- `build_sph`: `_SORTED_SKIN` (0.5 spacings), `_sorted_dimensions` and `_sorted_bytes`; `build` calls them for
  the cell-sorted path (section 5.12).
- `sph_batch_state` is not edited. Its all-pairs cache is today's path. The sorted path's skin cache is
  `sph_sorted_step.reference.Cache` with `rebuild_mask`, the rule of `sph_step_state.rebuild_mask`.

The contract:

- Slots. The fluid particles keep today's slots; boundary sample `s` becomes boundary particle `nparticle + s`
  (`static.merge`). Boundary particles are binned and found like fluid ones, so the `n x b` pair list goes away.
- Active. Fluid: valid, finite position, finite positive mass. Boundary: valid, finite position and mass.
- Cells. `floor((pos - origin) * (1 / cell_size))` in the position dtype, clamped to the grid. In float32 two
  particles' cell coordinates can be off from their true difference by about `3 x 2^-23` times the coordinate,
  so the margin grows with the grid: `static.cell_rounding` bounds that rounding by `2^-21 x (largest axis + 1)`
  cells, `plan` widens the cell over the list radius `support + skin` by `max(1e-3, 2 x cell_rounding)` (1e-3 up
  to about 1,000 cells on an axis), and `reference.build` refuses a list radius above `static.list_radius_limit`.
  Then float32 rounding never puts a pair inside the radius more than one cell apart. (A first draft used a fixed
  1e-5; a 300-cell axis already dropped pairs with it.) The key is `(x * ny + y) * nz + z`; an inactive slot gets
  `ncell`.
- Sort. Stable by key: slots of one cell keep slot order (fluid before boundary), inactive slots go last.
  `order[i]` is the slot at sorted position `i`. `start[c]` is the first position of cell `c`; `start[ncell]`
  is the active count.
- Ranges. A particle's 27 cells are nine runs of three cells adjacent in key order. The runs come in ascending
  key order, so reading them in turn visits candidates in ascending sorted position.
- Lists. Each active fluid particle lists the other active slots within `support + skin`, in ascending sorted
  position, padded with -1 to the width `K`. `count` is the untruncated length. A longer list keeps its first
  `K` entries and sets the environment's `overflow`. Boundary particles and inactive slots list nothing.
  `K = 8 * ceil(1.5 * 4/3 pi r^3 / 8)` for `r = (support + skin) / spacing`: 56 at `r = 2`, 104 at `r = 2.5`.
- Cache. A list stays valid while no slot, fluid or boundary, has moved more than half the skin and the active
  set, support and skin are unchanged. A kept list keeps its order: the order is that of the last sort.
- Storage. Every per-slot field is stored in cell order, every integer as int32. Keys, positions and list slots
  stay below 2^24, so float32 holds them exactly (`SORTED_KEY_LIMIT`). HBM per environment (exact field count):
  `4 * (nslot * (47 + K) + ncell + 1 + 7 + 15 * nwall)` bytes, so 604 bytes per slot at `K = 104`. The optional
  pair outputs add `28 * K` bytes per slot (2,912 at `K = 104`).

Summation order, the contract the step 15 kernels follow:

- Density and boundary increment: the particle's own term first (density only), then the list in ascending sorted
  position, added left to right from zero (`reference.fold`).
- Each force sum: the list in ascending sorted position.
- Reaction and torque of a wall: per particle over its list, then over the particles in ascending sorted position.

What differs from today's reference, and how the tests pin it:

- Today adds a particle's density terms in ascending order of value and its pair forces in ascending slot of the
  other end. Each term is the same bits on both paths. Sorted by value, the new density terms give today's density
  bit for bit. From today's densities, the new pair terms folded in slot order give today's pressure, viscous and
  boundary forces bit for bit. The whole step agrees to 1e-10 (float64) and 2e-4 (float32) of each field's
  largest value.
- Overflow: today keeps the first `capacity` pairs of an environment; here each particle keeps its first `K`
  neighbours, so a truncated pair can act on one end only.
- Boundary pairs: today an input list; here every active boundary particle within `support` acts once. The two
  agree when the list holds every pair once, as `build_sph` writes it.
- A boundary pair with a total density that is not positive and finite: today raises; here it gives no force.

Tests (written, not run; NumPy only, no marker): `tests/sph/core/test_sph_sorted_step.py`, the contract (sizes,
fields, keys, sort, starts, ranges, lists against a brute-force search, the layout check and its refusals), the
step against `step_sph.reference._advance` with and without walls in float64 and float32, the two bit-for-bit
order tests, padding slots that change no bit, overflow that keeps each list's first `K` entries, list reuse within
half the skin, a non-finite particle, the optional pair outputs, and float32 pairs just inside the radius across
every cell boundary of a 300-cell axis (cells at most one apart, `build` finds each pair) and the wider cell `plan`
makes past about 1,000 cells. `tests/api/deformables/test_build_sph.py`:
`_sorted_dimensions` and `_sorted_bytes` of a 1,500-slot scene.

What steps 15 and 16 take from the runtime: the P mode of step 5 (per-slot fields `"wide"` at P = 128, one
environment per launch, no 128-row padding of an environment batch) and the placements the stage kernels declare
(`sorted_fields` leaves every `FieldSpec.tile` at `"env"`; `step_sph_sorted._wide_fields` takes the kernels'
tiles and fills). No runtime file changed.

### 5.11 Step 15 as written: the SPH stage kernels

Written with tests, not yet run. A new internal unit `sph_wide_step` (status `"reference"`): `static` (host
layout, scratch tables and the exact NumPy model of the block lists) and `kernel` (`build(dims, stage, viscosity,
sources)`, one `conv.Kernel` per stage). Every kernel spans P = 128 partitions per environment, G = 1, one
environment per launch.

Layout:

- Per-slot ports are `"wide"`: sorted position `i` in partition `i % 128`, row `i // 128`, so row `b` is target
  block `b` (128 consecutive sorted positions). The cell start table is `"wide"` over cells.
- Per-environment scalars and the wall fields are `"replicated"`. Integer and bool fields are int32 in HBM and
  float in SBUF, exact below 2^24.
- Fills: `valid`, `boundary`, `cache_active` 0; `wall`, `order`, `neighbor` -1. No stage relies on the padding of
  a field a kernel writes: the sort and ranges mask positions past `nslot` with `layout.wide_valid`, the list
  kernel by sorted position, density and forces read their particles from `slot_table`, whose padding rows are
  zero.
- Scratch values between the stages (`static.SCRATCH`): five `"compact"` tables (`slot_table`, `fluid_table`,
  `key_blocks`, `cache_blocks`, `blocks`) and the `"replicated"` flag `block_overflow`. They are never stored
  fields: on trainium they are private values of the resident plan, on the simulator host arrays passed from
  stage to stage.

The five stages (`STAGES`), each a runtime loop (`nl.fori_loop`) over rows, so the instruction stream does not
grow with the scene:

| Stage | Does | Writes |
|---|---|---|
| `sort` | cell keys, skin rule, radix sort | state and cache re-sorted, `slot_table`, `key_blocks`, `cache_blocks` |
| `ranges` | cell starts, candidate blocks | `start`, `blocks`, `block_overflow` |
| `lists` | the hit test of `reference.build` | `neighbor`, `count`, `overflow` |
| `density` | Poly6 terms over the list | density, pressures, `degree`, `fluid_table` |
| `forces` | pair forces, semi-implicit Euler | `pos`, `vel`, the forces, `bad_mass`, `reaction`, `torque` |

- Sort: the skin rule gives `rebuild`; a stable LSD radix sort, base 128, the slot digits before the key digits,
  so ties keep slot order.
- Lists: hits encoded `BIG - sorted position`, taken eight at a time with `max8`, so a list holds its first
  `neighbors` entries in ascending sorted position.
- Density and forces gather each list slot's row of `slot_table` (and `fluid_table`) by indirect DMA and fold
  the terms in the contract's order.

- Radix pass: a one-hot of each row's digits (Vector), digit totals and offsets by ones and triangular
  `nc_matmul` (exact below 2^24), ranks as offset plus the earlier slots of the digit, then indirect DMA writes of
  `(key, order, slot)` at the ranks into HBM scratch and a read back. With `rebuild` false the stored keys give
  the identity order and the lists stage recomputes the same lists from the unchanged cache, so no device branch
  is needed.
- Candidate blocks: a target block with keys `[kmin, kmax]` reads, for each of the nine column offsets `o`, the
  blocks covering keys `[kmin + o - 1, kmax + o + 1]`, each block once, in ascending order. `sources` (default
  `min(27, R)`, at most `MAX_SOURCES` = 128) bounds them per target block; a block that needs more keeps the first
  `sources` and sets `overflow`. `build_sph` sets `sources` from the initial state (section 5.12).
- Reaction and torque: per partition over the list, then over the partitions by one ones matmul per PSUM bank.

Numbers against the reference model (`sph_sorted_step.reference`):

- Exact: keys, `order`, `key`, `start`, `blocks`, `neighbor`, `count`, `overflow`, `rebuild`, `degree`,
  `bad_mass` and the reordered state.
- Same operations in the same order (equal where the Vector divide matches NumPy): density, pressures and every
  fold.
- To float32 rounding: `sqrt` (GpSimd), `h^6` as `(h2 h2) h2`, and reaction and torque (another summation order).
  A slot within rounding of exactly half the skin can decide `rebuild` the other way.

SBUF: only the sort keeps per-slot columns in SBUF, about 60 bytes per row of 128 slots, so about 2,500 rows
(about 300,000 slots) per environment fit (est.). The other stages hold one target block and its candidates; the
list stage holds `sources x 128` candidates per partition. `kernel.build` counts each stage's live bytes while it
traces the body (`sbuf_estimate`) and raises `CapacityError` above one partition; `build_sph` refuses on that
count. None of these counts has been taken yet: they need the NKI toolchain.

Not supported: `pair_outputs`, G > 1, P < 128, and a force per particle (the sort does not carry
`external_force`, section 5.12).

Tests (written, not run): `tests/sph/core/test_sph_wide_step.py`. NumPy: the column offsets, the radix passes,
the block lists against a brute force over the 27 cells of every slot, their overflow, the layout refusals
(`sources` up to 128), the tables. Simulator marker, on two environments of 180 shuffled fluid particles with a
floor and a moving wall (several target blocks, padding positions): the ports and fills, the sort against the
reference (rebuild and kept), the ranges (default and `sources=2`), the lists and their overflow, density and
forces with and without walls, the reaction sum split per PSUM bank (85 and 90 walls), and the five kernels
chained for two steps against `reference.run`.

Chip and simulator questions: indirect DMA writes with a per-partition `vector_offset` destination into HBM
scratch followed by reads of it in the same kernel (the section 5.2 gate), `nl.ds` row windows inside
`fori_loop`, `scalar_offset` windows of the compact tables as DMA destinations, the strided DMA patterns of
`key_blocks` and `cache_blocks`, `max8` over up to 16,384 columns, fp32 matmul counts up to 2^24, the Vector
divide and GpSimd `sqrt` against NumPy, and descriptor throughput of the per-neighbour gathers (`neighbors`
indirect DMAs per target block).

### 5.12 Step 16 as written: the SPH path by size

Written with tests, not yet run. The step chooses between today's all-pairs step and the cell-sorted step of
sections 5.10 and 5.11 (`sph_sorted_step`, `sph_wide_step`) per scene, and runs the chosen one on every device.

The path (`build_sph._path`):

- simulator and trainium: all-pairs while `_device_need` fits one partition and `_INSTRUCTION_LIMIT`, exactly as
  step 1 counts it; otherwise cell-sorted. Every scene that built before keeps the same `ns.sph.Config`, kernels
  and numbers.
- cpu: all-pairs while the all-pairs state needs at most `_HOST_PAIR_BYTES` (256 MiB) per environment
  (`_pair_state_bytes`, the exact count of every field of `ns.sph.state`); otherwise cell-sorted. About 2,800
  particles with no boundary samples. Every cpu scene of the examples and tests stays below it.
- coupled bodies (`couple=`): always all-pairs. The sph-rigid link moves and reads the boundary samples and
  boundary pairs of that step. A coupled scene too large for a device is refused as before, and the message
  now says that the cell-sorted step does not couple. `sph_rigid_step.prepare` refuses a `SortedConfig` with the
  same reason.

Bounds of the cell-sorted path, checked by `build` before any Sim exists:

- Exact keys: `SortedDimensions` refuses more than 2^24 cells or slots; `_sorted_config` turns it into a
  `SceneError`.
- One partition per stage (simulator and trainium): `_wide_need` builds the five stage kernels
  (`sph_wide_step.kernel.build`, which needs the NKI toolchain) and takes the largest `sbuf_estimate`; a stage
  above one partition raises `CapacityError` in its build, which `_check_sorted_fit` reports with the sizes. The
  instructions of a step are counted but not refused: the stages loop at run time (`nl.fori_loop`), so the count
  sets the time of a step, not whether the kernel fits. `_INSTRUCTION_LIMIT` stays the bound of the unrolled
  all-pairs kernel.
- HBM (simulator and trainium): `nenv x (_sorted_bytes + _wide_scratch_bytes) <= _HBM_BYTES` (12 GiB per
  NeuronCore, an estimate, as for the MPM and FEM wide paths). The message gives the bytes per environment and the
  most environments that fit.
- Candidate blocks (simulator and trainium, `_sorted_sources`): `SortedConfig.sources` stays None (the kernels'
  `min(27, R)`) while that holds twice the most candidate blocks a target block of the initial state needs
  (`sph_wide_step.static.sources_needed` on environment 0; the builder writes one state into every environment);
  otherwise twice that, at most `R` and 128, and the stage kernels are checked again at that width. A block that
  needs more during the run sets `overflow`.
- One external force per environment (simulator and trainium, `step_sph_sorted.check_device`). The sort stage
  moves the state to the new cell order but not `external_force`, which the force stage reads by sorted position.
  The store gives the boundary slots the first particle's force, so a force that is the same for every particle
  is the same at every position in any order. Gravity is, when every particle has one mass. A scene with
  particles of different mass is refused on these devices; cpu takes it. Lifting this needs the sort stage to
  carry `external_force` like the state fields (a step 15 change).

What a user sees:

- `ns.sph.SortedConfig` (`step_sph_sorted.Config`: `SortedDimensions` and the viscosity), `ns.sph.sorted_state`
  and `ns.sph.Options(config, state)`. `build_sph._build_sorted` fills them from the bodies; the body handles
  (`SliceView` on `pos` and `vel`) are those of the all-pairs path.
- `sim.solver("sph")` is a `SortedSolver`: today's names in slot order (`pos`, `vel`, `mass`, `material_params`,
  `valid`, `external_force`, the boundary samples, the inputs, the per-particle diagnostics), `overflow`,
  `rebuild`, `reaction`, `torque`, and the cache fields as stored. `write` replaces the whole batch and sorts it
  again on the host, keeping the last diagnostics.
- `Options` refuses terms, term state, non-default variants and the frame with a `SortedConfig`, naming them.

How it runs (`step_sph_sorted`):

- Storage: the `sorted_fields` of the contract under `sph_<name>`, per-slot fields in cell order. `store` sorts
  and lists a snapshot once on the host (`reference.build`), so the first step finds a valid cache; `load` and
  `view` put it back in slot order.
- `advance(config, device)` declares the step and registers its segment module; `Options.attach` calls it.
- cpu: `run`, the reference model `sph_sorted_step.reference.run` on the stored fields. The advance writes
  `external_force` back too: it is stored in cell order, so a new sort must move it.
- simulator: `build` returns a `conv.LocalPlan` that launches the five stage kernels in order, one environment per
  launch, spreading each input with the kernel's `Placement` and joining each written field back
  (`_run_stages`). The scratch tables pass from stage to stage on the host.
- trainium: one step extension for the whole step, not one per stage: the sort and the force stage both write
  `pos` and `vel`, and two extensions may not commit one field (`step_extension._validate`). Its module's
  `build_resident` returns `_plan(config, kernels)`, a `resident_plan.Plan` of the five stage kernels; the
  launcher builds it in the extension's field scope (`launcher._program`), which checks every port's shape,
  dtype and placement against the stored fields. The binding reads the contract fields read before any stage
  writes them and writes every contract field a stage writes, stored under `sph_<port>` (`stored_as`); the
  extension declares the contract fields with the kernels' tiles and fills (`_wide_fields`). The scratch tables
  are private values of the plan (`resident_plan.Tensor` with the kernel's placement, each stage's `auxiliary`
  ports), not stored fields. `sph_resident.sorted_program(config)` builds the same plan in a scope of its own.
  `prepare` stores the model's fields at P = 128 (`layout.with_partitions`), as `step_mpm.prepare` does.

Runtime needs, not changed here (`conv.py`, `layout.py` and `resident_plan.py` are out of this step):

- The stage kernels read the scalars and wall fields as `"replicated"`; `_wide_fields` stores them so. A model at
  P = 128 stores every other topic's `"env"` fields with one row per environment, unchanged.
- The trainium launcher runs the one extension's plan (`build_resident`, as `cable_resident` does). Whether the
  scratch tables as plan values at P = 128, and P = 128 for SPH beside other topics, work needs a chip run. A
  scratch table name that is also a field of the model's own table would need no `auxiliary` entry; none of
  the six names is one today.
- `sim.reset(env_ids=...)` of the cell-sorted fields on trainium: not checked; the stored cache of a reset
  environment must be that of its initial state, which `store` wrote.

Numbers (exact field counts of the contract, `_sorted_bytes` plus `_wide_scratch_bytes`, at the default list
width of 104 for a support of two spacings): about 604 bytes per slot of stored fields and about 88 of scratch
tables, so about 690 bytes per slot. The `large` example below, about 75,500 slots (590 rows of 128), needs about
52 MB per environment, so about 240 environments fit the 12 GiB estimate of one core, one launch each. One
environment holds up to about 300,000 slots by the sort stage's SBUF (est., section 5.11); the float32-exact keys
cap slots and cells at 2^24.

Examples and docs: `examples/sph/liquid_in_box.py --scene large` (60,000 particles, about 15,500 boundary
particles); `full` (432 particles) now runs on the simulator and trainium through the cell-sorted step.
`examples/coupling/liquid_and_ball.py` stays on cpu: it is coupled. `docs/topics/sph.md` ("Large scenes") and the
SPH item of `docs/known-limits.md`.

Tests (written, not run): `tests/api/deformables/test_build_sph.py`: the path rule on every device, the exact host
bound, the largest all-pairs scene and one particle more, the sorted state against the all-pairs state of the same
scene, the HBM, partition, key and force refusals, the coupled refusal message, a cpu run of the cell-sorted step,
the `sources` rule (the default while it holds twice the initial need, then twice the need, capped), and
(simulator marker) a 512-particle liquid with 2,880 boundary particles, simulator against cpu.
`tests/sph/core/test_step_sph_sorted.py`: the store against the contract, the user view, the cpu step against
`reference.run` bit for bit over three steps, a per-particle force that keeps to its particle through a new sort,
the advance of each device and its registered module, the force check, the `Options` refusals, the link refusal,
the list radius limit of a grid of more than 1,000 cells on an axis (`check_state` and the default support),
`Config.sources` and (simulator marker) the resident program and the one trainium advance, declared on a model, and
the stage kernels built at the Config's `sources`.

## 6. What to say in the first release if the work is not done

Say what fits, give numbers that are true, and point large scenes at the reference device. Do not promise a
date or a scene size for later releases.

Text for the size item of [Known limits](../known-limits.md), the MPM, SPH and FEM topic pages and the
changelog:

```text
On the simulator and trainium the MPM (MpmElastic), SPH and elastic FEM steps keep one environment in one SBUF
partition of 212,984 bytes when it fits. A NeuronCore runs up to 128 such environments in one launch, so these
devices suit many small scenes. SPH: at most 32 SPH particles with no boundary samples (31 on trainium, about a
dozen with a small container). A larger SPH liquid without couple= takes the cell-sorted step, one environment
over the 128 partitions of a launch, with its particles in device memory: up to about 300,000 fluid and boundary
particles per environment (an estimate), with the default step only and one external force per environment. MPM:
a scene that fits one partition (a few hundred particles on a small grid, at most 434 on the smallest grid) runs
that way; a larger one is spread over the 128 partitions of a NeuronCore, one environment per launch, up to
25,600 particles on a small grid or grids of up to 59 x 59 x 59 nodes for a few hundred particles. Beyond that
its grid is cut into bricks when a plan fits (about 27,000 particles on a 20 x 20 x 20 grid), or its particles
stay in HBM and stream through the grid: up to about ten million particles on a small grid (est.), fewer on a
larger one. FEM: the elastic step keeps one environment in one partition up to about 380 tetrahedra on the
simulator or 550 on trainium; a larger elastic mesh runs one environment over the 128 partitions of a launch, up
to 73,216 tetrahedra, one launch per environment (with attach= on the simulator only), and a still larger one
without attach= streams its fields from device memory, limited by that memory (about 1 KB per tetrahedron for
one environment). scene.build counts the bytes each step kernel holds and refuses a larger scene with a
SceneError that gives the sizes and the bytes they need. A single small environment costs as much as 128, so add
environments rather than leave lanes empty. Larger scenes run on the reference device (device="cpu"), which has
no size limit.
```

- Steps 1 to 4 are written, so the sentence about a scene just under the check is gone and the numbers are
  those of section 1.6. The known-limits item and the topic pages carry them.
- Steps 7 to 9 are written, so FEM has the wide path (section 5.4), and step 13 the streamed path (section
  5.6). The known-limits item, the FEM topic page and the changelog say so; the text above is the one to use if
  no run confirms them before the release, with the FEM sentence cut back to its first half.
- Steps 10 and 11 are written, so the MPM sentence gives the spread path and the numbers of section 5.5. The
  MPM known-limits item and topic page carry them.
- Step 12 is written, so the MPM sentence also gives the bricked and streamed paths (sections 5.8 and 5.9). If no
  run confirms them before the release, cut the sentence that starts "Beyond that".
- Steps 14 to 16 are written, so the SPH sentences give the cell-sorted step (sections 5.10 to 5.12). The SPH
  known-limits item, the SPH topic page and the changelog say so; if no run confirms it before the release, cut
  the SPH part back to its first sentence and say that larger liquids run on cpu.
- "At most 89 SPH particles" is gone from `docs/known-limits.md`, `docs/topics/sph.md` and the `build_sph`
  docstring, and "at least 340 bytes per tetrahedron" from the FEM topic page.
