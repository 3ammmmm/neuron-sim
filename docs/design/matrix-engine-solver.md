# Matrix engine for the Newton solver: design note

Status: steps 1 and 2 are built behind two settings that are off by default. Nothing has been run.

- Sections 1–6 are the analysis and the plan.
- Section 7 says what was built, section 8 what it is expected to do, section 9 what the chip run must
  measure.

How to read the numbers:

- **(measured)** comes from chip measurements of an earlier build of the same kernels, or from build-time
  instruction counts recorded in the code and its tests.
- **(est.)** is an estimate from reading the emitters. Nothing was run to produce it.
- "Per partition" means per SBUF partition, that is per environment when one environment sits on each partition.

Short answer:

- On the humanoid, the dense algebra that fits a matrix engine (`J·v`, `Jᵀ·f`, `JᵀDJ`) is a small part of the
  solver's instruction stream: about 160 of about 3,100 Vector instructions per Newton iteration (est.).
- The single largest dense cost is the inertia product `M·v`. Today it is a sparse loop of 891 one-element
  Vector instructions, about 28% of every iteration (est.). It needs a dense layout, not the matrix engine.
- Moving the Hessian `JᵀDJ` to the matrix engine is worth about 1.0–1.2x on the solver iterations for the
  humanoid (est.). That is below the 1.3x bar in the plan (section 6).
- The dense inertia product is worth about 1.2–1.4x on the solver iterations (est.).
- Both together: about 1.2–1.6x on the solver iterations, 1.1–1.25x on a training-mode step and 1.2–1.5x in
  validation mode (est.). A 3–10x gain on the solver is not supported by these op counts.

## 1. Why

Chip measurements of the fused step, humanoid, 128 environments per launch, one environment per partition,
8 Newton iterations, tolerance 0 (measured):

| Engine | Instructions per launch | Share |
|---|---:|---:|
| Vector | 40,073 | 96.4% |
| Scalar | 1,185 | 2.9% |
| GpSimd | 286 | 0.7% |
| DMA | 117 | 0.3% |
| Tensor (matrix engine) | 24 | 0.06% |

- One launch takes about 16.8 ms. That is about 420 ns per Vector instruction on average.
- Validation mode (up to 100 iterations, tolerance 1e-8) issues 334,540 Vector instructions in about 99 ms.
- Fitting the two modes: one Newton iteration costs about 3.2K Vector instructions and about 0.9 ms. The rest
  of the step costs about 14K instructions and about 10 ms.
- So the solver iterations are about 40% of training-mode time and about 90% of validation-mode time.

What this means:

- The matrix engine holds most of the chip's arithmetic and does almost nothing.
- The Vector instructions are small. Environments sit on the 128 partitions, so each instruction covers one
  environment's few elements per partition: a 27-element vector, a 74-row column, a 1x1 scalar.
- Time is spent on per-instruction overhead and on waiting for the previous instruction, not on arithmetic.
- So the useful question is "which instructions go away", not "which multiplications move".
  A change that moves arithmetic but keeps the instruction count gains little.

## 2. The dense parts of the solver

### 2.1 Sizes for the humanoid

Model: `neuron_sim/assets/models/humanoid/humanoid.xml`.

- `nv = 27`: one free joint (6 dofs) and 21 hinge joints.
- `nefc_max = 74` (est. from reading `neuron_sim/runtime/layout_constraint.py`, `_build`):
  - 0 equality rows and 0 friction-loss rows (no equalities, no `frictionloss`).
  - 42 limit rows: all 21 hinges are limited, and `_build` reserves 2 rows per limited non-ball joint.
  - 32 contact rows: the 4 explicit foot–floor pairs are capsule–plane, 2 contact slots each
    (`_WIDTH` in `neuron_sim/runtime/layout_contact.py`), so 8 slots. With condim 3 and the default
    pyramidal cone each slot has `2·(3−1) = 4` rows.
  - The body geoms have `contype=0`, so there are no other pairs.
  - The same 74 is recorded in the docstring of `neuron_sim/solver/core/matvec_te.py` (measured).
- Inertia `M` in compressed rows: 243 entries, 27 diagonal and 216 off-diagonal (measured, and it matches
  the kinematic tree). Copying it into a dense lower triangle takes 39 runs of contiguous columns (est.).
- Tile shapes today (`neuron_sim/runtime/conv.py`, `Context.temp`): every tile is `(128, G, rows, width)` in
  SBUF. `J` is `(128, G, 74, 27)`, 7,992 B per partition per `G`.
- Solver working set from `layout_constraint.sbuf_bytes`: `G · (4·R·nv + 88·R + 16·nv² + 40·nv)` =
  27,248 B per partition at `G = 1`.
- Usable SBUF per partition on trn2 (NeuronCore-v3) is 212,984 B (`nki/language/_tile_size.py`, lines
  114–117), which is `conv.CAPACITY`.

For comparison, boxstack (`neuron_sim/assets/models/boxstack/boxstack.xml`): 4 free bodies, `nv = 24`,
`nefc_max = 256` (measured, recorded in the same docstring). Its inertia is block diagonal.

### 2.2 What each dense part costs today

Counts are per environment, `G = 1`, pyramidal cones, from the emitters.
"Elements" is the number of elements each partition streams through the Vector engine.

| Part | Emitter | Op shape today | Vector instr. per call | Elements per call | Calls per iteration | Calls per solve outside the iterations |
|---|---|---|---:|---:|---:|---:|
| `J·v` | `primitives/matvec.py` `emit_jv` | one `mv_rows` multiply of `(74, 27)` by the broadcast vector, one `sum_cols` | 2 | ~4,000 | 1 (line search, `J·search`) | 3 |
| `Jᵀ·f` | `emit_jtf` (strided `Jᵀ` view) | one `mv_cols` multiply of `(27, 74)`, one `sum_cols` | 2 | ~4,000 | 1 (constraint update) | 3 |
| weighted `Jᵀ·f` | `emit_weighted_jtf` | `mul`, `select`, then `Jᵀ·f` | 5 | ~4,200 | 0 | 0 |
| `Jᵀ` copy | `emit_transpose` | one strided copy `(74, 27)` to `(27, 74)` | 1 | 1,998 | 0 | 0 |
| `M·v` | `emit_mp`, which is `primitives/vector_math/kernel.py` `emit_mul_m` | 27 diagonal `mul`, then `mul` + `add` twice per off-diagonal entry, all on `(1, 1)` tiles | 891 | 891 | 1 (line search, `M·search`) | 2 |
| `JᵀDJ + M` | `solver/newton/solve_newton_iter.py` `emit_hessian` | `fill`; 39 copies of `M` runs; weight `select`; then per column `i`: `mul (74,1)`, `mv_cols (27−i, 74)`, `sum_cols`, `add` | ~150 (est.) | ~58,600 (est.) | 1 | 1 |
| Cholesky factor and solve | `primitives/chol/kernel.py` `emit_factor`, `emit_solve` | per column: pivot guard, inverse square root, column scale, `tail × tail` rank-one update | 749, plus 81 Scalar and 27 GpSimd | ~14,600 (est.) | 1 | 1 |
| Line search, other work | `solver/linesearch/solver_linesearch/kernel.py` | `(74, 1)` row work and `(1, 1)` scalar logic per probe | ~413, plus ~428 per probe beyond 2 | small | 1 | 0 |
| Constraint update | `solver/core/solver_common/kernel.py` `emit_update_constraint` | row-wise selects and products; includes one `Jᵀ·f` | 23 | small | 1 | 3 |

Sources for the counts:

- `emit_jv`, `emit_jtf`, `emit_mul_m`: read from the code. `_product` issues one product and one reduction per
  block, and the block covers all rows for the humanoid.
- `emit_mul_m`: `27 + 4 · 216 = 891`.
- Cholesky: `tests/primitives/test_chol.py` asserts `Vector = 28·n − 7`, `Scalar = 3·n`, `GpSimd = n`, which is
  749 / 81 / 27 at `n = 27`.
- Line search: build counts of an earlier build of the same kernel were 1,306 Vector instructions with a
  2-probe budget and 1,734 with 3 (measured). Both include the 891 of `M·v` and the 2 of `J·v`.
- Constraint update: 23 Vector instructions for the humanoid with pyramidal cones (measured build count).
- With `ls_iterations = 4`, one iteration is about 3,130 Vector instructions (est.). This agrees with the
  3.2K fitted from the chip runs.

Where the calls outside the iterations come from (`solver/newton/solve_newton/kernel.py`):

- `_initialize` runs `emit_init_context` twice (start point and warm start). Each one does `J·v`, `M·v` and a
  constraint update with its `Jᵀ·f`. Then one Hessian, one factor and one solve.
- `_finish` does one more `J·v` and one more constraint update.

`J`, `D` and `M` are fixed inputs during a solve (`_FIXED` in `solve_newton_iter.py`). Only the active set, the
cone curvature and the vectors change from one iteration to the next.

### 2.3 Which parts are worth moving

Ranked by (Vector instructions removed per iteration) / (layout cost added):

| Rank | Change | Vector instructions removed per iteration (est.) | Layout cost added (est.) | Verdict |
|---:|---|---:|---|---|
| 1 | `M·v` from the sparse loop to a dense full tile of `M`: one row product and one row sum, like `J·v` (2 instructions) | ~889 per iteration, plus ~1,778 per solve | two `(27, 27)` tiles per environment, full `M` and lower `L` (5,832 B per partition per `G`), built once per solve with 119 instructions (`2 + 3·39`) | Do first. It is also the dense form of `M` that any matrix-engine path needs |
| 2 | Hessian's `M` part: 39 copies per iteration become one copy of `L` | ~39 | none beyond rank 1 | Comes with rank 1 |
| 3 | `JᵀDJ` on the matrix engine (layout option (a), section 3) | ~95, and ~49,500 elements | 27 transposes per solve per `G`; 28 transposes and 128 matmuls per 128 environments per iteration; ~41 KB SBUF per partition; up to 7 PSUM banks | Build behind a setting; stop rule in section 6 |
| 4 | `J·v`, `Jᵀ·f` on the matrix engine | 0. Each is 2 Vector instructions today, and a matrix form adds instructions | per-environment matmuls, or block packing with DMA regrouping | Do not build |
| 5 | Cholesky factor and solve | 0 | — | Stays on Vector. It is a serial chain of small steps on one 27x27 matrix per environment; it has no matmul shape at this size |
| 6 | Line search row work, constraint update | 0 | — | Elementwise work. Stays on Vector |

Rank 1 is not a matrix-engine change. It is in this note because it is the largest dense cost, because it is
the data layout the matrix path needs, and because without it the matrix path cannot show a clear gain.

## 3. Data layout

### 3.1 Why today's layout does not fit a matmul

- An environment sits on one partition. Its `J` is in that partition's free memory: `J[e, r, d]` lives at
  partition `e // G`, lane `e % G`, free offset `(r, d)`.
- The matrix engine contracts over the partition axis.
- A matmul on today's tiles would therefore sum over environments. That is the wrong axis: every product in
  the solver (`J·v`, `JᵀDJ`, `M·v`) is a separate small product per environment.
- So some data has to move between the partition axis and the free axis first.

### 3.2 Matrix engine limits (installed `nki` 0.8.0, trn2 = NeuronCore-v3)

trn2 maps to NeuronCore-v3 (`nki/compiler/target.py`, line 17).

| Limit | Value | Where |
|---|---|---|
| Contraction (partition) size of both operands | ≤ 128 | `nki/language/_tile_size.py` line 18 (`pmax`); `nki/isa/_validation.py` line 1832 |
| Free size of the stationary operand (becomes the output's partitions) | ≤ 128 | `_tile_size.py` line 35 (`gemm_stationary_fmax`); `_validation.py` line 1837 |
| Free size of the moving operand (output free size) | ≤ 512 fp32 on NeuronCore-v3 | `_tile_size.py` line 38; `nki/isa/_matmul.py` lines 171–174; `_validation.py` line 1802 |
| Operands and output memory | operands from SBUF, output to PSUM | `_matmul.py` lines 130–132 |
| Output type | fp32 on NeuronCore-v3; accumulation inside the engine is fp32 | `_matmul.py` lines 146–148 |
| Input types | fp8, bf16, fp16, tf32, fp32; fp32 must pair with fp32 or tf32 | `_matmul.py` lines 136–140 |
| Rank | at most 3 free dimensions | `_matmul.py` lines 176–177 |
| Stationary access pattern | fully static strides and counts; no runtime offset | `_matmul.py` lines 273–280 |
| Instructions per call | each `nc_matmul` lowers to two ISA instructions: load stationary, then multiply | `_matmul.py` lines 183–185 |
| Tiling | 32/64/128 row and column tiles can run several small matmuls in parallel | `_matmul.py` lines 66–96 |
| PSUM size | 16 KiB per partition, 8 banks of 2 KiB (512 fp32) each | `_tile_size.py` lines 29–32, 121, 127 |
| PSUM banks usable | 8, or 7 when DMA transposes are lowered to the matrix engine | `_tile_size.py` lines 50–61 |
| `nc_transpose` on the matrix engine | input up to `[128, 128]` from SBUF, output to PSUM, output rank 2; bit-accurate from NeuronCore-v3 on | `nki/isa/_transpose.py` lines 56, 60, 77, 81 |
| `nc_transpose` on Vector | up to `[32, 32]` | `_transpose.py` line 77 |
| Partition start of a small tile | a tile of ≤ 32 partitions starts at 0, 32, 64 or 96 | `_validation.py` line 296 |
| fp32 rate | **unknown.** The package does not state it. It only says a 0/1 hint "could lead to 2x better performance" for fp32 operands (`_matmul.py` lines 239–244), so fp32 likely runs below peak | — |
| Fixed cost per matmul or transpose | **unknown.** Not in the package | — |
| Whether fp32 products are computed at full single precision | **unknown.** Only the fp32 accumulation is stated | — |

The existing matrix-engine code is the model for the pattern:

- `contact/narrowphase/narrowphase_plane_sphere/kernel.py` (`ps_project`) and
  `contact/hfield/narrowphase_hfield_sphere/kernel.py` (`height_row`): for each lane `g`,
  `nc_transpose` a strided `(128, k)` slice into PSUM, copy it to SBUF, then `nc_matmul` it against a
  shared constant matrix, and copy the `(128, width)` result back. The instruction tally is
  `Tensor += 2·G` per call (`height_row` adds one more matmul per extra 512 columns of the row).
- `render/core/raster/kernel.py` (`outer`): a one-partition stationary against a per-lane moving row.
- All three apply one matrix that is the same for every environment. The solver has no such matrix
  (section 3.5).

### 3.3 Option (a): per-environment matmul, constraint rows on partitions

This is the recommended layout for `JᵀDJ`.

Once per solve (J does not change inside a solve):

- For each lane `g` and dof `d`: `nc_transpose` the strided slice `J[:, g, :, d]` of shape `(128, 74)` into
  PSUM as `(74, 128)`. Four results fit one PSUM bank.
- Copy each bank to an SBUF tile `JT` of shape `(74, G, 128, 27)`: rows on partitions, then lane,
  environment and dof in the free dimension.
- Cost per lane: 27 transposes and about 7 PSUM-to-SBUF copies.

Every iteration, for each lane:

- Weight `w = select(active, efc_D, 0)` in today's layout `(128, G, 74, 1)` (2 Vector instructions, as today).
- `nc_transpose` `w` to `(74, 128)`, copy it out (1 transpose, 1 copy).
- `W = JT · w`, broadcast over the dof axis: 1 Vector instruction on 74 partitions × 3,456 elements.
- One matmul per environment `e`:

  ```python
  nisa.nc_matmul(dst=h_bank[0:27, k*27:(k+1)*27],      # H_e = J_eᵀ W_e, (27, 27) in PSUM
                 stationary=JT[0:74, g, e, :],           # (74, 27): K = 74, M = 27
                 moving=W[0:74, g, e, :])                 # (74, 27): N = 27
  ```

  Limits: `K = 74 ≤ 128`, `M = 27 ≤ 128`, `N = 27 ≤ 512`. 18 environments fit one bank (`18 · 27 = 486`
  fp32). Use rows 0–73 and 27 columns of the 128x128 array, so about 12% of the array per call.
- Run the 128 matmuls in two halves of 64 environments (4 banks each), and copy each half to an SBUF tile
  `HS` of shape `(27, 128, 27)` (dof `i` on partitions).
- Back to today's layout: for each column `j`, `nc_transpose` `HS[0:27, :, j]` (`(27, 128)`) to `(128, 27)`.
  18 results fit one bank, so 2 banks and 2 copies into the `(128, G, 27, 27)` matrix tile. The product is
  symmetric, so writing `[j][i]` as `[i][j]` is the same matrix.
- Add the dense lower `L` of `M` (from rank 1) and zero the upper triangle with one multiply by a constant
  lower mask. This keeps the contract of `emit_hessian` ("lower triangle with zero upper entries").

Totals per 128 environments per iteration (est.):

| | Today | Option (a) |
|---|---:|---:|
| Vector instructions | ~150 | ~16 |
| Vector elements per partition | ~58,600 | ~9,100 |
| Matrix-engine calls | 0 | 156 (1 + 128 + 27), about 312 ISA instructions |
| DMA | 0 | 0 |
| Extra SBUF per partition | 0 | `JT` 13.8 KB·G, `W` 13.8 KB, `HS` 13.8 KB |
| PSUM | 0 | up to about 7 banks at a time |

Notes:

- No DMA is needed. All movement between axes goes through matrix-engine transposes, which are exact on
  NeuronCore-v3.
- The `JT`, `W` and `HS` tiles use 74 or 27 partitions, but the tile model of `conv.Context` reserves the
  same bytes on all 128 partitions. The SBUF numbers above count that.
- Elliptic cones mix the rows of one contact inside the weight (`_add_cones`). In the `JT` layout those rows
  are on different partitions, which Vector cannot mix. The matrix path as built keeps the Vector Hessian
  when the model has elliptic cones. A later step can form `W` in today's layout with the existing cone code
  and transpose it per dof (27 more transposes per iteration).
- For `nefc_max > 128` (boxstack has 256) the contraction is split in 128-row blocks that accumulate into the
  same PSUM tile (`accumulate=True` after the first), so 2 matmuls per environment.

### 3.4 Option (b): block packing of `floor(128 / nv)` environments

- `floor(128 / 27) = 4` environments per matmul.
- For `J·v` (contraction over dofs): stack 4 environments' `J` on `4 · 27 = 108` partitions and use a
  block-diagonal `v` as the stationary. This is what `neuron_sim/solver/core/matvec_te.py` already does as an
  experiment. Its own simulator trace (measured, 128 environments): 32 matmuls, 33 Vector, 32 GpSimd and
  963 DMA instructions per batch, against 2 Vector and 3 DMA for today's `J·v`. Its docstring advises
  against a chip benchmark. `J·v` is only 2 Vector instructions today, so this is not worth it.
- For `JᵀDJ` the contraction is over rows. 74 rows do not leave room for a second environment on the
  partitions, so the packing goes on the free sizes instead:
  - pad each environment's dofs to 32 so blocks start on allowed partitions (0, 32, 64, 96);
  - stationary `JT` for 4 environments `(74, 128)`, moving `W` for the same 4 `(74, 128)`;
  - output `(128, 128)` in PSUM, of which only the 4 diagonal 32x32 blocks are wanted (25% useful).
- Gains: 32 matmuls per 128 environments instead of 128, so a quarter of the per-call fixed cost.
- Costs: 4x more array columns streamed per call; padding grows `JT` and `W` by 32/27; the way back to
  today's layout needs one transpose per 32-partition quadrant or a DMA regrouping.
- Use only if step 0 or step 2 (section 6) shows that the fixed cost per matmul dominates.

### 3.5 Option (c): `G` environments in the free dimension of the moving operand

- This works when one stationary operand is shared by the environments in the moving free dimension, as in
  the narrowphase pattern above.
- In the solver, `J`, `D`, `M` and the Hessian are all per environment. No stationary operand is shared, so
  option (c) does not apply to `J·v`, `Jᵀ·f`, `JᵀDJ` or `M·v`.
- The only shared data are model constants, for example the limit rows of `J` (loaded from model constants in
  `constraint/core/constraint_assemble/kernel.py`, `limit_joint`). Their structure is better used on Vector:
  each limit row has one nonzero, so its Hessian part is a diagonal add.
- What `G` (the `envs_per_partition` setting) does to option (a):
  - matmuls grow to `128 · G` per iteration (one per environment);
  - `JT` grows with `G`; `W` and `HS` stay one 128-environment chunk if lanes are processed one at a time;
  - PSUM use per chunk does not change.

### 3.6 Choice

- Option (a) for the Hessian, `G = 1` first.
- Option (b) only as a fallback for the Hessian, and only if measurements ask for it.
- Option (c) has no use in the solver.
- `J·v` and `Jᵀ·f` stay on Vector.

## 4. Expected gain

### 4.1 Instruction counts per Newton iteration

Humanoid, `G = 1`, pyramidal cones, `ls_iterations = 4`. All rows are estimates (est.) built from section 2.2.

| Part | Vector today | After step 1 (dense `M`) | After step 2 (matrix Hessian) | Matrix-engine calls after step 2 |
|---|---:|---:|---:|---:|
| `M·v` in the line search | 891 | 2 | 2 | 0 |
| `J·v` in the line search | 2 | 2 | 2 | 0 |
| Rest of the line search | ~1,270 | ~1,270 | ~1,270 | 0 |
| Constraint update with `Jᵀ·f` | 23 | 23 | 23 | 0 |
| Hessian | ~150 | ~111 | ~16 | 156 |
| Cholesky factor and solve | 749 | 749 | 749 | 0 |
| Gradient, commits, flags | ~50 | ~50 | ~50 | 0 |
| **Total** | **~3,135** | **~2,207** | **~2,112** | **156** |

Per training-mode launch (8 iterations plus the prologue): step 1 removes about 9,120 of the 40,073 Vector
instructions (about 23%) (est.). Step 2 removes about 800 more and adds about 1,430 matrix-engine calls
(est.). Section 8.3 shows the arithmetic.

Boxstack, for contrast (est.): `M·v` is only 264 instructions (block-diagonal inertia), but the Hessian streams
about 160,000 elements per iteration (256 rows). There the matrix Hessian matters more than the dense `M·v`.

### 4.2 A simple time model

Vector time ≈ (instructions × `c_fixed`) + (elements × `c_elem`).

- `c_fixed`, the fixed cost of one small Vector instruction: about 160 ns (est.). From the earlier line-search
  build: one more probe added 428 instructions and about 68 µs per launch (measured). The whole-iteration
  average of about 280 ns per instruction is an upper bound.
- `c_elem`, the cost per element per partition: **unknown.** A range of 0.5–2 ns is assumed here. Step 0 in
  section 6 measures it.
- Matrix-engine time per call: **unknown.** A range of 0.1–0.4 µs per call is assumed.

### 4.3 Gain ranges (est.)

Starting from about 0.9 ms per iteration (measured fit):

| Step | Saved per iteration | Added per iteration | Gain on the solver iterations |
|---|---|---|---|
| 1. Dense `M` | ~928 instructions: 0.15–0.26 ms | ~2,200 elements: < 5 µs | about 1.2–1.4x |
| 2. Matrix Hessian | ~95 instructions and ~49,500 elements: 0.04–0.13 ms | 156 matrix-engine calls: 0.02–0.06 ms if they do not overlap Vector work | about 1.0–1.2x on top of step 1 |
| Both | | | about 1.2–1.6x |

On a whole step:

- Training mode (iterations about 40% of the time, plus the prologue's two `M·v`): about 1.1–1.25x.
- Validation mode (iterations about 90%): about 1.2–1.5x. This multiplies with the gain from fewer iterations
  under the `convergence_exit` setting.

What would make the gain smaller:

- `c_elem` at the low end. Then the Hessian's element savings are worth little and step 2 is close to 1.0x.
- A high fixed cost per matmul. Every environment has its own stationary, so every call reloads it.
- fp32 on the matrix engine running at a low rate, or in several passes.
- No overlap between the engines. The Cholesky needs the Hessian at once, so the matrix-engine time may add
  to the Vector time instead of hiding behind it.
- The compiler already hiding part of the small instructions' latency. Then removing them saves less than
  their average cost.
- `G > 1`. Each instruction then covers `G` environments, so a removed instruction saves less per environment.

What would make it larger:

- Contact-rich scenes (larger `nefc_max`): the Hessian's element count grows with `nefc_max · nv²`.
- Elliptic cones, once the cone weighting is folded into the matrix path (it adds about 11 Vector instructions
  per column today).
- A high `c_elem`, especially at `G > 1`, where the Vector element count grows with `G`.

## 5. Exactness and risks

Exactness:

- Today every speed setting is bit-identical to the default path. This one is not.
  - The matrix engine adds the 74 row products in its own fp32 order. The Vector path adds them with a
    `sum_cols` reduction along the free axis.
  - The dense `M·v` adds in a different order from the sparse loop.
- Results therefore move from bit-identical to "within the reference tolerances".
- The matrix-engine transposes are exact on NeuronCore-v3 (`nki/isa/_transpose.py`, line 56). Only the
  accumulation changes values.
- Whether fp32 products on the matrix engine are full single precision is unknown (section 3.2). The tests
  must check it.
- Tolerances that apply: `tests/assets/tolerances.json`, segments `solve_newton@training` and
  `solve_newton@validation`, level `kernel`. The metric is `|got − want| / (|want| + floor)` against a float64
  reference (the oracle's `metrics.py` under `tests/support/`). Examples:

  | Field | training, kernel | validation, kernel |
  |---|---:|---:|
  | `qacc` (floor 2.74) | 2.03e-3 | 8.01e-3 |
  | `efc_force` (floor 8.29) | 1.65e-3 | 2.09e-3 |
  | `Jaref` (floor 8.78) | 6.82e-5 | 6.82e-5 |

  The table has no chip entry for `solve_newton`, so the chip is judged at the kernel level
  (`metrics.py`, lines 172–174). The matrix path must pass these values unchanged. No tolerance is widened.
- A tighter check, matrix path against Vector path on the same inputs:
  `|ΔH| ≤ (n + 1) · u · (|J|ᵀ |w| |J|)` element by element, with `n = nefc_max` and `u = 2⁻²⁴`.
  This is the standard bound for an fp32 dot product. If the matrix engine computes fp32 at reduced
  precision, this check fails first.
- With a fixed number of iterations and tolerance 0 the solve is not converged. A small change in the
  Hessian then changes the path and the final `qacc`, within the tolerances above.
- Near a tolerance, `solver_niter` may differ by one, and the `SOLVER_NOT_SPD` flag may differ for a pivot
  that is almost zero. Tests report both and accept them only within the tolerances.
- Inside the matrix path the per-environment product does not depend on `G`. Results should be bit-identical
  across `G` values on that path. The tests check this.

Risks:

- **SBUF against `G`.** The fused step needs about 41,616 B per partition per environment (measured). The
  matrix path adds `JT` (13,824 B · G) plus `W` and `HS` (13,824 B each). Against 212,984 B:

  | `G` | Without matrix path | With `JT` kept for the solve | With `JT` rebuilt each iteration |
  |---:|---:|---:|---:|
  | 1 | 41.6 KB | 83 KB | 83 KB |
  | 2 | 83 KB | 138 KB | 125 KB |
  | 3 | 125 KB | 194 KB | 166 KB |
  | 4 | 166 KB | 249 KB, does not fit | 208 KB, at the limit |
  | 5 | 208 KB | does not fit | does not fit |

  So the matrix path lowers the largest `G` from 5 to 3 (est.). As built, `W` and `HS` grow with `G` too, so
  the bound is 2 (est., section 8.4). Rebuilding `JT` each iteration costs 27 transposes and about 7 copies
  per chunk per iteration. The `envs_per_partition` capacity check must count these tiles.
- **PSUM.** `conv.Context` budgets SBUF only. PSUM needs its own check: at most 16 KiB per partition, and at
  most 7 banks in use if DMA transposes are lowered to the matrix engine.
- **Compile time and program size.** The stationary operand must have static addresses, so the loop over
  environments cannot be a device loop. Each Hessian unrolls `128 · G` matmuls. Training mode unrolls up
  to 8 iterations, so about 1,150 · G more matmuls per program. The first step already takes
  about 65 s to compile and load (measured). Validation mode rolls the iteration loop, so its body counts once.
- **Transposes eating the gain.** 28 transposes and about 11 PSUM copies per iteration per 128 environments.
  Keeping `JT` for the whole solve is what keeps this small.
- **Engine ordering.** The Cholesky needs the Hessian right away. Little matrix-engine work can overlap with
  Vector work inside one iteration.
- **Coverage.** Elliptic cones, island solves and the CG solver keep the Vector Hessian in the matrix path
  as built. The dense `M·v` of step 1 could also help CG, which shares the line search; as built, both
  settings act on Newton without islands only.
- **Padded inertia.** When `factor_mass` is present (`_pad_hessian` in `solve_newton/kernel.py`), the Hessian
  uses the padded inertia and `M·v` the plain one. As built, step 1 always makes two dense tiles: the full
  tile from the plain inertia and the lower tile from the padded one when it is present.

Behind an option:

- The Vector path stays the default. Its code, cache keys and compiled programs do not change.
- Two settings, in the pattern of `convergence_exit` in `neuron_sim/runtime/launcher.py`. Proposed names:
  - `dense_inertia()`: step 1;
  - `matrix_engine_hessian()`: step 2. It implies `dense_inertia`.
- Each one applies when the model's solver is Newton and islands are off. Otherwise nothing changes, and the
  run record says that the setting did not apply.
- Build keywords on `fused_step.build` and `solve_newton.emit`, default `False`.

## 6. Implementation plan

Code placement:

- Dense inertia: a new internal operator module `neuron_sim/solver/core/dense_mass.py` (`emit_dense_mass`,
  `emit_mass_product`). The two solver call sites of `M·v` (`emit_init_context` in
  `solver/core/solver_common/kernel.py`, `emit_linesearch` in `solver/linesearch/solver_linesearch/kernel.py`)
  go through `emit_mass_product`, which emits the old sparse product when no dense tile is present.
- Matrix Hessian: a new internal operator module `neuron_sim/solver/newton/hessian_matrix_engine.py`, with its
  own `execute_ops` and PSUM tiles allocated in `execute_ops`, as the narrowphase kernels do.
- Wiring: `solver/newton/solve_newton_iter.py` (`emit_prepare`, `emit_hessian`, `build`),
  `solver/newton/solve_newton/kernel.py` (`emit`, `build`), `runtime/fused/fused_step.py` (build keywords) and
  `runtime/launcher.py` (the two settings).
- Tests mirror these paths under `tests/`, with the `simulator`, `compiled` and `chip` markers (section 7.2).

Each step has a simulator test and a chip measurement. Chip runs use the chip tests of section 9 and the
compiled opcode counts that `Kernel.compile` returns (`compiled_opcodes`).

### Step 0: measure the cost model

- Simulator test: small kernels with the exact shapes of section 3.3 build and run on the simulator:
  `nc_transpose` of a strided `(128, 74)` slice, `nc_matmul` with `K = 74, M = 27, N = 27`, and Vector
  instructions of 1, 27, 74, 729, 1,998 and 3,456 elements.
- Chip measurement: time per instruction for each shape. This gives `c_fixed`, `c_elem`, the cost of one
  fp32 matmul, the cost of one transpose, and fp32 product precision (compare against float64).
- Decision: if the model of section 4.2 with the measured values predicts less than 1.1x on the solver
  iterations for step 2 on both humanoid and boxstack, do step 1 and skip steps 2–4.

### Step 1: dense inertia (Vector)

- Build a dense full `M` and a dense lower `L` once per solve. `M·v` is one row product and one row sum on
  the full tile (2 instructions, the same as `J·v`). The Hessian copies `L` once. The full tile costs one
  more `(nv, nv)` tile (2,916 B per `G` on the humanoid) than the `L·v + Lᵀ·v − diag(M)·v` form, which takes
  about 7 instructions.
- Simulator tests:
  - dense against sparse `M·v` within the fp32 dot-product bound, on humanoid, boxstack and pendula;
  - `solve_newton` with the setting against the reference at kernel tolerances, training and validation;
  - static instruction counts: Vector per iteration drops by at least 850 on the humanoid;
  - with the setting off, ops and cache keys are identical to today.
- Chip measurement: humanoid at 1,024 environments, training and validation, env-steps/s and device time per
  launch, with and without the setting.
- Stop rule: if this is below 1.1x on the solver iterations, keep it off by default and record the result.

### Step 2: matrix-engine Hessian, option (a), `G = 1`

- `JT` once per solve; per iteration the weight transpose, `W`, per-environment matmuls, back transposes,
  `L` add and lower mask.
- Simulator tests:
  - `H` from the matrix path against `emit_hessian` within the bound of section 5, with the upper triangle zero;
  - `solve_newton` against the reference at kernel tolerances, training and validation;
  - a model with elliptic cones and a model with no constraint rows keep the Vector Hessian;
  - a model whose tiles do not fit raises `CapacityError` with the sizes in the message;
  - PSUM never exceeds the bank budget (static check in the builder).
- Chip measurement: per-iteration time from the training/validation fit, on humanoid and boxstack, against
  step 1 alone. Matrix-engine and Vector opcode counts from the compiled program.
- **Stop rule:** if moving the Hessian does not give at least 1.3x on the solver iterations on the chip
  (against step 1 alone) for either humanoid or boxstack, stop. Keep the code behind the setting, off by
  default, record the numbers, and do not start steps 3–4. Section 4.3 expects about 1.0–1.2x on the
  humanoid, so the stop is likely there. Boxstack is the case that may pass.

### Step 3: the matrix Hessian with `G > 1`

- `JT` kept for the solve when it fits, rebuilt per iteration when it does not, refused with the largest
  `G` that fits otherwise.
- Simulator test: on the matrix path, `G = 2` and `G = 3` equal `G = 1` byte for byte; the capacity check
  names the largest `G`.
- Chip measurement: sweep `G = 1, 2, 3` with and without the setting.

### Step 4 (only if step 0 or step 2 asks for it): option (b) packing for the Hessian

- Four environments per matmul with dofs padded to 32.
- Simulator test: equal to option (a) within the fp32 bound.
- Chip measurement: per-iteration time against option (a).
- Stop rule: keep it only if it beats option (a) by at least 1.1x on the solver iterations.

Not planned: `J·v` and `Jᵀ·f` on the matrix engine (rank 4 in section 2.3), and any change to the Cholesky or
to the line search's row work. Those are elementwise chains. Packing more environments per partition
(`envs_per_partition`) is the setting that spreads their fixed cost.

## 7. What was built

Nothing in this section has been run, on the simulator or on a chip. Only static checks were made.

### 7.1 Settings

| Setting | What it does | Engine |
|---|---|---|
| `launcher.dense_inertia()` | Builds a dense full `M` and a dense lower `L` once per Newton solve. Each `M·v` is one row product and one row sum. Each Hessian starts from one copy of `L` instead of a fill and 39 run copies (humanoid). | Vector |
| `launcher.matrix_engine_hessian()` | Implies `dense_inertia`. Builds `Jᵀ` with constraint rows on partitions once per solve. Each Hessian `JᵀDJ` is one matmul per environment (option (a), section 3.3), transposed back, masked to the lower triangle and added to `L`. | Tensor and Vector |

- Both are off by default. Both are context managers with a `TypeError` for a non-boolean, in the pattern
  of `convergence_exit` and `balance_engines`. Both are exported as `ns.dense_inertia` and
  `ns.matrix_engine_hessian`, and the benchmark takes `--dense-inertia` and `--matrix-engine-hessian`.
- With both off, the op stream, cache keys, compiled programs, routes and results are unchanged.
- With one on, results are within the solver tolerances but not bit-identical. Only the summation order of
  `M·v` and `JᵀDJ` changes.
- When a setting acts, every step runs as one fused program, as with the other speed settings.
- Build keywords, all `False` by default:
  - `fused_step.build`, `sbuf_bytes`, `max_envs_per_partition`, `footprint`: `dense_inertia`,
    `matrix_engine_hessian`.
  - `solve_newton.kernel.build(m, G, chunk_size=…)` and `solve_newton.kernel.emit`: the same two.
  - `solve_newton_iter.build(model, G, hessian_only=…)`: the same two.
- Each built kernel has `kernel.dense_inertia` and `kernel.matrix_engine_hessian`: what was emitted.
- `launcher.last_run()` has the keys `dense_inertia` and `matrix_engine_hessian` (what the kernel emitted)
  when either setting was asked for, and only then.

### 7.2 Files

| File | What it holds |
|---|---|
| `neuron_sim/solver/core/dense_mass.py` (new) | Internal operator `dense_mass`: `emit_dense_mass` (the two dense tiles), `emit_mass_product` (dense `M·v` when the full tile is present, else the old sparse product) |
| `neuron_sim/solver/newton/hessian_matrix_engine.py` (new) | Internal operator `hessian_matrix_engine`: `reason`, `applies`, `per_bank`, `psum_tiles`, `sbuf_bound`, `emit_prepare`, `emit_hessian`, `execute_ops` |
| `neuron_sim/solver/core/solver_common/kernel.py` | `emit_init_context` computes `M·qacc` through `emit_mass_product` |
| `neuron_sim/solver/linesearch/solver_linesearch/kernel.py` | `emit_linesearch` computes `M·search` through `emit_mass_product` |
| `neuron_sim/solver/newton/solve_newton_iter.py` | `emit_prepare` (tiles built once per solve), `emit_hessian` (picks the form), `build` keywords, op routing |
| `neuron_sim/solver/newton/solve_newton/kernel.py` | `emit` and `build` keywords; with `chunk_size`, every launch after the first rebuilds the prepared tiles from `M` and `efc_J` (inputs of every launch), so they are never carried; a launch that needs more than 25 inputs (`_leaf` takes `arg0`..`arg24`) is refused when it is built |
| `neuron_sim/runtime/fused/fused_step.py` | Build keywords, cache keys, kernel flags; `matrix_engine_reason` (why the matrix Hessian does not apply, read by the launcher) |
| `neuron_sim/runtime/launcher.py` | The two settings, `StepSettings` fields, drop reasons, run record keys |
| `neuron_sim/__init__.py` | `ns.dense_inertia`, `ns.matrix_engine_hessian` |
| `tools/bench/bench.py` | `--dense-inertia`, `--matrix-engine-hessian`; both route keys in the record |

Tests (written, never run):

| File | Marker | Checks |
|---|---|---|
| `tests/solver/core/test_dense_mass.py` | simulator, none | dense tiles equal `M` exactly; dense `M·v` within the fp32 dot-product bound; op stream unchanged without the full tile; tally `2 + 3·R` |
| `tests/solver/newton/test_hessian_matrix_engine.py` | simulator, none | `reason` strings; PSUM shapes; `H` lower within `compare_products`, upper exactly zero; `G = 2, 3` equal `G = 1` byte for byte; tallies; `CapacityError` text |
| `tests/solver/newton/test_solve_newton_matrix_engine.py` | simulator, compiled, none | the `solve_newton` segment against the float64 reference at kernel tolerances, training and validation; tallies; cache keys; elliptic fallback; chunked builds (pyramidal and elliptic, each switch) equal to the whole solve and taking no more inputs than without a switch; the launch input limit; the identity in the SBUF bound; the trn2 compile |
| `tests/runtime/fused/test_fused_step_matrix_engine.py` | simulator, none | the fused step against the plain fused step; flags; tallies; cache keys; `run_plan` route |
| `tests/runtime/test_step_settings.py` (edited) | none | the new switches in the settings tests; `ns.<setting>` is the launcher function; drop reasons, the no-constraints one included; route keys |
| `tests/tools/test_bench.py` (edited) | none | the two bench flags, their settings and record keys |
| `tests/chip/solver/test_hessian_matrix_engine.py` | chip | cost model, fp32 precision, `H` and the `solve_newton` segment on the chip |
| `tests/chip/runtime/test_step_matrix_engine.py` | chip | the fused step on the chip: results and rates per variant |

### 7.3 Ops and tiles

Two ops are added to the solver op stream. `solve_newton_iter.execute_ops` sends both to
`hessian_matrix_engine.execute_ops`.

| Op | When | Lowering |
|---|---|---|
| `te_jacobian_t` | once per solve | per lane, row block and dof: one `nc_transpose` of the strided slice of `J` into PSUM, one Vector copy to `jacobian_rows` |
| `te_hessian` | every Hessian (once in the prologue, once per iteration) | per lane and row block: weight transpose and copy; per row block: one Vector multiply for all lanes; per environment: one `nc_matmul` per row block, accumulated in PSUM; per lane: one copy per PSUM bank, then one `nc_transpose` per column and one copy per bank back to environments on partitions |

No DMA is used. Every transpose and matmul runs on the matrix engine; every copy and multiply on Vector.

Fields added to the solve (never kernel inputs or outputs):

| Key | Shape per environment | Built by |
|---|---|---|
| `mass_full` | `(nv, nv)`, symmetric `M` | `dense_mass.emit_dense_mass` |
| `mass_lower` | `(nv, nv)`, lower `M` (padded inertia when present), zero upper | `dense_mass.emit_dense_mass` |
| `jacobian_rows` | `(nb·128, nv)`: `Jᵀ` with rows on partitions | `hessian_matrix_engine.emit_prepare` |
| `lower_mask` | `(nv, nv)`: 1.0 on and below the diagonal | `hessian_matrix_engine.emit_prepare` |

`nb = ceil(nefc_max / 128)`: 1 for the humanoid, 2 for boxstack.

SBUF tiles, bytes per partition per `G` (exact, from the tile shapes; fp32):

| Tile | Shape | Lives for | Humanoid (`nv = 27`, `nb = 1`) | Boxstack (`nv = 24`, `nb = 2`) |
|---|---|---|---:|---:|
| `mass_full` | `(nv, nv)` | the solve | 2,916 | 2,304 |
| `mass_lower` | `(nv, nv)` | the solve | 2,916 | 2,304 |
| `jacobian_rows` | `(nb·128, nv)` | the solve | 13,824 | 24,576 |
| `lower_mask` | `(nv, nv)` | the solve | 2,916 | 2,304 |
| `wide` (scaled `Jᵀ`) | `(nb·128, nv)` | one Hessian | 13,824 | 24,576 |
| `column` (weights) | `(nb·128, 1)` | one Hessian | 512 | 1,024 |
| `half` (Hessians, dof on partitions) | `(128, nv)` | one Hessian | 13,824 | 12,288 |
| **`dense_inertia`, whole solve** | | | **5,832** | **4,608** |
| **`matrix_engine_hessian`, whole solve** | | | **22,572** | **31,488** |
| **`matrix_engine_hessian`, peak inside a Hessian** | | | **50,732** | **69,376** |

All are `Context.temp` tiles, so the existing capacity checks count them (`Context.temp`, `fused_step._lower`,
`max_envs_per_partition`). A `G` that does not fit raises `CapacityError` with `nv`, `nefc_max` and `G` in the
message.

`nc_transpose` also needs the shared fp32 identity, `IDENTITY_BYTES = 128 · 4 = 512` B per partition, which is
not a `Context` tile. `hessian_matrix_engine.sbuf_bound` adds it to the bound of the standalone `solve_newton`
and `solve_newton_iter` kernels when their stream has a matrix-engine op, in the same way as the standalone
narrowphase kernels, and raises `CapacityError` if the sum does not fit. The fused step and the
`fused_constraint_solve` group kernel count it too when their stream has any Tensor-engine instruction
(`hessian_matrix_engine.slot_allocation`); `fused_step.footprint` reports it as `identity_bytes`.

PSUM tiles, `(partitions, fp32 per partition)` from `hessian_matrix_engine.psum_tiles`:

| Tile | Humanoid | Boxstack |
|---|---|---|
| row transpose | (74, 128) | (128, 128) |
| Hessian bank, `k = min(128, 512 // nv)` environments | (27, 486), `k = 18` | (24, 504), `k = 21` |
| back-transpose bank, `k` columns | (128, 486) | (128, 504) |

Each fits one 2 KiB bank. The lowering copies each PSUM tile out before it makes the next of the same kind,
so at most 2 of the 8 banks are in use at once.

### 7.4 Where it applies

- Only on the fused step (`fused_step.build`, reached through `plan.fused()`, `plan.substeps`, or
  `envs_per_partition` above 1), and through build keywords on the standalone `solve_newton` and
  `solve_newton_iter` kernels.
- Not on the per-segment resident route (`runtime/resident_solver/**`, `fused_constraint_solve`,
  `newton_islands`), and not with the CG solver.

When a setting is dropped, `launcher.last_run()['settings_ignored']` says why. The exact strings:

| Case | Dropped | `settings_ignored` |
|---|---|---|
| `sim.forward()` | every setting | `sim.forward() does not run the fused step` |
| topic extensions or renders | every setting | `topic extensions and renders do not run in the fused step` |
| CG solver, or islands on (the MuJoCo default) | both | `dense_inertia and matrix_engine_hessian need the Newton solver without islands` |
| no constraints (no contacts, limits, equality or friction loss): the step has no Newton solve | both | `dense_inertia and matrix_engine_hessian do not apply: the model has no constraints, so there is no Newton solve` |
| elliptic cones | `matrix_engine_hessian` only | `matrix_engine_hessian does not apply (the model has elliptic cones); the Hessian stays on the Vector engine` |
| more than 128 dofs (example: `nv = 129`) | `matrix_engine_hessian` only | `matrix_engine_hessian does not apply (nv=129 is above 128); the Hessian stays on the Vector engine` |
| the fused step cannot build the model | every setting | `the fused step cannot run this model: <error>` |

- In the two "only" cases `dense_inertia` still acts.
- Islands are on by default in MuJoCo models. With islands on, both settings are dropped. Turn them off with
  `model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND` (or `<flag island="disable"/>` in the XML).
- The standalone kernels (`solve_newton.build`, `solve_newton_iter.build`) do not look at islands. On a model
  whose constraint layout has no rows they keep the Vector Hessian (`hessian_matrix_engine.reason` says
  `the model has no constraint rows`) and dense inertia still acts.
- Several reasons in one run are joined with `'; '`, the `convergence_exit` reason first.

### 7.5 What stays on Vector

- `J·v`, `Jᵀ·f`, the Cholesky factor and solve, the line search row work and the constraint update
  (ranks 4–6 of section 2.3).
- Inside the matrix Hessian: the weight select, the scaling of `Jᵀ` by the weights, the PSUM-to-SBUF copies,
  the mask multiply and the add of `L`.
- The whole Hessian when the matrix path does not apply (elliptic cones, no rows, `nv > 128`).
- `M·v` everywhere outside the Newton solve's two call sites: `newton_islands`, `newton_trial_gradient`,
  `ls_mass_delta`, `linesearch_mass_derivatives` and `rigid/core/inverse` keep the sparse form.

Not built: option (b) packing (step 4), option (c), rebuilding `jacobian_rows` every iteration when it does
not fit (step 3 is built as "kept for the solve, else `CapacityError`"), and the matrix Hessian with elliptic
cones.

### 7.6 How to switch it on

```python
import mujoco
from neuron_sim.runtime import launcher, plan
from neuron_sim.sim import Sim

model = mujoco.MjModel.from_xml_path('neuron_sim/assets/models/humanoid/humanoid.xml')
model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND   # islands are on by default; the settings need them off
sim = Sim(model, 1024, device='trn')
with plan.fused(), launcher.matrix_engine_hessian():
    sim.step()
run = launcher.last_run()
print(run.get('settings_ignored'))                              # None: both settings acted
print(run.get('dense_inertia'), run.get('matrix_engine_hessian'))  # True True
```

- Without the island line, the plan solves with islands, both settings are dropped, the step takes its usual
  route, `settings_ignored` is `dense_inertia and matrix_engine_hessian need the Newton solver without
  islands`, and the two keys are absent (`None None`).
- Use `launcher.dense_inertia()` alone for step 1 only.
- The same functions are exported as `ns.dense_inertia` and `ns.matrix_engine_hessian`, next to
  `ns.convergence_exit` and `ns.balance_engines`.
- The benchmark takes `--dense-inertia` and `--matrix-engine-hessian`, and its records carry both route keys:
  `python -m tools.bench.bench --device trainium --scenes humanoid_training,boxstack --fused
  --matrix-engine-hessian --output out.json`. `humanoid_training`, `humanoid_fall` and `boxstack` turn
  islands off; the other scenes keep the model's own flag, so the settings may be dropped there. Check
  `route.settings_ignored` in each record.

## 8. What is expected

Every number in this section is (est.): from the instruction tallies the builders record, read from the
code, and from the measured baseline of section 1. Nothing was run to produce them.

### 8.1 Tally formulas

`G` lanes, `R` contiguous column runs over the CSR rows of `M`, `nb = ceil(nefc_max / 128)`,
`k = min(128, 512 // nv)`. One count per instruction issued, whatever `G` is, except where `G` appears.

| Emitter | Vector | Tensor |
|---|---|---|
| `emit_dense_mass`, once per solve | `2 + 3·R` | 0 |
| dense `M·v`, each call | 2 | 0 |
| `hessian_matrix_engine.emit_prepare`, once per solve | `G·nb·nv + nv + 1` | `G·nb·nv` |
| `hessian_matrix_engine.emit_hessian`, each Hessian | `2 + G·(nb + ceil(128/k) + ceil(nv/k)) + nb + 2` | `G·(nb + 128·nb + nv)` |

Model values:

| | Humanoid | Boxstack |
|---|---:|---:|
| `nv` | 27 | 24 |
| `nefc_max`, `nb` | 74, 1 | 256, 2 |
| `R` (runs of `M`) | 39 | 24 (one per row: block-diagonal `M`, four dense 6x6 blocks) |
| sparse `M·v` today | 891 | 264 |
| `k` | 18 | 21 |

### 8.2 Per Newton iteration

Humanoid, `G = 1`, pyramidal cones, `ls_iterations = 4` (the totals of section 4.1):

| Part | Default | `dense_inertia` | `matrix_engine_hessian` |
|---|---:|---:|---:|
| `M·v` in the line search | 891 | 2 | 2 |
| Hessian, Vector | 150 | 111 | 16 |
| Everything else (`J·v`, rest of the line search, constraint update, Cholesky, gradient) | ~2,094 | ~2,094 | ~2,094 |
| **Vector** | **~3,135** | **~2,207** | **~2,112** |
| **Tensor** | **0** | **0** | **156** |

- Hessian today: `1` fill + `39` run copies + `2` weight select + `4·27` per-column ops = 150.
- With `dense_inertia`: `1` copy of `L` + `2` + `108` = 111.
- With the matrix: `2 + (1 + 8 + 2) + 1 + 2` = 16 Vector and `1 + 128 + 27` = 156 Tensor.
- At `G = 2` the matrix Hessian is 27 Vector and 312 Tensor; it covers 256 environments.

Boxstack, `G = 1`, only the parts the settings change (its line search budget is the model's own):

| Part | Default | `dense_inertia` | `matrix_engine_hessian` |
|---|---:|---:|---:|
| `M·v` in the line search | 264 | 2 | 2 |
| Hessian, Vector | 123 | 99 | 17 |
| Hessian, Tensor | 0 | 0 | 282 |
| **Vector removed against default** | — | **286** | **368** |

- Hessian today: `1 + 24 + 2 + 4·24` = 123. With the matrix: `2 + (2 + 7 + 2) + 2 + 2` = 17 Vector and
  `2 + 256 + 24` = 282 Tensor.
- The boxstack Hessian also moves about 148,000 of its about 160,000 Vector elements per partition per
  iteration off Vector. That is where its gain would come from, not from the instruction count.

### 8.3 Per solve and per training launch

Outside the iterations each solve does 2 `M·v` (two `emit_init_context` calls) and 1 Hessian, and builds the
prepared tiles once. A training launch is one solve of 8 iterations: 10 `M·v` and 9 Hessians.

Humanoid, `G = 1`, one launch of 128 environments:

| | Default | `dense_inertia` | `matrix_engine_hessian` |
|---|---:|---:|---:|
| Built once per solve, Vector | 0 | 119 | 119 + 55 = 174 |
| Built once per solve, Tensor | 0 | 0 | 27 |
| Vector removed per launch | — | 9,122 | 9,922 |
| **Vector per launch** | **40,073 (measured)** | **~30,950** | **~30,150** |
| **Tensor per launch** | **24 (measured)** | **24** | **~1,455** |

- `dense_inertia`: `10 · (891 − 2) + 9 · (150 − 111) − 119 = 8,890 + 351 − 119 = 9,122` (about 23%).
- `matrix_engine_hessian` on top: `9 · (111 − 16) − 55 = 800`. Tensor: `27 + 9 · 156 = 1,431`.
- `compiled_opcodes` may show up to two ISA instructions per matmul (load stationary, then multiply;
  section 3.2), so up to about 2,850 Tensor opcodes on the humanoid program.

Boxstack, `G = 1`, at the training point (8 iterations):

| | `dense_inertia` | `matrix_engine_hessian` |
|---|---:|---:|
| Built once per solve, Vector | 74 | 74 + 73 = 147 |
| Built once per solve, Tensor | 0 | 48 |
| Vector removed per launch | 2,762 | 3,427 |
| Tensor added per launch | 0 | 2,586 |

- `dense_inertia`: `10 · 262 + 9 · 24 − 74 = 2,762`.
- matrix on top: `9 · 82 − 73 = 665`. Tensor: `48 + 9 · 282 = 2,586`.

Validation mode rolls the iteration loop: the body is emitted once and runs up to 100 times. The per-iteration
rows of section 8.2 then apply to every iteration that runs.

### 8.4 SBUF and the largest `G`

The fused step needs 41,616 B per partition per `G` (measured). An upper bound adds the tiles of section 7.3
at their peak:

| Variant | Bytes per `G` (upper bound) | Largest `G` that fits 212,984 B |
|---|---:|---:|
| Default | 41,616 | 5 |
| `dense_inertia` | 47,448 | 4 |
| `matrix_engine_hessian` | 92,348 | 2 |

- The bound is high if the Hessian scratch is not live at the step's peak.
- `fused_step.max_envs_per_partition(model, matrix_engine_hessian=True)` gives the real number; the chip
  run records it.
- Boxstack's solver working set alone is 57,280 B per `G` (`layout_constraint.sbuf_bytes`); the matrix tiles
  add up to 69,376 B per `G`.

### 8.5 Gain ranges

Restated from section 4.3, humanoid, all (est.):

| Variant | Solver iterations | Training-mode step | Validation-mode step |
|---|---|---|---|
| `dense_inertia` | about 1.2–1.4x | — | — |
| `matrix_engine_hessian` against `dense_inertia` | about 1.0–1.2x | — | — |
| `matrix_engine_hessian` against default | about 1.2–1.6x | about 1.1–1.25x | about 1.2–1.5x |

- Humanoid: step 2 is likely below its 1.3x stop rule.
- Boxstack: `dense_inertia` removes less (286 instructions per iteration). The matrix Hessian removes about
  148,000 elements per iteration and adds 282 matmuls and transposes. Whether that reaches 1.3x depends on
  `c_elem` and the cost per matmul, which only the chip gives (section 9).

## 9. What the chip run must measure

### 9.1 Before the chip

Run the simulator, compiled and unmarked tests on a machine with the toolchain (no device needed):

```bash
pytest tests/solver/core/test_dense_mass.py tests/solver/newton/test_hessian_matrix_engine.py \
  tests/solver/newton/test_solve_newton_matrix_engine.py tests/runtime/fused/test_fused_step_matrix_engine.py \
  tests/runtime/test_step_settings.py -ra --junitxml=results/matrix-simulator.xml
```

Add `tests/tools/test_bench.py` to that list for the bench flags. All must pass before the chip run. No
tolerance is widened to make them pass.

The fused step and the `fused_constraint_solve` group kernel count the 512 B identity in their SBUF bound when
their stream has a Tensor-engine instruction (section 7.3); a kernel that fits only without it is packed, or
refused at build with `CapacityError`.

### 9.2 Commands

Step 0 and the solver checks first; they decide whether the step run is worth reading for step 2:

```bash
pytest --chip -m chip tests/chip/solver/test_hessian_matrix_engine.py -ra --junitxml=results/matrix-solver.xml
pytest --chip -m chip tests/chip/runtime/test_step_matrix_engine.py -ra --junitxml=results/matrix-step.xml
```

Or both at once:

```bash
pytest --chip -m chip tests/chip/solver/test_hessian_matrix_engine.py tests/chip/runtime/test_step_matrix_engine.py \
  -ra --junitxml=results/matrix.xml
```

Print the recorded properties from a result file:

```python
import xml.etree.ElementTree as ET
for case in ET.parse('results/matrix.xml').iter('testcase'):
    for prop in case.iter('property'):
        print(case.get('name'), prop.get('name'), prop.get('value'))
```

### 9.3 What to read

| From | Recorded | Used for |
|---|---|---|
| `tests/chip/solver/test_hessian_matrix_engine.py`, cost model | `c_fixed_ns`, `c_elem_ns`, `matmul_us`, `transpose_us` (also `empty_launch_us` and `vector_ns`, the per-size Vector times) | the time model of section 4.2; the step 0 decision |
| same file, fp32 precision | `matmul_fp32_worst_ratio`: worst ratio of the matmul error to the bound `(K + 1)·2⁻²⁴·(abs(A)ᵀ·abs(B))` over 128 matmuls (`K = 74`) | the precision rule below |
| same file, `H` and `solve_newton` | pass or fail (upper triangle zero, lower within `compare_products`, kernel tolerances); `vector_hessian_error`, `matrix_hessian_error`, `vector_hessian_us`, `matrix_hessian_us` | correctness |
| `tests/chip/runtime/test_step_matrix_engine.py`, humanoid | per variant (plain, `dense_inertia`, `matrix_engine_hessian`): `<variant>_env_steps_per_s`, `<variant>_chip_env_steps_per_s` at the training and validation points | step gains |
| same, humanoid | `<variant>_chip_iteration_us`, `<variant>_wall_iteration_us`: `(t_validation − t_training) / (iterations_validation − iterations_training)` per launch of 128 environments, where the iterations are the two points' budgets (without the convergence exit the solve runs its whole budget); `<variant>_<point>_solver_niter_mean` beside them | the step 1 and step 2 stop rules |
| same, boxstack | rates per variant at its own options | the step 2 stop rule |
| same | `<variant>_compiled_opcodes` and `<variant>_emitted_instructions` of the fused step | check against section 8.3 |
| same | `matrix_engine_hessian_max_envs_per_partition`, and the `G = 2` rates (`matrix_engine_hessian_envs2_env_steps_per_s`, `matrix_engine_hessian_envs2_chip_env_steps_per_s`) when it fits | section 8.4 |

### 9.4 Decision rules

In order. Each one is a stop when it fails.

1. **Correctness.** Every chip test passes: `H` upper triangle zero and lower within `compare_products`,
   the `solve_newton` segment at kernel tolerances, and one step's `qacc` within the `solve_newton@<point>`
   kernel tolerance of the plain step. A failure keeps the setting off until it is fixed. Speed is not read.
2. **fp32 precision.** The worst ratio to the fp32 dot-product bound must be ≤ 1. Above 1, the matrix engine
   computes fp32 below full single precision: `matrix_engine_hessian` stays off and is not used.
3. **Step 0.** Put `c_fixed_ns`, `c_elem_ns`, `matmul_us` and `transpose_us` into the model of section 4.2
   with the counts of section 8. If it predicts less than 1.1x on the solver iterations for step 2 on both
   humanoid and boxstack, `matrix_engine_hessian` stays off and steps 3–4 are not started.
4. **Step 1.** Per-iteration time, plain over `dense_inertia`. Below 1.1x: `dense_inertia` stays off by
   default and the numbers are recorded.
5. **Step 2.** Per-iteration time, `dense_inertia` over `matrix_engine_hessian`. Below 1.3x on both humanoid
   and boxstack: stop. The code stays behind the setting, off by default, the numbers are recorded, and
   option (b) is not started.
6. **Counts.** `compiled_opcodes` per variant against section 8.3 (Vector about 30,950 and 30,150 on the
   humanoid training program, Tensor about 1,455 calls). A large gap means the estimates of section 8 are
   off; record both side by side.

Both settings stay off by default until the chip numbers pass these rules. Turning one on by default is a
separate decision, made with the recorded numbers. Even then results are within tolerance, not bit-identical,
and that must be said where the default is documented.
