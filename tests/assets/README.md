# Test assets: the measured tolerance tables

This folder holds the numbers that every comparison with MuJoCo is held to. A test never carries a
tolerance of its own: it looks one up here.

| File | What it holds |
|---|---|
| `tolerances.json` | Tolerances per segment of the step, per model and per field (3,106 fields in 108 segment keys); the bounds of the conservation checks (`props`); the tolerances of a kernel on the chip against the float32 NumPy reference (`chip`, 54 segments). |
| `tolerances_extra.json` | Tolerances for fields that single-feature tests compare but the whole-segment comparison does not, such as the stored mass-matrix factor (60 segment keys). Same layout. |

Both tables were measured with the procedure below; the chip section on a Trainium2 device. They are
read by `metrics.Tolerances` in `tests/support/mujoco_reference`. The folder can be replaced by setting
the environment variable `NEURON_SIM_TEST_ASSETS` to another folder with the same two files.

The model files are not here. They ship with the package under `neuron_sim/assets/models/` and are
found with `neuron_sim.assets`.

## Tied to MuJoCo 4.1.0

Every number was measured against MuJoCo 4.1.0 in float64 (`"mujoco": "4.1.0"` in the table). With
another MuJoCo version the numbers mean nothing, yet no test would fail because of it. For that reason
the shared `conftest.py` of the tests checks the installed version and skips every reference comparison, with the reason,
when it is not 4.1.0. The test extra of the package (`pip install ".[test]"`) pins `mujoco==4.1.0` for
the same reason; the package itself accepts MuJoCo 4.1.x.

## Layout

```
segments -> key -> model -> field -> {floor, float64, float32, kernel}
chip     -> segment -> model -> field -> {floor, float32}
props    -> energy | momentum_linear | momentum_angular -> {steps, margin, measured_float64, float64, measured_float32, float32}
```

- A key is a segment name (`rne`), a segment at an operating point (`solve_cg@validation`), a free run
  (`step@free20`) or a segment on MuJoCo's legacy collision path (`narrowphase_<pair>@mpr`).
- A model is a short model name. `*` is the loosest measured model and is used for a model that was not
  measured.
- `float64` and `float32` are the tolerances of an implementation in that precision against MuJoCo.
  `kernel` is the tolerance of a kernel against its NumPy reference, both in float32.
- The free-text entries (`comment`, `per_case`, `chip.signed_by`, `chip.comment`) are provenance notes
  and are not numbers. `chip.signed_by` must stay non-empty:
  `Tolerances.has_chip()` tests it.

## How an error is computed

For every element, `error = |got - want| / (|want| + floor)`. A field passes when its largest error is
at most the tolerance.

- `floor` is the median of the non-zero reference values of that field, measured per segment and field
  over all models together. The error is therefore not divided by the largest entry of the array:
  zeroing a small but real element is caught.
- Integer fields (geom ids, row types, row ids) must be identical. They have no tolerance.
- Contacts are compared as a set. Constraint rows are paired by (type, id) and then compared field by
  field.

## How the numbers were measured

The corpus: every model file of the shipped models, seeds 0 to 3, three groups per seed (twelve for the
narrow-phase segments), four different states per group. A state is made by stepping MuJoCo forward
under random controls (`mjref.make_state`). For a narrow-phase segment, a state without a contact of the
pair is given one: a free body is moved until the pair overlaps by 0.1 to 3 mm (`mjref.stage_contact`).
Each case gives the largest error of a field; per (segment, model) the 99th percentile over the cases is
taken.

The implementations that were measured are all MuJoCo itself, in five forms
(`adapters.GoldenAdapter`):

| Form | What it does | What it measures |
|---|---|---|
| exact | MuJoCo's float64 output handed back, contacts and rows shuffled and padded | the error of the comparison itself; for the solver, how far MuJoCo's own CG or Newton at the operating point is from Newton converged to 1e-12 |
| perturb | every input moved by one unit in the last place | how far a float64 implementation with another order of operations may reasonably be |
| round | model constants, inputs and outputs rounded to float32 | how far a perfect float32 implementation is from the reference |
| chain (composite segments) | as round; after each stage of the forward pass the values the stage wrote are moved by up to 2 float32 units in the last place and every field is rounded to float32 again | what an implementation that computes and stores every intermediate field in float32 loses along the whole chain |
| arith | as round, with the factorisation of the mass matrix and the two substitutions, the constraint forces and the limit-row distances carried out in float32 arithmetic | what plain float32 arithmetic loses in those steps |

From these:

- float64 tolerance = max(1e-9, 8 x p99(exact, perturb)).
- float32 tolerance = max(float64 tolerance, 8 x p99(round), 16 eps32 = 1.9e-6). Composite segments
  also take 8 x p99(chain); the segments that factor, solve or assemble limit rows also take
  8 x p99(arith). The lower bound of 16 eps32 is there because the round form does no float32
  arithmetic itself.
- kernel tolerance = 4 x p99(round) (with chain and arith where they apply), at least 16 eps32 and at
  most the float32 tolerance. A kernel and its NumPy reference are the same algorithm; they differ in
  the order of operations and in how reciprocals and square roots are computed.
- chip tolerance = max(kernel tolerance, 4 x the worst scaled difference measured between the chip and
  the float32 NumPy reference). For the segments where the chip was found to differ in which rows are
  active, the kernel tolerance alone is used.
- Bounds of the conservation checks (`props`) = 8 x the drift of MuJoCo itself over 1,000 steps, in
  float64 and with float32 state.
- `tolerances_extra.json` was measured the same way: 8 x p99 of a perfect float32 implementation, and
  never below the tolerance of the related field of the same model.

## The table is a lower bound per case

Rounding sensitivity has a long tail: a body far from the origin, a nearly singular mass matrix or a
solver that stops early can be tens of times worse than usual. A table measured on a few hundred states
cannot bound a state it has not seen. So for each case the comparison lets MuJoCo redo that same case
under the same handicap, and uses the larger of the table value and

- float64: 8 x max(MuJoCo's own solver at the operating point, MuJoCo with inputs moved by one unit in
  the last place);
- float32: 8 x max(the first of those, MuJoCo rounded to float32, plus chain and arith where they
  apply);
- kernel: 4 x MuJoCo rounded to float32 (with chain and arith where they apply).

The table never gets tighter this way. The code is `runner.case_tolerances`. Chip tolerances are not
widened.
