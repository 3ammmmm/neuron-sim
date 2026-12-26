# Chip runs

These scripts use internal modules and `tests/support` on purpose, to measure and check the engine on Trainium
and on the NKI simulator. They are not examples to copy: for code that uses only the public API, see
[examples/](../../examples/).

Run every script from the repository root, so that `neuron_sim`, `tests` and `tools` all import.

| Script | What it measures or trains | Device | Command |
|---|---|---|---|
| `envs/train_arm_reach.py` | Trains batched torque control of a two-link arm to reach goals; writes a JSON record with the learning curve, scores before and after, and kernel launch statistics | Trainium chip | `python -m tools.chip_runs.envs.train_arm_reach --device trn` |
| `envs/train_humanoid_elbow.py` | Trains one controller shared by both humanoid elbows through `GymBatch`, then checks the reward gain and that a seeded rerun repeats the run; summary JSON on stdout | Trainium chip | `python -m tools.chip_runs.envs.train_humanoid_elbow --device trn` |
| `render/raster_tile_benchmark.py` | Times one raster tile kernel on a single core, per logical tile pixel, over warm-up and timed windows; JSON on stdout | Trainium chip (trn2, core 0) | `python -m tools.chip_runs.render.raster_tile_benchmark` |
| `rigid/benchmark_euler_no_contact.py` | Wall time of Euler steps for pendula without contact, checked against MuJoCo at several batch widths | cpu and NKI simulator (not chip timings) | `python -m tools.chip_runs.rigid.benchmark_euler_no_contact` |
| `rigid/pendulum_step_samples.py` | Helper module: repeatable `Sim.step` timing windows for pendula, checked against MuJoCo; imported, not run | cpu | import `tools.chip_runs.rigid.pendulum_step_samples` (no command line) |
| `runtime/humanoid_resident_benchmark.py` | Steps per second of the fused and the segment-by-segment humanoid paths at several batch sizes, plus render frame rates; writes JSON and Markdown to `--output` | Trainium chip | `python -m tools.chip_runs.runtime.humanoid_resident_benchmark --output <folder>` |
| `runtime/plan_timing_windows.py` | Helper module: serial whole-plan timing windows used by the two rigid scripts; imported, not run | cpu and NKI simulator | import `tools.chip_runs.runtime.plan_timing_windows` (no command line) |
| `solver/benchmark_boxstack_cg.py` | Times the box-stack conjugate-gradient step and checks it against MuJoCo; JSON on stdout | NKI simulator | `python -m tools.chip_runs.solver.benchmark_boxstack_cg` |
| `solver/benchmark_humanoid_newton.py` | Times the humanoid Newton step and checks it against MuJoCo; JSON on stdout | NKI simulator | `python -m tools.chip_runs.solver.benchmark_humanoid_newton` |
