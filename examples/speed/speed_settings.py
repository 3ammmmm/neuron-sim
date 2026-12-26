"""Speed settings: the same box stack timed with each step setting, and checked against a plain run.

The model is the shipped ``boxstack`` (three stacked boxes and a loose box; Newton solver, 50 iterations),
loaded with ``mujoco.MjModel.from_xml_path`` so that islands can be switched off
(``model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND``): the Newton settings below act only on the
Newton solver without islands. A new ``ns.Sim(model, nenv, device)`` is made for every run, and every
environment pushes the loose box towards the stack with its own speed.

The settings are context managers of the package. Each one, where it goes and what it does:

- ``ns.fused()``, around ``sim.step``: asks trainium to run the whole step as one program where the model
  allows it (trainium only).
- ``ns.substeps(K)``, around ``sim.step``: groups K steps into one launch on the simulator and trainium;
  controls and applied forces stay fixed inside a group, and ``sim.read`` sees only the group boundaries.
- ``ns.convergence_exit()``, around ``sim.step``: stops the fused Newton solve once every environment of a
  launch has converged; results equal the fixed-round solve at the same tolerance.
- ``ns.balance_engines()``, around ``sim.step``: issues every second copy and fill of the fused step on the
  GpSimd engine; results are bit-identical.
- ``ns.dense_inertia()``, around ``sim.step``: keeps the mass matrix dense through the fused Newton solve;
  results stay within the solver tolerance, not bit-identical.
- ``ns.matrix_engine_hessian()``, around ``sim.step``: computes the Newton Hessian on the matrix engine (it
  implies ``dense_inertia``; it needs pyramidal cones and at most 128 dofs, which the box stack has).
- ``ns.envs_per_partition(G)``, around Sim creation: packs G environments into each SBUF partition of the
  fused step. On trainium the value in force when the Sim is created holds for that Sim; the simulator reads
  it at every step, so this example keeps it in force around the steps too.
- ``ns.shards(N)``, around Sim creation: splits a new trainium batch across the first N NeuronCores of one
  chip (the default is one core). N must fit in one chip; ``ns.shards()`` with no count uses the cores of one
  chip (every visible core when fewer are visible). The simulator and cpu ignore it. The example runs
  ``ns.shards(2)``, two cores of the first chip (refused only when fewer than two cores are visible).

The settings act on the simulator and trainium; on cpu (the NumPy reference) every run takes the same route
and the timings differ only by noise. On the simulator and trainium a switch that cannot act (for example on a
model the fused step cannot build) is dropped and the step takes its usual route; ``sim.last_run()`` then says
why in its ``settings_ignored`` entry (``None`` when nothing was dropped, and always ``None`` on cpu).
``envs_per_partition`` above 1 and ``substeps`` on such a model are refused instead, with a package error
(``ns.errors.SettingError`` or ``ns.errors.UnsupportedSettingError``, both under ``ns.Error``). The example
catches the error of each run, prints it and goes on.

What main() does, for the baseline and then each setting:

1. Make the Sim (inside the setting when it goes around Sim creation) and push the loose box.
2. Run one warm-up step inside the setting (on the simulator and trainium the first step compiles the step
   program).
3. Time ``--steps`` steps with ``time.perf_counter`` (a ``sim.read`` at the end waits for the device).
4. Read ``sim.last_run()['settings_ignored']`` of the timed steps and compare the final ``qpos`` with the
   baseline's.

The printed table has steps per second, environment steps per second and the largest ``qpos`` difference; a
line under a row says why a setting was dropped.

This is a quick look. The full speed benchmark, with random actions, several scenes and environment counts,
and a MuJoCo comparison, is in ``tools/bench/`` (run ``python -m tools.bench.bench --help`` from the
repository root).

Outputs go to ``--out``: ``summary.json`` with one row per run.

    python examples/speed/speed_settings.py
    python examples/speed/speed_settings.py --device simulator --nenv 8 --steps 50
    python examples/speed/speed_settings.py --device trainium --nenv 256 --steps 200
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
LOOSE_PUSH = 0.5         # largest push of the loose box towards the stack (m/s), last environment
SUBSTEPS = 4             # steps per launch with ns.substeps
PACKED = 2               # environments per SBUF partition with ns.envs_per_partition
SHARDS = 2               # NeuronCores of one chip with ns.shards (every trn2 chip has at least 4)

# (label, where the setting goes, the context manager). 'step': around sim.step; 'creation': around the
# creation of the Sim (and, here, the steps too).
RUNS = (
    ('baseline', 'step', contextlib.nullcontext),
    ('fused', 'step', ns.fused),
    (f'substeps({SUBSTEPS})', 'step', lambda: ns.substeps(SUBSTEPS)),
    ('convergence_exit', 'step', ns.convergence_exit),
    ('balance_engines', 'step', ns.balance_engines),
    ('dense_inertia', 'step', ns.dense_inertia),
    ('matrix_engine_hessian', 'step', ns.matrix_engine_hessian),
    (f'envs_per_partition({PACKED})', 'creation', lambda: ns.envs_per_partition(PACKED)),
    (f'shards({SHARDS})', 'creation', lambda: ns.shards(SHARDS)),
)
# What a setting that cannot run raises: a package error (ns.errors.SettingError, a ValueError, or
# ns.errors.UnsupportedSettingError, a NotImplementedError).
REFUSED = (ns.Error,)


def box_stack(iterations=None):
    """The shipped box stack with islands switched off, as a ``mujoco.MjModel``.

    ``iterations`` caps the Newton iterations and the line-search steps of each (the file asks for 50 and 50);
    the simulator runs every one of them in each step, so a quick run there passes a small cap.
    """
    model = mujoco.MjModel.from_xml_path(str(ns.asset('boxstack')))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    if iterations is not None:
        model.opt.iterations = min(model.opt.iterations, iterations)
        model.opt.ls_iterations = min(model.opt.ls_iterations, iterations)
    return model


def push_loose_box(sim):
    """Give the loose box of every environment its own speed towards the stack (-x)."""
    loose = sim.entity('loose')
    velocity = np.zeros((sim.nenv, loose.n_dofs))
    velocity[:, 0] = -np.linspace(0.0, LOOSE_PUSH, sim.nenv) if sim.nenv > 1 else 0.0
    loose.set_qvel(velocity)


def timed_run(model, args, where, setting):
    """Make a Sim, warm it up and time ``--steps`` steps under ``setting``.

    Returns ``(rate, qpos, ignored)``: steps per second, the final ``qpos`` and ``settings_ignored`` of
    ``sim.last_run()`` for the timed steps (``None`` when no setting was dropped).
    """
    # 1. The Sim, inside the setting when it goes around Sim creation, and the push of the loose box.
    with setting() if where == 'creation' else contextlib.nullcontext():
        sim = ns.Sim(model, nenv=args.nenv, device=args.device)
    push_loose_box(sim)
    with setting():
        # 2. One warm-up step: it compiles the step program on the simulator and trainium.
        sim.step()
        # 3. The timed steps; the read at the end waits for the device.
        start = time.perf_counter()
        sim.step(args.steps)
        qpos = sim.read('qpos')['qpos']
        elapsed = max(time.perf_counter() - start, 1e-9)
    # 4. Why a setting was dropped in the timed steps (None when none was); main compares qpos.
    ignored = sim.last_run()['settings_ignored']
    return args.steps / elapsed, qpos, ignored


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=100, help='timed simulation steps of every run (2 ms each)')
    parser.add_argument('--out', default='speed_settings_out', help='folder for summary.json')
    parser.add_argument('--iterations', type=int, default=None,
                        help='cap the Newton iterations and line-search steps of the box stack (its own: 50 and 50)')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    if args.iterations is not None and args.iterations < 1:
        parser.error('--iterations must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = box_stack(args.iterations)
    if args.device == 'cpu':
        print('the speed settings act on the simulator and trainium; on cpu (the NumPy reference) every run '
              'takes the same route')
    print(f'{"run":<24} {"where":<9} {"steps/s":>10} {"env-steps/s":>12} {"max |qpos - baseline|":>22}')
    runs, baseline = [], None
    for label, where, setting in RUNS:
        row = {'run': label, 'around': 'sim.step' if where == 'step' else 'Sim creation',
               'steps_per_second': None, 'env_steps_per_second': None, 'max_qpos_difference': None, 'error': None,
               'settings_ignored': None}
        if baseline is None:
            rate, qpos, ignored = timed_run(model, args, where, setting)   # the plain run: errors are not caught
            baseline = qpos
        else:
            try:
                rate, qpos, ignored = timed_run(model, args, where, setting)
            except REFUSED as error:
                row['error'] = f'{type(error).__name__}: {error}'
                print(f'{label:<24} {where:<9} refused: {row["error"]}')
                runs.append(row)
                continue
        difference = float(np.max(np.abs(qpos.astype(np.float64) - baseline.astype(np.float64))))
        row.update(steps_per_second=rate, env_steps_per_second=rate * args.nenv, max_qpos_difference=difference,
                   settings_ignored=None if ignored is None else str(ignored))
        print(f'{label:<24} {where:<9} {rate:10.1f} {rate * args.nenv:12.1f} {difference:22.3g}')
        if ignored is not None:
            print(f'{"":<24} dropped: {ignored}')
        runs.append(row)

    summary = dict(
        example='speed/speed_settings.py', device=args.device, nenv=args.nenv, steps=args.steps,
        model='boxstack, islands off', iterations=args.iterations, runs=runs,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
