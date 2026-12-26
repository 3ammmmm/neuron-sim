"""Save, restore, clone and fork: checkpoints of a humanoid batch, checked step for step.

A batch of shipped humanoids (``ns.Sim(ns.asset('humanoid'))``) starts with its own random joint speeds
per environment, so every row follows its own fall. Each part below runs ``--steps`` steps and compares
two trajectories by their largest absolute ``qpos`` difference, which is printed and stored. The saved-state
docs promise bitwise equal steps after a restore, so the expected differences are 0.

What main() does:

1. File round trip: ``sim.save(out / 'state.bin')``, step (trajectory a), ``sim.restore(...)``, step again
   (trajectory b); a and b are compared.
2. In memory: ``state = sim.get_state()`` (a ``ns.State``: its fields and arrays are printed), step,
   ``sim.set_state(state)``, step again; the two runs are compared.
3. Clone: ``sim.clone([0], [1])`` copies environment 0 onto environment 1; right after it, and after more
   steps, the two rows are compared. This needs ``--nenv 2`` or more; with one environment the part is
   skipped and says so.
4. Fork: ``sim.fork(out / 'state.bin')`` and ``ns.load(out / 'state.bin', like=sim)`` make two new,
   independent Sims from the saved point of part 1. Both are stepped and compared with trajectory a, and
   ``sim`` itself is checked to be unchanged by them.
5. Labels: ``sim.save(path, labels=...)`` gives every row a stable identity. ``sim.restore(path,
   labels=<reversed>, selected=<even rows>)`` restores only the even rows, each from the saved row whose
   identity it is given (here the mirror row); the odd rows keep their state.
6. What a restore needs: a Sim of another model (the shipped ``boxstack``) refuses the file with
   ``ns.errors.StateError``; the message is printed.
7. Reset counts: ``sim.reset_counts()`` is how many times each row was reset (the reset made when the Sim
   was built counts, so a new Sim reads 1), the ``episodes`` a reset policy sees. Row 0 is reset; then the
   file of part 1 is restored, which keeps the counts of ``sim``, and ``sim.fork`` of the same file copies
   them. The counts are printed at each stage.

Restoring needs a Sim built from the same model, with the same dtype and the same attached Options: the
file holds a digest of these, not the model. The reset counts that reset policies see (``ns.reset``) are not
saved: ``restore`` and ``set_state`` keep the counts of the Sim they restore into, and ``fork`` and
``ns.load`` copy those of the Sim they are called on (part 7 shows it). Saved states work on all three
devices.

Outputs go to ``--out``: the two state files and ``summary.json`` (every difference above).

    python examples/state/save_restore_fork.py
    python examples/state/save_restore_fork.py --device simulator --nenv 8 --steps 200
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
START_SPEED = 0.5        # standard deviation of the random start joint speeds (rad/s and m/s)


def largest_difference(first, second):
    """Largest absolute difference of two arrays, as a float (NaN stays NaN)."""
    return float(np.max(np.abs(np.asarray(first, np.float64) - np.asarray(second, np.float64))))


def qpos(sim):
    """The ``(nenv, nq)`` joint positions of every environment."""
    return sim.read('qpos')['qpos']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments (clone needs 2 or more)')
    parser.add_argument('--steps', type=int, default=100,
                        help='simulation steps of every compared run (5 ms each)')
    parser.add_argument('--out', default='save_restore_fork_out', help='folder for the state files and summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    skipped = []

    # A humanoid batch; every environment gets its own random start joint speeds.
    sim = ns.Sim(ns.asset('humanoid'), nenv=args.nenv, device=args.device)
    print(sim)
    shape = sim.read('qvel')['qvel'].shape
    speeds = np.random.default_rng(0).normal(0.0, START_SPEED, shape).astype(sim.dtype)
    sim.write(qvel=speeds)

    # 1. Save to a file, step, restore, step again: the two trajectories match.
    path = out / 'state.bin'
    sim.save(path)
    sim.step(args.steps)
    trajectory_a = qpos(sim)
    sim.restore(path)
    sim.step(args.steps)
    restore_difference = largest_difference(trajectory_a, qpos(sim))
    print(f'1. save / restore: largest qpos difference after {args.steps} steps: {restore_difference:.3g}')

    # 2. The same in memory with a State.
    state = sim.get_state()
    print(f'2. {state!r}, fields: {", ".join(state.fields)}; qpos {state["qpos"].shape}')
    sim.step(args.steps)
    run_c = qpos(sim)
    sim.set_state(state)
    sim.step(args.steps)
    set_state_difference = largest_difference(run_c, qpos(sim))
    print(f'   get_state / set_state: largest qpos difference: {set_state_difference:.3g}')

    # 3. Clone environment 0 onto environment 1 (needs two environments).
    clone = None
    if args.nenv >= 2:
        sim.clone([0], [1])
        rows = sim.read('qpos', 'qvel', env_ids=[0, 1])
        copied = max(largest_difference(rows[name][0], rows[name][1]) for name in ('qpos', 'qvel'))
        sim.step(args.steps)
        after = qpos(sim)
        stepped = largest_difference(after[0], after[1])
        clone = {'copy_max_difference': copied, 'trajectory_max_difference': stepped}
        print(f'3. clone 0 -> 1: rows differ by {copied:.3g} after the copy and {stepped:.3g} after '
              f'{args.steps} more steps')
    else:
        skipped.append('clone')
        print('3. clone: needs --nenv 2 or more; skipped')

    # 4. Fork and ns.load: new, independent Sims from the file of part 1; sim does not change.
    before = qpos(sim)
    forked = sim.fork(path)
    loaded = ns.load(path, like=sim)
    forked.step(args.steps)
    loaded.step(args.steps)
    fork_difference = largest_difference(trajectory_a, qpos(forked))
    load_difference = largest_difference(trajectory_a, qpos(loaded))
    unchanged = largest_difference(before, qpos(sim))
    print(f'4. fork: {fork_difference:.3g} from trajectory a; ns.load: {load_difference:.3g}; '
          f'sim moved by {unchanged:.3g}')

    # 5. Labels and a selection: restore the even rows, each from its mirror row of the file.
    labels = 100 + np.arange(args.nenv)
    labeled = out / 'state_labeled.bin'
    sim.save(labeled, labels=labels)
    saved = qpos(sim)
    sim.step(args.steps)
    moved = qpos(sim)
    selected = np.arange(args.nenv) % 2 == 0
    sim.restore(labeled, labels=labels[::-1].copy(), selected=selected)
    expected = np.where(selected[:, None], saved[::-1], moved)
    labels_difference = largest_difference(expected, qpos(sim))
    print(f'5. labels: restored rows {np.flatnonzero(selected).tolist()} from rows '
          f'{(args.nenv - 1 - np.flatnonzero(selected)).tolist()}; largest difference from the expected '
          f'state: {labels_difference:.3g}')

    # 6. A restore needs the same model, dtype and Options: another model refuses the file.
    other = ns.Sim(ns.asset('boxstack'), nenv=args.nenv, device=args.device)
    try:
        other.restore(path)
        refusal = None
        print('6. another model: the file was accepted')
    except ns.errors.StateError as error:
        refusal = f'{type(error).__name__}: {error}'
        print(f'6. another model: {refusal}')

    # 7. Reset counts are not part of a saved state.
    counts = {'before': sim.reset_counts().tolist()}
    sim.reset([0])
    counts['after_reset_of_row_0'] = sim.reset_counts().tolist()
    sim.restore(path)
    counts['after_restore'] = sim.reset_counts().tolist()
    counts['fork'] = sim.fork(path).reset_counts().tolist()
    print(f'7. reset counts: {counts["before"]}; after resetting row 0 {counts["after_reset_of_row_0"]}; after '
          f'restoring the file {counts["after_restore"]}; in a fork {counts["fork"]}')

    summary = dict(
        example='state/save_restore_fork.py', device=args.device, nenv=args.nenv, steps=args.steps,
        restore_max_difference=restore_difference, set_state_max_difference=set_state_difference,
        clone=clone, fork_max_difference=fork_difference, load_max_difference=load_difference,
        original_unchanged_max_difference=unchanged,
        labels={'labels': labels.tolist(), 'restored_rows': np.flatnonzero(selected).tolist(),
                'max_difference': labels_difference},
        state_fields=list(state.fields), other_model_refusal=refusal, reset_counts=counts, skipped=skipped,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
