"""Solvers and constraints: one box stack under three solver settings, and a chain held by soft or stiff joints.

Part 1, solvers. The shipped ``boxstack`` model (three stacked boxes and a loose box that tumbles against
them; its file asks for Newton with 50 iterations and keeps MuJoCo's default islands on) is run three ways
with ``ns.Sim``:

- ``model``: the model's own setting, no option: Newton solved island by island;
- ``newton``: ``ns.solver.Options(method='newton')`` on the model with islands switched off;
- ``cg``: ``ns.solver.Options(method='cg')``, the conjugate-gradient solver, on the model with islands
  switched off.

``method`` only changes the solver type of the model, which every device runs; the island flag stays the
model's. CG runs only with islands off (with islands on the step plan refuses it), so the ``newton`` and
``cg`` runs load the model as a ``mujoco.MjModel`` with ``mujoco.mjtDisableBit.mjDSBL_ISLAND`` set, which
also makes those two runs compare like with like. Every environment pushes the loose box towards the stack
with its own speed. ``sim.warmup()`` runs one step and puts the state back
before the clock starts (on trainium that step compiles the step program). Printed per run: the height of the top box
(``box2``) per environment after ``--steps`` steps, and steps per second.

Part 2, constraints. A model written below as MJCF text: three rods joined end to end by ``connect``
equalities, the first hanging from a fixed point in the world, and a block joined rigidly to the last rod
by a ``weld``. The chain starts straight and level and swings down under gravity. The same model is built
twice, with every equality's ``solref`` (time constant, damping ratio) set stiff or soft. A connect holds
two sites together and a weld holds two site frames together; how far a joint has drifted is read every
10 steps with ``sim.query('equality_violation')``. It returns, per environment and equality in model order,
``position`` (the distance between the two sites, m), ``rotation`` (for a weld, ``|sin(angle / 2)|`` of the
turn between the two frames, times the weld's ``torquescale``; 0 for a connect) and ``rows`` (the solver
rows found; 0 when the equality is off). The values belong to the frame the solver last solved: the start
of the last step. The soft setting lets the joints stretch visibly; the stiff one holds them much closer.
Every environment gives the block its own sideways push.

``summary.json``: per solver run the top-box heights and the rate; per ``solref`` the largest drift of the
connect and weld joints over the run, the largest weld rotation and the final drift of every joint.

Run it:

    python examples/solver/constraints_and_solvers.py
    python examples/solver/constraints_and_solvers.py --device simulator --nenv 8 --steps 600
"""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
# (label, method, islands off): CG needs islands off; the Newton run matches it.
SOLVERS = (('model', None, False), ('newton', 'newton', True), ('cg', 'cg', True))
LOOSE_PUSH = 0.5             # largest push of the loose box towards the stack (m/s), last environment
BLOCK_PUSH = 0.3             # largest sideways push of the block (m/s), last environment
CHECK_EVERY = 10             # steps between two drift readings
# solref (time constant in s, damping ratio). 0.004 s is the stiffest the model's 0.002 s step allows
# (MuJoCo keeps the time constant at two steps or more); 0.05 s lets the joints stretch.
SOLREFS = {'stiff': (0.004, 1.0), 'soft': (0.05, 1.0)}

# Three 0.2 m rods and a 0.5 kg block, no contacts (contype and conaffinity 0). The rods lie along +x
# from the anchor; each site pair of an equality starts at the same point. SOLREF is replaced per build.
CHAIN = """<mujoco model="chain">
  <option timestep="0.002"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <site name="anchor" pos="0 0 1.2"/>
    <body name="rod1" pos="0 0 1.2">
      <freejoint/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.2"/>
      <site name="rod1_head" pos="0 0 0"/>
      <site name="rod1_tail" pos="0.2 0 0"/>
    </body>
    <body name="rod2" pos="0.2 0 1.2">
      <freejoint/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.2"/>
      <site name="rod2_head" pos="0 0 0"/>
      <site name="rod2_tail" pos="0.2 0 0"/>
    </body>
    <body name="rod3" pos="0.4 0 1.2">
      <freejoint/>
      <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.2"/>
      <site name="rod3_head" pos="0 0 0"/>
      <site name="rod3_tail" pos="0.2 0 0"/>
    </body>
    <body name="block" pos="0.6 0 1.2">
      <freejoint/>
      <geom type="box" pos="0 0 -0.06" size="0.04 0.04 0.04" mass="0.5"/>
      <site name="block_mount" pos="0 0 0"/>
    </body>
  </worldbody>
  <equality>
    <connect name="pin" site1="anchor" site2="rod1_head" solref="SOLREF"/>
    <connect name="link12" site1="rod1_tail" site2="rod2_head" solref="SOLREF"/>
    <connect name="link23" site1="rod2_tail" site2="rod3_head" solref="SOLREF"/>
    <weld name="mount" site1="rod3_tail" site2="block_mount" solref="SOLREF"/>
  </equality>
</mujoco>
"""
# (kind, first site, second site) of every equality, in model order: the order of equality_violation's columns.
JOINTS = (('connect', 'anchor', 'rod1_head'), ('connect', 'rod1_tail', 'rod2_head'),
          ('connect', 'rod2_tail', 'rod3_head'), ('weld', 'rod3_tail', 'block_mount'))


def ramp(nenv, top):
    """``nenv`` values from 0 to ``top``, one per environment (just 0 for a single environment)."""
    return np.linspace(0.0, top, nenv) if nenv > 1 else np.zeros(1)


def capped(model, iterations):
    """``model`` with its solver iterations and line-search steps capped at ``iterations`` (None: as it is).

    The simulator runs every iteration and line-search step in each step, so a quick run there passes a cap.
    """
    if iterations is not None:
        model.opt.iterations = min(model.opt.iterations, iterations)
        model.opt.ls_iterations = min(model.opt.ls_iterations, iterations)
    return model


def box_stack(islands_off, iterations=None):
    """The shipped box stack: its file path as it is, or a ``mujoco.MjModel`` with islands switched off or the
    solver capped."""
    if not islands_off and iterations is None:
        return ns.asset('boxstack')
    model = mujoco.MjModel.from_xml_path(str(ns.asset('boxstack')))
    if islands_off:
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    return capped(model, iterations)


def push_loose_box(sim):
    """Give the loose box of every environment its own speed towards the stack (-x)."""
    loose = sim.entity('loose')
    velocity = np.zeros((sim.nenv, loose.n_dofs))
    velocity[:, 0] = -ramp(sim.nenv, LOOSE_PUSH)      # free joint: linear velocity first, world frame
    loose.set_qvel(velocity)


def run_solvers(args):
    """Part 1: the box stack with each solver setting; return ``{label: result}``."""
    results = {}
    for label, method, islands_off in SOLVERS:
        options = [] if method is None else [ns.solver.Options(method=method)]
        sim = ns.Sim(box_stack(islands_off, args.iterations), nenv=args.nenv, device=args.device, options=options)
        sim.warmup()                     # one step, then the state is put back: on trainium it compiles the step
        push_loose_box(sim)
        start = time.perf_counter()
        sim.step(args.steps)
        elapsed = max(time.perf_counter() - start, 1e-9)
        height = sim.entity('box2').get_pos()[:, 2]
        rate = args.steps / elapsed
        results[label] = {'top_box_height': height.tolist(), 'steps_per_second': rate}
        print(f'solver {label:<6}  top box height (m) {np.round(height, 4)}  {rate:9.1f} steps/s')
    return results


def run_constraints(args):
    """Part 2: the chain with each solref setting; return ``{setting: result}``."""
    results = {}
    for setting, (timeconst, damping) in SOLREFS.items():
        chain = CHAIN.replace('SOLREF', f'{timeconst:g} {damping:g}')
        if args.iterations is not None:
            chain = capped(mujoco.MjModel.from_xml_string(chain), args.iterations)
        sim = ns.Sim(chain, nenv=args.nenv, device=args.device)
        block = sim.entity('block')
        velocity = np.zeros((sim.nenv, block.n_dofs))
        velocity[:, 1] = ramp(sim.nenv, BLOCK_PUSH)
        block.set_qvel(velocity)
        largest = np.zeros(len(JOINTS))
        turned = np.zeros(len(JOINTS))
        done = 0
        while done < args.steps:
            count = min(CHECK_EVERY, args.steps - done)
            sim.step(count)
            done += count
            violation = sim.query('equality_violation')          # each (nenv, number of equalities)
            gaps = np.asarray(violation['position'], dtype=np.float64)
            largest = np.maximum(largest, gaps.max(axis=0))
            turned = np.maximum(turned, np.asarray(violation['rotation'], dtype=np.float64).max(axis=0))
        kinds = np.array([kind for kind, _, _ in JOINTS])
        connect, weld = float(largest[kinds == 'connect'].max()), float(largest[kinds == 'weld'].max())
        rotation = float(turned[kinds == 'weld'].max())
        results[setting] = {
            'solref': [timeconst, damping], 'largest_connect_drift': connect, 'largest_weld_drift': weld,
            'largest_weld_rotation': rotation, 'equality_rows': np.asarray(violation['rows'])[0].tolist(),
            'largest_drift_per_joint': {f'{first}-{second}': float(value)
                                        for (_, first, second), value in zip(JOINTS, largest)},
            'final_drift_per_joint': {f'{first}-{second}': gaps[:, k].tolist()
                                      for k, (_, first, second) in enumerate(JOINTS)},
            'block_height': sim.entity('block').get_pos()[:, 2].tolist(),
        }
        print(f'solref {setting:<5} ({timeconst:g} s, {damping:g})  largest drift: connect {1000 * connect:7.2f} mm'
              f'  weld {1000 * weld:7.2f} mm, weld rotation {rotation:.2e}')
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=300, help='simulation steps of every run (0.002 s each)')
    parser.add_argument('--out', default='constraints_and_solvers_out', help='folder for summary.json')
    parser.add_argument('--iterations', type=int, default=None,
                        help='cap the solver iterations and line-search steps of every model (default: their own)')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    if args.iterations is not None and args.iterations < 1:
        parser.error('--iterations must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print('part 1: the box stack with three solver settings')
    solvers = run_solvers(args)
    print('part 2: a chain of connect joints and a weld, stiff and soft')
    constraints = run_constraints(args)

    summary = dict(
        example='solver/constraints_and_solvers.py', device=args.device, nenv=args.nenv, steps=args.steps,
        iterations=args.iterations, solvers=solvers, constraints=constraints,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
