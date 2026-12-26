"""Quick start through the public interface only: a batch of humanoids, their state and an operator.

What main() does:

1. Load the shipped humanoid as a batch of ``--nenv`` environments on the chosen device (``ns.Sim``).
2. Write small random controls and run ``--steps`` simulation steps.
3. Read ``qpos`` and ``qvel`` of environment 0, reset the last environment to its start pose, and read
   the per-environment status flags of the last step.
4. Export the world poses of every body with their names (``ns.render.export_pose``).
5. Look up the declaration of the ``kinematics`` operator (``ns.ops.get``; this imports no kernel code).

Outputs go to ``--out``: ``summary.json`` with the ``qpos`` and ``qvel`` of environment 0, the flags, the
number of bodies and their names, and the operator line.

    python examples/quick_start.py
    python examples/quick_start.py --device simulator --nenv 8 --steps 100
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')


def plain(value):
    """``value`` with NumPy arrays and scalars turned into lists and numbers, for JSON."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=50, help='simulation steps')
    parser.add_argument('--out', default='quick_start_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1-2. A batch of humanoids, small random controls, a few steps.
    sim = ns.Sim(ns.asset('humanoid'), nenv=args.nenv, device=args.device)
    print(sim)
    ctrl = sim.read('ctrl')['ctrl']                       # (nenv, nu), the dtype Sim.write expects
    rng = np.random.default_rng(0)
    sim.write(ctrl=rng.uniform(-0.1, 0.1, ctrl.shape).astype(ctrl.dtype))
    sim.step(args.steps)

    # 3. State, a reset and the status flags.
    state = sim.read('qpos', 'qvel', env_ids=[0])
    print('qpos of environment 0:', np.round(state['qpos'][0, :7], 4))
    last = args.nenv - 1
    sim.reset(env_ids=[last])                             # the last environment starts again from qpos0
    flags = sim.flags()
    print('flags:', flags)

    # 4. World poses of bodies, geoms and cameras, with their names.
    poses = ns.render.export_pose(sim)
    print('bodies:', len(poses.body_names), 'body positions:', poses.xpos.shape)

    # 5. An operator declaration.
    op = ns.ops.get('kinematics')
    line = f'kinematics: {op.summary} ({op.status})'
    print(line)

    summary = dict(example='quick_start.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   qpos_env0=np.asarray(state['qpos'][0], dtype=np.float64).tolist(),
                   qvel_env0=np.asarray(state['qvel'][0], dtype=np.float64).tolist(),
                   reset_env=last, flags=plain(flags), bodies=len(poses.body_names),
                   body_names=list(poses.body_names), operator=line)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
