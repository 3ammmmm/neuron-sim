"""A position-based (PBD) elastic bar held at one end sags under gravity; the tip sag is printed every 50 steps.

One ``scene.add_deformable("pbd", ...)`` call splits a box into tetrahedra (six per voxel), gives every node
a quarter of the mass of each tetrahedron it belongs to, adds one distance row along every tetrahedron edge
and fixes the nodes the ``pin`` selector picks. Each step moves the nodes under gravity and then projects the
rows ``iterations`` times; ``stretch_compliance`` makes each row a soft spring instead of a rigid rod.

What main() does:

1. Build a scene with one bar (``nd.PbdElastic``) pinned on its -x face, then the Sim.
2. Run ``--steps`` simulation steps and print the tip sag of environment 0 every 50 steps.
3. Print how far the pinned face moved and how much the environments differ.

Outputs go to ``--out``: ``summary.json`` with the tip sag at every printed step, the movement of the pinned
face and the spread between environments.

PBD bodies have no contact: no ground, no rigid bodies, no self-collision. The sag of a PBD bar depends on
the compliance, the number of projection rounds and the time step together, so it is not the sag of an
elastic beam with a Young's modulus; ``examples/fem/beam.py`` sags the same kind of bar with finite
elements. The PBD step runs on every device; ``--device simulator`` and ``--device trainium`` need the AWS
Neuron toolchain.

    python examples/pbd/elastic_bar.py
    python examples/pbd/elastic_bar.py --device simulator --nenv 8 --steps 1000
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('cpu', 'simulator', 'trainium')

LENGTH, WIDTH, DEPTH = 0.4, 0.06, 0.06   # bar size along x, y, z, m
HEIGHT = 0.5                             # height of the bar axis, m
RESOLUTION = 0.02                        # voxel edge, m: 20 x 3 x 3 voxels, so the bar keeps its exact size
DT = 1e-3                                # time step, s
REPORT_EVERY = 50                        # steps between two printed lines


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
    parser.add_argument('--steps', type=int, default=500, help='simulation steps')
    parser.add_argument('--out', default='elastic_bar_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. One bar pinned on its -x face, then the Sim. The material is the defaults of PbdElastic, written out:
    #    each edge row is a spring of 1 / compliance = 1e6 N/m, projected 10 times per step in mode 'compliant'.
    material = nd.PbdElastic(density=1000.0, stretch_compliance=1e-6, iterations=10, substeps=1, mode='compliant')
    scene = ns.Scene(dt=DT)
    bar = scene.add_deformable(
        'pbd', nd.Box((LENGTH, WIDTH, DEPTH)), name='bar', material=material,
        pos=(0.0, 0.0, HEIGHT), resolution=RESOLUTION,
        pin=lambda points: points[:, 0] < points[:, 0].min() + 1e-6)     # the nodes of the -x face
    rest = bar.rest_positions
    tip = rest[:, 0] > rest[:, 0].max() - 1e-6                           # the nodes of the +x face
    mass = material.density * LENGTH * WIDTH * DEPTH
    print(f'{bar.count} nodes, {len(bar.tets)} tetrahedra, {len(bar.edges)} edge rows, '
          f'{int(bar.pinned.sum())} pinned nodes, mass {mass:.3f} kg')

    sim = scene.build(nenv=args.nenv, device=args.device)

    # 2. Step; print the tip sag of environment 0 every REPORT_EVERY steps.
    printed, sags = [], []
    done = 0
    while True:
        sag = rest[tip, 2].mean() - bar.get_positions()[:, tip, 2].mean(axis=1)    # (nenv,), m
        printed.append(done)
        sags.append(float(sag[0]))
        print(f'step {done:5d}  t {done * DT:5.3f} s  tip sag {1000 * sag[0]:7.2f} mm')
        if done == args.steps:
            break
        chunk = min(REPORT_EVERY, args.steps - done)
        sim.step(chunk)
        done += chunk

    # 3. How far the pinned face moved, how much the environments differ, and the summary.
    x = bar.get_positions()
    held = float(np.abs(x[:, bar.pinned] - rest[bar.pinned]).max())
    spread = float(np.abs(x - x[:1]).max())
    print(f'largest printed tip sag {1000 * max(sags):.2f} mm; the pinned face moved {held:.1e} m; '
          f'environments differ by at most {spread:.1e} m')

    summary = dict(example='pbd/elastic_bar.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   nodes=bar.count, tetrahedra=len(bar.tets), edge_rows=len(bar.edges),
                   pinned=int(bar.pinned.sum()), mass_kg=mass, printed_steps=printed, tip_sag_m=sags,
                   largest_tip_sag_m=max(sags), pinned_moved_m=held, environment_spread_m=spread)
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
