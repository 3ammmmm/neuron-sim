"""A column of SPH liquid collapses in a box (a dam break); the liquid front and the centroid are printed.

One ``scene.add_deformable("sph", ...)`` call fills a block with particles, gives each the mass of the volume
it stands for, and samples the five faces of the container box (``walls='box'``: the floor and four sides,
open at the top) as boundary samples that push the liquid back. The block starts against the -x wall and at
rest; gravity pulls it down and the liquid runs along the floor towards the +x wall.

What main() does:

1. Build a scene with one liquid block (``nd.SphLiquid``) in a box container, then the Sim.
2. Run ``--steps`` simulation steps and print every 100 steps the liquid front (the largest particle x) and
   the centroid height of environment 0, and the number of particles outside the box over every
   environment (it stays 0).
3. Print how much the environments differ (they all start the same).

Outputs go to ``--out``: ``summary.json`` with the front and centroid curves of environment 0 and the
largest number of particles found outside the box.

The example runs on cpu, the simulator and trainium, in three sizes (``--scene``):

- ``full`` (the cpu default): a column of 432 particles in a narrow tank with 1,390 boundary samples.
- ``small`` (the simulator and trainium default): a 2 x 2 x 2 column of 8 particles in a 0.10 x 0.04 x 0.06 m
  box with 52 boundary samples. Today's SPH step keeps each environment's particles, particle pairs and boundary
  pairs in one SBUF partition (212,984 bytes); this scene needs 98,940 bytes per environment on the simulator
  and 107,228 on trainium, about half of the partition, so it runs on that step.
- ``large``: a 2.0 x 1.0 x 0.24 m column of 60,000 particles (100 x 50 x 12) in a 3.0 x 1.0 x 0.4 m tank with
  about 15,500 boundary samples.

A scene whose all-pairs step does not fit (``full`` and ``large`` on the simulator and trainium, ``large`` on cpu)
takes the cell-sorted SPH step: the build sorts the particles and boundary samples by cell, keeps a padded
neighbour list per particle and, on the simulator and trainium, spreads one environment over the 128 partitions
of a launch (docs/topics/sph.md, "Large scenes"). The build picks the step by size; ``large`` asks for the
cell-sorted step by name (``step='cell-sorted'``), so cpu takes it without the warning it gives when a scene
grows past the all-pairs step there. ``large`` is slow on cpu (tens of seconds of NumPy per hundred steps);
``--steps 200`` shows the front leaving the wall.
The step is explicit: the time step stays below a quarter of the support radius over the sound speed (the
stability bound of the SPH step budget query).

    python examples/sph/liquid_in_box.py
    python examples/sph/liquid_in_box.py --nenv 8 --steps 1200
    python examples/sph/liquid_in_box.py --device simulator --nenv 8 --steps 400
    python examples/sph/liquid_in_box.py --scene large --nenv 1 --steps 200
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('cpu', 'simulator', 'trainium')

SPACING = 0.02                            # particle spacing, m; the support radius is 2 x this (smoothing 2)
# Liquid block (along x, y, z, m) and container (m, open at the top) of each size. 'full' is the cpu default:
# 6 x 6 x 12 = 432 particles in a narrow tank with 1,390 boundary samples. 'small' is the simulator and
# trainium default: 2 x 2 x 2 = 8 particles in a box with 52 boundary samples, whose SPH step fits one SBUF
# partition per environment with room to spare. 'large': 100 x 50 x 12 = 60,000 particles in a 3 m tank,
# on the cell-sorted step on every device.
SCENES = {
    'full': ((0.12, 0.12, 0.24), ((-0.25, -0.06, 0.0), (0.25, 0.06, 0.4))),
    'small': ((0.04, 0.04, 0.04), ((-0.05, -0.02, 0.0), (0.05, 0.02, 0.06))),
    'large': ((2.0, 1.0, 0.24), ((-1.5, -0.5, 0.0), (1.5, 0.5, 0.4))),
}
DEFAULT_SCENE = {'cpu': 'full', 'simulator': 'small', 'trainium': 'small'}
# The default stiffness (1e4 m^2/s^2, a sound speed of 100 m/s) would need a time step below 1e-4 s here. A
# weakly compressible liquid only needs a sound speed about ten times the fastest flow: the front of a 0.24 m
# column runs at about 2 sqrt(g H) = 3 m/s, so 400 m^2/s^2 (20 m/s) is enough and keeps the hydrostatic
# compression (rho g H / k) below 1 %.
STIFFNESS = 400.0                         # m^2/s^2, the k of p = k (rho - rho0)
VISCOSITY = 0.2                           # Pa s, damps particle noise at this coarse spacing
DT = 2.5e-4                               # s; the acoustic bound 0.25 h / (c + v) is about 4e-4 s here
REPORT_EVERY = 100                        # steps between two printed lines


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
    parser.add_argument('--nenv', type=int, default=2, help='number of environments')
    parser.add_argument('--steps', type=int, default=800, help='simulation steps')
    parser.add_argument('--scene', choices=tuple(SCENES), default=None,
                        help='scene size (default: full on cpu, small on simulator and trainium; large: 60,000 '
                             'particles on the cell-sorted step)')
    parser.add_argument('--out', default='liquid_in_box_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    size = args.scene or DEFAULT_SCENE[args.device]
    column, box = SCENES[size]
    start = (box[0][0] + column[0] / 2, 0.0, column[2] / 2)   # block centre: against the -x wall, on the floor
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. One liquid block against the -x wall of a box container, then the Sim.
    material = nd.SphLiquid(rest_density=1000.0, stiffness=STIFFNESS, viscosity=VISCOSITY)
    scene = ns.Scene(dt=DT)
    # 'large' names the cell-sorted step; the other sizes let the build pick it by size (step=None).
    water = scene.add_deformable(
        'sph', nd.Box(column), name='water', material=material, pos=start, resolution=SPACING,
        domain=box, walls='box', step='cell-sorted' if size == 'large' else None)
    mass = material.rest_density * SPACING ** 3 * water.count
    print(f'{size} scene: {water.count} particles, mass {mass:.3f} kg; the box spans x {box[0][0]} to '
          f'{box[1][0]} m')

    scene.build(nenv=args.nenv, device=args.device)

    # 2. Step; print the front, the centroid of environment 0 and the particles outside the box.
    lower, upper = np.asarray(box[0]), np.asarray(box[1])
    printed, fronts, centroids, outside = [], [], [], []
    done = 0
    while True:
        x = water.get_positions()                               # (nenv, count, 3)
        front = float(x[0, :, 0].max())
        centroid = float(water.get_pos()[0, 2])
        # The box is open at the top: a splash above it is still inside.
        sides = np.any((x[..., :2] < lower[:2]) | (x[..., :2] > upper[:2]), axis=-1)
        away = int(np.count_nonzero(sides | (x[..., 2] < lower[2])))      # over every environment
        printed.append(done)
        fronts.append(front)
        centroids.append(centroid)
        outside.append(away)
        print(f'step {done:5d}  t {done * DT:5.3f} s  front x {front:+.3f} m  centroid z {centroid:.3f} m  '
              f'outside the box {away}')
        if done == args.steps:
            break
        chunk = min(REPORT_EVERY, args.steps - done)
        water.advance(chunk)
        done += chunk

    # 3. How much the environments differ (they all start the same), and the summary.
    x = water.get_positions()
    spread = float(np.abs(x - x[:1]).max())
    print(f'the front moved {fronts[-1] - fronts[0]:.3f} m; environments differ by at most {spread:.1e} m')

    summary = dict(example='sph/liquid_in_box.py', device=args.device, scene=size, nenv=args.nenv,
                   steps=args.steps, particles=water.count, mass_kg=mass, stiffness=STIFFNESS,
                   viscosity=VISCOSITY, dt=DT,
                   printed_steps=printed, front_x=fronts, centroid_z=centroids, outside_box=outside,
                   largest_outside_box=max(outside), environment_spread_m=spread)
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
