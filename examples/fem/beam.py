"""A voxel FEM beam held at one end sags under gravity; the tables add_deformable made and the tip sag are printed.

One ``scene.add_deformable("fem", ...)`` call splits a box into tetrahedra (six per voxel), builds the mesh,
the material table and the initial state of the tetrahedral step, and fixes the nodes the ``pin`` selector
picks. The example then reads those tables back from the FEM solver, builds the same tables by hand with
``nd.fem_tables`` to show they are public, and follows the tip of the beam as it swings about its sagged
shape.

What main() does:

1. Build a scene with one beam (``nd.FemElastic``) pinned on its -x face, then the Sim.
2. Read the mesh and the per-node state through ``sim.solver('fem')`` and print their sizes and masses.
3. Build the same nodal masses with ``nd.fem_tables`` and print the largest difference.
4. Run ``--steps`` simulation steps and print the tip sag of environment 0 every 200 steps.
5. Print how far the pinned face moved and the sag of a slender beam of the same size, for comparison.

Outputs go to ``--out``: ``summary.json`` with the mesh sizes, the masses, the tip sag at every printed step,
the movement of the pinned face and the slender beam value.

The elastic FEM step runs on every device; ``--device simulator`` and ``--device trainium`` need the AWS
Neuron toolchain. On those devices the build picks the path by size. At the default ``--resolution`` of 0.05
(192 tetrahedra) the step keeps each environment's tables in one SBUF partition (212,984 bytes), so up to 128
environments share one launch. A finer beam, such as 0.025 (1,536 tetrahedra), does not fit one partition and
takes the wide path: one environment spread over the 128 partitions of a launch, one launch per environment.

``--large`` builds the beam at a voxel edge of 0.4 / 52 m (52 x 13 x 13 voxels: 52,728 tetrahedra and 10,388
nodes) with a step of 1e-4 s, which the finer mesh needs to stay stable. On the simulator and trainium it runs
on the wide path, 153,264 bytes in each partition of its largest stage kernel (up to 73,216 tetrahedra fit).
It overrides ``--resolution``; keep ``--nenv`` small there, since each environment is one launch.

    python examples/fem/beam.py
    python examples/fem/beam.py --resolution 0.025 --steps 4000
    python examples/fem/beam.py --device simulator --nenv 2 --steps 2000
    python examples/fem/beam.py --large --device simulator --nenv 1 --steps 200
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('cpu', 'simulator', 'trainium')

LENGTH, WIDTH, DEPTH = 0.4, 0.1, 0.1     # beam size along x, y, z, m
HEIGHT = 0.5                             # height of the beam axis, m
DT = 5e-4                                # time step, s (explicit step: keep it below edge / sound speed)
LARGE_RESOLUTION = LENGTH / 52           # voxel edge of --large, m: 52 x 13 x 13 voxels, 52,728 tetrahedra
LARGE_DT = 1e-4                          # time step of --large, s: the shortest edge is 7.7 mm
REPORT_EVERY = 200                       # steps between two printed lines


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
    parser.add_argument('--steps', type=int, default=2000, help='simulation steps')
    parser.add_argument('--resolution', type=float, default=0.05,
                        help='voxel edge, m (0.05 or coarser keeps one environment per partition on device)')
    parser.add_argument('--large', action='store_true',
                        help='the large beam: 52,728 tetrahedra at a 1e-4 s step (the wide path on device)')
    parser.add_argument('--out', default='beam_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    resolution, dt = (LARGE_RESOLUTION, LARGE_DT) if args.large else (args.resolution, DT)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. One beam pinned on its -x face, then the Sim.
    material = nd.FemElastic(youngs_modulus=1e6, poisson_ratio=0.3, density=1000.0)
    scene = ns.Scene(dt=dt)
    beam = scene.add_deformable(
        'fem', nd.Box((LENGTH, WIDTH, DEPTH)), name='beam', material=material,
        pos=(0.0, 0.0, HEIGHT), resolution=resolution,
        pin=lambda points: points[:, 0] < points[:, 0].min() + 1e-6)     # the nodes of the -x face
    rest = beam.rest_positions
    tip = rest[:, 0] > rest[:, 0].max() - 1e-6                           # the nodes of the +x face

    sim = scene.build(nenv=args.nenv, device=args.device)

    # 2. The tables add_deformable built: the mesh with its material rows, and the per-node state.
    fem = sim.solver('fem')
    mesh = fem.options.mesh
    print(f'mesh: {mesh.nnode} nodes, {mesh.ntet} tetrahedra, {mesh.nmaterial} material row(s); '
          f'lame_lambda {float(mesh.lame_lambda[0]):.4g} Pa, lame_mu {float(mesh.lame_mu[0]):.4g} Pa')
    if fem.options.partitions:                                           # set by the build for a large mesh
        print(f'wide path: one environment over {fem.options.partitions} SBUF partitions, one launch per '
              'environment')
    state = fem.read('nodal_mass', 'inv_mass', 'fixed', env_ids=[0])
    mass = float(state['nodal_mass'][0].sum())
    fixed = state['fixed'][0]
    print(f'state: total nodal mass {mass:.4f} kg (density x volume = '
          f'{material.density * LENGTH * WIDTH * DEPTH:.4f} kg), {int(fixed.sum())} fixed nodes '
          f'with inverse mass {float(np.abs(state["inv_mass"][0][fixed]).max()):g}')

    # 3. The same tables from the handle's arrays, through the public helper.
    _, hand = nd.fem_tables(rest, beam.tets, material, nenv=1, dtype=sim.dtype, fixed=beam.pinned, dt=dt)
    gap = float(np.abs(hand.nodal_mass[0] - state['nodal_mass'][0]).max())
    print(f'nd.fem_tables gives the same nodal masses (largest difference {gap:.2e} kg)')

    # 4. Follow the tip. The beam starts straight and at rest and has no material damping, so it swings
    #    about its sagged shape: the deepest point of a swing is about twice the static sag.
    printed, sags = [], []
    done = 0
    while True:
        sag = rest[tip, 2].mean() - beam.get_positions()[:, tip, 2].mean(axis=1)   # (nenv,), m
        printed.append(done)
        sags.append(float(sag[0]))
        print(f'step {done:5d}  t {done * dt:5.2f} s  tip sag {1000 * sag[0]:7.2f} mm')
        if done == args.steps:
            break
        chunk = min(REPORT_EVERY, args.steps - done)
        sim.step(chunk)
        done += chunk

    # 5. How far the pinned face moved, and the sag of a slender beam of the same size.
    held = float(np.abs(beam.get_positions()[:, beam.pinned] - rest[beam.pinned]).max())
    print(f'largest printed tip sag {1000 * max(sags):.2f} mm (static sag about half of the deepest swing); '
          f'the pinned face moved {held:.1e} m')

    # A slender cantilever sags w L^4 / (8 E I). Linear tetrahedra are stiff in bending, so a
    # coarse voxel beam sags less; a smaller --resolution comes closer.
    load = material.density * 9.81 * WIDTH * DEPTH                      # weight per length, N/m
    second_moment = WIDTH * DEPTH ** 3 / 12                              # m^4
    slender = load * LENGTH ** 4 / (8 * material.youngs_modulus * second_moment)
    print(f'slender beam formula: {1000 * slender:.2f} mm')

    summary = dict(example='fem/beam.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   resolution=resolution, nodes=int(mesh.nnode), tetrahedra=int(mesh.ntet),
                   nodal_mass_kg=mass, fixed_nodes=int(fixed.sum()), fem_tables_mass_gap_kg=gap,
                   printed_steps=printed, tip_sag_m=sags, largest_tip_sag_m=max(sags), pinned_moved_m=held,
                   slender_beam_sag_m=slender)
    if args.large:
        summary.update(large=True, dt=dt, partitions=fem.options.partitions or 1)
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
