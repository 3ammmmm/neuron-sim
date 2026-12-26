"""An elastic MPM jelly cube falls on the ground; its centroid height is printed every 50 steps.

One ``scene.add_deformable("mpm", ...)`` call fills the cube with particles, lays out the MPM grid over the
given domain and turns the ground plane into a boundary of the grid. Each environment drops the cube with a
different downward speed, set through the handle, so the batch shows ``--nenv`` different landings.

What main() does:

1. Build a scene with a ground plane and one jelly cube (``nd.MpmElastic``), then the Sim.
2. Give environment ``i`` a start speed between 0 and 1 m/s downwards (``jelly.set_velocities``).
3. Run ``--steps`` simulation steps and print the centroid height of every environment every 50 steps.
4. Print the lowest particle over all environments.

Outputs go to ``--out``: ``summary.json`` with the start speeds, the centroid heights at every printed step
and the lowest particle.

The example runs on cpu, simulator and trainium. On the simulator and trainium a scene whose elastic MPM step
fits one SBUF partition (212,984 bytes) keeps each environment in one partition, 128 environments per launch.
So there the cube is sampled at 0.04 m (125 particles) on a tighter 7 x 7 x 9 node grid, whose step needs
85,820 bytes per environment (40 % of the partition); on cpu it is sampled at 0.02 m (1,000 particles) on a
23 x 23 x 23 grid (12,167 nodes). The coarse cube spans only 2.5 grid cells, so expect a rougher landing than
on cpu.

``--large`` drops a finer cube on every device instead: 8,000 particles at 0.01 m on a 19 x 19 x 27 node grid.
On the simulator and trainium that scene does not fit one partition, so the build spreads each environment
over the 128 partitions of a NeuronCore (70,040 bytes in each, 33 %), one environment per launch, with the
particle-grid exchange on the matrix engine. Expect a step to take far longer than the small cube's. This path
has not yet run on the simulator or a chip.

``--huge`` drops a much finer cube on every device: 97,336 particles (46 per edge) at 0.0044 m on a 40 x 40 x 58
node grid (92,800 nodes). On the simulator and trainium even the spread step would need 809,900 bytes in each
partition, so the build keeps the particles in HBM and streams them through the grid in blocks of 8 particle
rows on two sets of tiles (96,328 bytes in each partition; 26,559,997 exchange instructions per step, 873,321 in
the program; about 134 MB of HBM per environment, est., so at most 96 environments per NeuronCore). This path
has not yet run on the simulator or a chip either; on cpu the step is slow at this size.

    python examples/mpm/jelly_on_ground.py
    python examples/mpm/jelly_on_ground.py --nenv 8 --steps 1000
    python examples/mpm/jelly_on_ground.py --device simulator --nenv 8 --steps 1000
    python examples/mpm/jelly_on_ground.py --device simulator --large --nenv 1 --steps 100
    python examples/mpm/jelly_on_ground.py --device simulator --huge --nenv 1 --steps 10
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('cpu', 'simulator', 'trainium')

EDGE = 0.2             # cube edge, m
DROP = 0.3             # start height of the cube centre, m
SPACING = 0.02         # particle spacing on cpu, m (the grid spacing is twice this)
DOMAIN = ((-0.4, -0.4, 0.0), (0.4, 0.4, 0.8))           # the grid box on cpu; its floor lies on the ground
# On simulator and trainium one environment's particles and grid must fit one SBUF partition (212,984 bytes):
DEVICE_SPACING = 0.04  # 125 particles, grid spacing 0.08 m
DEVICE_DOMAIN = ((-0.16, -0.16, 0.0), (0.16, 0.16, 0.48))  # 4 x 4 x 6 cells: a 7 x 7 x 9 node grid
# --large, every device: 20 x 20 x 20 particles; on simulator and trainium spread over the 128 partitions of a core.
LARGE_SPACING = 0.01   # 8,000 particles, grid spacing 0.02 m
LARGE_DOMAIN = DEVICE_DOMAIN                                # 16 x 16 x 24 cells: a 19 x 19 x 27 node grid
# --huge, every device: 46 x 46 x 46 particles; on simulator and trainium the particles stream from HBM.
HUGE_SPACING = 0.0044  # 97,336 particles, grid spacing 0.0088 m
HUGE_DOMAIN = DEVICE_DOMAIN                                 # 37 x 37 x 55 cells: a 40 x 40 x 58 node grid
DT = 1e-3              # time step, s
REPORT_EVERY = 50      # steps between two printed lines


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
    parser.add_argument('--out', default='jelly_on_ground_out', help='folder for summary.json')
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--large', action='store_true',
                      help='a fine cube of 8,000 particles (spread over 128 partitions on simulator and trainium)')
    size.add_argument('--huge', action='store_true',
                      help='a cube of 97,336 particles (streamed from HBM on simulator and trainium)')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The ground, one jelly cube filled with particles over its MPM grid, then the Sim. The device size is
    #    coarser and its grid box tighter, so that one environment fits one SBUF partition; --large does not fit
    #    one, and the build spreads each environment over a whole core; --huge does not fit a core either, and the
    #    build streams its particles from HBM.
    if args.huge:
        spacing, domain = HUGE_SPACING, HUGE_DOMAIN
    elif args.large:
        spacing, domain = LARGE_SPACING, LARGE_DOMAIN
    else:
        spacing, domain = (SPACING, DOMAIN) if args.device == 'cpu' else (DEVICE_SPACING, DEVICE_DOMAIN)
    scene = ns.Scene(dt=DT)
    scene.add_plane(friction=0.5)                               # the ground, z = 0
    jelly = scene.add_deformable(
        'mpm', nd.Box((EDGE, EDGE, EDGE)), name='jelly',
        material=nd.MpmElastic(youngs_modulus=1e5, poisson_ratio=0.2, density=1000.0),
        pos=(0.0, 0.0, DROP), resolution=spacing, domain=domain)
    mass = jelly.material.density * EDGE ** 3
    print(f'{jelly.count} particles at {spacing} m spacing, mass {mass:.2f} kg')

    sim = scene.build(nenv=args.nenv, device=args.device)
    assert sim.entity('jelly') is jelly                         # the scene and the Sim share one handle

    # 2. Environment i starts with a downward speed between 0 and 1 m/s.
    speeds = np.linspace(0.0, 1.0, args.nenv)
    velocity = np.zeros((args.nenv, jelly.count, 3))
    velocity[:, :, 2] = -speeds[:, None]
    jelly.set_velocities(velocity)

    rest = EDGE / 2                                             # centroid height of the cube resting undeformed
    print(f'start speeds (m/s): {np.round(speeds, 2)}; a cube at rest on the ground has its centroid near '
          f'{rest:.2f} m')
    # 3. Step and print the centroid height of every environment every REPORT_EVERY steps.
    printed, heights = [], []
    done = 0
    while True:
        height = jelly.get_pos()[:, 2]                          # (nenv,) centroid height, m
        printed.append(done)
        heights.append(height)
        print(f'step {done:5d}  centroid z (m): {np.array2string(height, precision=3)}')
        if done == args.steps:
            break
        chunk = min(REPORT_EVERY, args.steps - done)
        sim.step(chunk)
        done += chunk

    # 4. The lowest particle over all environments, and the summary.
    lowest = float(jelly.get_positions()[..., 2].min())
    print(f'lowest particle over all environments: {lowest:.4f} m (the grid lets it sink about one cell)')

    summary = dict(example='mpm/jelly_on_ground.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   large=args.large, huge=args.huge, particles=jelly.count, particle_spacing=spacing, mass_kg=mass,
                   start_speeds=speeds, resting_centroid_z=rest, printed_steps=printed, centroid_z=heights,
                   lowest_particle_z=lowest)
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
