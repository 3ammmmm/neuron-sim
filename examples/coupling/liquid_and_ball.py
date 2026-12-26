"""A light ball dropped into an SPH pool floats when the liquid is coupled to it and sinks when it is not.

``scene.add_deformable("sph", ..., couple="ball")`` makes the liquid and the named rigid bodies push each
other: the scene samples the ball's surface, the liquid pushes those samples, and the forces go back to the
ball. Without ``couple=`` the liquid meets only the container and the static geoms, and the ball falls
through it as if it were not there.

``couple=`` (SPH) and ``attach=`` (fem, pbd, cloth and cable, see ``examples/tutorials/05_soft_and_rigid.py``)
are the two ways a deformable body meets rigid bodies; the scene builds the ``ns.coupling.Link`` behind them.
The coupled step needs the Euler integrator and no rigid constraints: the coupled scene therefore has no
ground plane (the ball would touch it) and no camera. The pool sits in a box container whose walls hold the
liquid only; the ball is lighter than the liquid, so it floats and never reaches the box floor.

What main() does:

1. Build the coupled scene: a pool (``nd.SphLiquid``) in a box container and a free ball of half the density
   of the liquid just above the surface, with ``couple='ball'``; then the Sim.
2. Run ``--steps`` simulation steps and print every 100 steps the ball height and speed and the liquid
   centroid height of environment 0.
3. With ``--compare`` (the default), do the same in a second scene without ``couple=`` and with a ground
   plane, where the ball falls through the liquid to the ground.

Outputs go to ``--out``: ``summary.json`` with the ball height, ball speed and liquid centroid curves of each
scene.

This example runs on cpu only. The liquid step and the coupled step also have simulator and trainium kernels,
but they keep each environment's particles, particle pairs and boundary pairs in one SBUF partition (212,984
bytes). This pool has 540 particles and its box about 940 boundary samples, so it needs about 49 MB per
environment there, and the build refuses it on those devices. A pool small enough to fit (a few tens of
particles) is too coarse to float a ball; ``examples/sph/liquid_in_box.py`` shows a small device scene.

    python examples/coupling/liquid_and_ball.py
    python examples/coupling/liquid_and_ball.py --nenv 4 --steps 1200 --no-compare
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

# cpu only: the sph-rigid link runs on the all-pairs SPH step, whose pair tables for this pool do not fit one SBUF
# partition on the simulator or trainium; the cell-sorted step that runs larger liquids there does not couple.
DEVICES = ('cpu',)

SPACING = 0.02                            # particle spacing, m; the support radius is 2 x this (smoothing 2)
POOL = (0.3, 0.12, 0.12)                  # liquid block along x, y, z, m: 15 x 6 x 6 = 540 particles
BOX = ((-0.16, -0.07, 0.0), (0.16, 0.07, 0.35))   # the container, m, open at the top
RADIUS = 0.04                             # ball radius, m
BALL_DENSITY = 500.0                      # kg/m^3, half of the liquid: the ball floats half under the surface
BALL_START = (0.0, 0.0, POOL[2] + RADIUS + SPACING)   # just above the surface, m
# A softer liquid than the default (1e4 m^2/s^2, a sound speed of 100 m/s, which would need a time step below
# 1e-4 s): 400 m^2/s^2 gives a sound speed of 20 m/s, more than twenty times the speed of the ball (about
# 0.6 m/s when it meets the surface) and of the ripples it makes, which keeps the liquid nearly incompressible
# (the hydrostatic compression rho g H / k of this 0.12 m pool is 0.3 %).
STIFFNESS = 400.0                         # m^2/s^2, the k of p = k (rho - rho0)
VISCOSITY = 0.2                           # Pa s, damps particle noise at this coarse spacing
DT = 2.5e-4                               # s; the acoustic bound 0.25 h / (c + v) is about 5e-4 s here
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


def run(coupled, args):
    """Build one scene, step it ``args.steps`` times and return the curves of environment 0."""
    scene = ns.Scene(dt=DT, integrator='euler')
    if not coupled:
        scene.add_plane()                                       # the ground under the box, z = 0
    ball = scene.add_sphere(RADIUS, name='ball', pos=BALL_START, density=BALL_DENSITY)
    water = scene.add_deformable(
        'sph', nd.Box(POOL), name='water',
        material=nd.SphLiquid(rest_density=1000.0, stiffness=STIFFNESS, viscosity=VISCOSITY),
        pos=(0.0, 0.0, POOL[2] / 2), resolution=SPACING, domain=BOX, walls='box',
        couple='ball' if coupled else None)
    scene.build(nenv=args.nenv, device=args.device)

    label = 'coupled' if coupled else 'not coupled'
    print(f'{label}: {water.count} particles, ball of {BALL_DENSITY:g} kg/m^3 starting at z {BALL_START[2]:.2f} m')
    curves = dict(printed_steps=[], ball_z=[], ball_speed=[], liquid_centroid_z=[])
    done = 0
    while True:
        height = float(ball.get_pos()[0, 2])
        speed = float(np.linalg.norm(ball.get_vel()[0]))
        centroid = float(water.get_pos()[0, 2])
        curves['printed_steps'].append(done)
        curves['ball_z'].append(height)
        curves['ball_speed'].append(speed)
        curves['liquid_centroid_z'].append(centroid)
        print(f'  step {done:5d}  t {done * DT:5.3f} s  ball z {height:+.3f} m  speed {speed:.3f} m/s  '
              f'liquid centroid z {centroid:.3f} m')
        if done == args.steps:
            break
        chunk = min(REPORT_EVERY, args.steps - done)
        scene.step(chunk)
        done += chunk
    z = ball.get_pos()[:, 2]
    curves['ball_z_spread'] = float(z.max() - z.min())          # every environment starts the same
    return curves


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=2, help='number of environments')
    parser.add_argument('--steps', type=int, default=800, help='simulation steps of each scene')
    parser.add_argument('--compare', action=argparse.BooleanOptionalAction, default=True,
                        help='also run the scene without couple= (default on)')
    parser.add_argument('--out', default='liquid_and_ball_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1-2. The coupled scene: built, then stepped with the ball and liquid of environment 0 printed.
    summary = dict(example='coupling/liquid_and_ball.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   compare=args.compare, coupled=run(True, args))
    # 3. The same scene without couple= and with a ground plane: the ball falls through the liquid.
    if args.compare:
        summary['not_coupled'] = run(False, args)
        print(f'final ball height: {summary["coupled"]["ball_z"][-1]:.3f} m coupled, '
              f'{summary["not_coupled"]["ball_z"][-1]:.3f} m not coupled (the ball radius is {RADIUS} m)')
    (out / 'summary.json').write_text(json.dumps(plain(summary), indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
