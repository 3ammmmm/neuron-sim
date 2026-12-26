"""Tactile pad: a grid of taxels on a fixed pad reads the force of a block resting on it.

The pad is a fixed box; a 0.4 kg block drops onto it. Environment ``e`` starts the block over spot
``e % 3`` of three spots on the pad, so any number of environments works. ``ns.sensors.taxel_grid`` lays
a 5 x 5 grid over the pad's top face, and ``sim.query("tactile_taxels", grid=...)`` returns the normal
force, the shear, the pressure and the total force on the pad from the solved contacts of the last step.

What main() does:

1. Build the scene (a fixed pad and a free block) on the chosen device. The state is float64 on cpu and
   float32 on simulator and trainium, which need float32.
2. Place the block of every environment over its spot and run ``--steps`` simulation steps; the block
   lands and comes to rest (about 0.2 s of fall and settling at the default time step of 2 ms).
3. Compute the kinematics once more (``sim.forward``) so the contacts belong to the final state, then
   read the taxels.
4. Print, per environment, the total normal force against the block's weight and the force on each
   taxel; print the peak pressure.
5. Write the taxel forces of environment 0 as a gray PNG (``taxels_env0.png``: no force is black, the
   largest force is white, +y points up) and ``summary.json`` to ``--out``.

The contact query runs on the Sim's own device, so all three devices run this example. With very few
steps the block is still in the air and every taxel reads zero.

    python examples/sensors/tactile_pad.py
    python examples/sensors/tactile_pad.py --device simulator --nenv 6 --steps 600
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
GRAVITY = 9.81             # m/s^2
BLOCK_MASS = 0.4           # kg
BLOCK_SIZE = 0.06          # m, edge of the cube
PAD_SIZE = (0.25, 0.25, 0.04)
PAD_Z = 0.1                # m, centre of the pad; its top face is at PAD_Z + PAD_SIZE[2] / 2
DROP_Z = 0.2               # m, start height of the block's centre
SPOTS = ((0.0, 0.0), (0.07, 0.0), (-0.06, 0.06))   # (x, y) over the pad, cycled through the environments
TAXELS = (5, 5)            # rows along +y, columns along +x
PIXELS = 20                # pixels per taxel in the PNG


def taxel_image(normal):
    """The ``(rows, cols)`` normal forces as uint8 gray levels: 0 N black, the largest force white, +y up."""
    force = np.clip(np.asarray(normal, dtype=np.float64), 0.0, None)
    peak = float(force.max())
    scaled = force / peak if peak > 0 else np.zeros_like(force)
    gray = np.round(scaled * 255.0).astype(np.uint8)
    # Row 0 of the grid lies at -y; image row 0 is the top, so flip to put +y up, then enlarge each taxel.
    return np.kron(np.flipud(gray), np.ones((PIXELS, PIXELS), dtype=np.uint8))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=3, help='number of environments')
    parser.add_argument('--steps', type=int, default=1000, help='simulation steps before the taxels are read')
    parser.add_argument('--out', default='tactile_pad_out', help='folder for the taxel image and summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Scene: a fixed pad and a free block; float64 only where the device allows it.
    scene = ns.Scene(gravity=(0.0, 0.0, -GRAVITY))
    scene.add_box(PAD_SIZE, name='pad', pos=(0.0, 0.0, PAD_Z), fixed=True)
    block = scene.add_box((BLOCK_SIZE,) * 3, name='block', pos=(0.0, 0.0, DROP_Z), mass=BLOCK_MASS)
    dtype = np.float64 if args.device == 'cpu' else np.float32
    sim = scene.build(nenv=args.nenv, device=args.device, dtype=dtype)

    # 2. Each environment starts the block over one of the three spots, then the block falls and settles.
    spots = np.array([SPOTS[env % len(SPOTS)] for env in range(args.nenv)], dtype=np.float64)
    start = np.column_stack([spots, np.full(args.nenv, DROP_Z)])
    block.set_pos(start, zero_velocity=True)
    sim.step(args.steps)

    # 3. Contacts of the final state, binned into the taxels of the pad's top face.
    sim.forward()
    grid = ns.sensors.taxel_grid(sim, geom='pad', shape=TAXELS)
    reading = sim.query('tactile_taxels', grid=grid)

    # 4. Total normal force against the weight, and the force on every taxel.
    weight = BLOCK_MASS * GRAVITY
    totals = reading.normal.reshape(args.nenv, -1).sum(axis=1)
    peaks = reading.pressure.reshape(args.nenv, -1).max(axis=1)
    print(f'taxel area {grid.area:.2e} m^2; contacts per environment: {reading.count.tolist()}')
    for env in range(args.nenv):
        print(f'environment {env} (spot {env % len(SPOTS)}): total normal {totals[env]:.3f} N '
              f'(weight {weight:.3f} N); normal force per taxel in N, +y up:')
        print(np.round(reading.normal[env][::-1], 3))
    print('peak pressure per environment (Pa):', np.round(peaks, 1))

    # 5. Taxel image of environment 0 and the summary.
    ns.write_png(out / 'taxels_env0.png', taxel_image(reading.normal[0]))
    summary = dict(
        example='sensors/tactile_pad.py', device=args.device, nenv=args.nenv, steps=args.steps,
        dtype=str(np.dtype(dtype)), weight=weight, taxel_area=float(grid.area), shape=list(TAXELS),
        spot=[env % len(SPOTS) for env in range(args.nenv)],
        total_normal=[float(value) for value in totals],
        peak_pressure=[float(value) for value in peaks],
        contacts=[int(value) for value in reading.count],
        total_force=np.asarray(reading.total, dtype=np.float64).tolist(),
        block_height=[float(value) for value in block.get_pos()[:, 2]],
        taxels_env0=np.asarray(reading.normal[0], dtype=np.float64).tolist(),
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
