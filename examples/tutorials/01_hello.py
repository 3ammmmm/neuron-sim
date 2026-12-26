"""Tutorial 1: drop a humanoid on the ground in a batch of environments and watch it land.

The shortest path from a robot file to a running batch:

1. Make an empty scene. The shipped humanoid file has its own floor, and a robot file brings everything in
   its world body along, so this scene needs no ``add_plane``. The humanoid's capsules touch the floor only
   through the foot contacts the file lists; the rest of the body passes through it. (``add_robot(...,
   world=False)`` leaves the file's floor, lights and other world-body parts out, for a scene that brings its
   own ground; here the file's floor and its foot contacts are the point.)
2. Add the humanoid with ``scene.add_robot``. It returns an entity handle that works once the scene is built.
   Its parts keep their names behind the entity name: body ``torso`` is ``humanoid/torso`` in the model.
3. Build the scene for ``--nenv`` environments on ``--device``. Every environment holds the same model and
   its own state. Print the Sim, the number of dofs and the first links.
4. Give every environment its own start: the same height, a different tilt about the x axis, written with
   ``set_pos`` and ``set_quat`` (both take one row per environment).
5. Step ``--steps`` times. The file's motors get no control, so the humanoid falls, lands on its feet and
   folds up. Every 50 steps print the torso height of every environment.
6. Write ``summary.json``: the heights at each print, and the final torso position and velocity.

Run it:

    python examples/tutorials/01_hello.py
    python examples/tutorials/01_hello.py --device simulator --nenv 8 --steps 500
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
START_HEIGHT = 1.35     # torso height at the start (m); the file's standing pose has it at 1.282, feet on the floor
MAX_TILT = 0.2          # tilt of the last environment about the x axis (rad); the first one starts upright
PRINT_EVERY = 50


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=300, help='simulation steps (0.002 s each)')
    parser.add_argument('--out', default='01_hello_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. An empty scene with a 2 ms time step; the robot file brings its own floor.
    scene = ns.Scene(dt=0.002)

    # 2. The humanoid. Its torso already has a free joint; fixed_base=False says so explicitly.
    robot = scene.add_robot(ns.asset('humanoid'), name='humanoid', fixed_base=False)

    # 3. Build one Sim with nenv environments.
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)
    print(f'{robot.name}: {robot.n_dofs} dofs, first links {robot.links[:5]}')

    # 4. One start per environment: the same height, a growing tilt about x.
    tilt = MAX_TILT * np.arange(args.nenv) / max(args.nenv - 1, 1)
    quat = np.stack([np.cos(tilt / 2), np.sin(tilt / 2), np.zeros_like(tilt), np.zeros_like(tilt)], axis=1)
    robot.set_pos(np.tile([0.0, 0.0, START_HEIGHT], (args.nenv, 1)), zero_velocity=True)
    robot.set_quat(quat)

    # 5. Step and print the torso height of every environment.
    heights = []
    for step in range(1, args.steps + 1):
        sim.step()
        if step % PRINT_EVERY == 0 or step == args.steps:
            height = robot.get_pos()[:, 2]
            heights.append({'step': step, 'height': [float(h) for h in height]})
            print(f'step {step:4d}  torso height (m): {np.round(height, 3)}')

    # 6. Summary.
    summary = dict(
        example='tutorials/01_hello.py', device=args.device, nenv=args.nenv, steps=args.steps,
        dt=sim.timestep, start_tilt=tilt.tolist(), heights=heights,
        final_pos=robot.get_pos().tolist(), final_vel=robot.get_vel().tolist(),
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
