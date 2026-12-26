"""Tutorial 5: a soft FEM block, pinned at its top face, carries a free rigid payload tied to its bottom face.

The block is a tetrahedral finite-element body (``scene.add_deformable('fem', ...)``). Its top face is pinned
in place with ``pin=``; its bottom face is tied to a free rigid box with ``attach=``. Every attached node
gets a spring and damper to an anchor fixed on the box (the fem-rigid link of ``ns.coupling``), and the
link works both ways: the box's weight stretches the block, and the block holds the box up.

What main() does:

1. Make a scene with a small time step: the FEM step is explicit, so the step must stay below the time sound
   takes to cross the shortest tetrahedron edge.
2. Add the payload: a free box of 0.5 kg just under the block.
3. Add the block: a voxel FEM box, its top face pinned and its bottom face attached to the payload. Both
   selectors are world boxes ``((lower x, y, z), (upper x, y, z))`` around a face.
4. Build; give the payload a different downward start speed in every environment (``set_qvel``).
5. Step and print every 50 steps, per environment: the payload height, the block stretch (how much longer
   the block is than at rest) and the largest gap between an attached node and its anchor on the payload.
   The gaps come from ``block.attachment_gaps(refresh=True)``: one ``(nenv, k)`` array per ``attach=`` entry,
   the distance from each attached node to the point of the payload it was tied to at build.
   ``refresh=True`` recomputes the payload's pose from its current state first.
6. Write ``summary.json`` with those rows and the final values.

Which deformable bodies meet rigid bodies, and how: ``attach=`` ties fem, pbd, cloth and cable points to a
rigid body; ``couple=`` lets an SPH liquid push and be pushed by rigid bodies (see
``examples/coupling/liquid_and_ball.py``); an MPM body meets only the walls of its grid and the scene's ground
planes. One scene steps one coupling link, so only one deformable kind per scene may attach or couple to
rigid bodies.

The elastic FEM step and the fem-rigid link run on every device.

    python examples/tutorials/05_soft_and_rigid.py
    python examples/tutorials/05_soft_and_rigid.py --device simulator --nenv 8 --steps 2000
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('cpu', 'simulator', 'trainium')
# Time step, s. The block's sound speed is sqrt((lambda + 2 mu) / density) = 11.6 m/s, so sound crosses its
# shortest edge (RESOLUTION = 0.05 m) in 4.3 ms; 0.5 ms is about one eighth of that explicit limit.
DT = 5e-4
REPORT_EVERY = 50              # steps between two printed lines
BLOCK_SIZE = (0.1, 0.1, 0.2)   # m, full edge lengths along x, y, z
BLOCK_CENTRE = (0.0, 0.0, 0.5)
RESOLUTION = 0.05              # m, voxel edge: 2 x 2 x 4 cubes, 45 nodes, 96 tetrahedra
PAYLOAD_SIZE = (0.1, 0.1, 0.05)
PAYLOAD_MASS = 0.5             # kg
MAX_SPEED = 0.5                # m/s: the downward start speeds of the payload span [0, MAX_SPEED]
TOP = BLOCK_CENTRE[2] + BLOCK_SIZE[2] / 2                                 # z of the top face, 0.6 m
BOTTOM = BLOCK_CENTRE[2] - BLOCK_SIZE[2] / 2                              # z of the bottom face, 0.4 m
PAYLOAD_POS = (0.0, 0.0, BOTTOM - PAYLOAD_SIZE[2] / 2)                   # its top face touches the block


def face_box(z):
    """A world box around the block's face at height z: the face plus a quarter voxel on every side."""
    margin = RESOLUTION / 4
    half_x, half_y = BLOCK_SIZE[0] / 2 + margin, BLOCK_SIZE[1] / 2 + margin
    return (-half_x, -half_y, z - margin), (half_x, half_y, z + margin)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments (one start speed each)')
    parser.add_argument('--steps', type=int, default=400, help=f'simulation steps of {DT:g} s')
    parser.add_argument('--out', default='05_soft_and_rigid_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=2, suppress=True)

    # 1. A scene with an explicit-FEM-sized time step. No ground: the payload hangs from the block.
    scene = ns.Scene(dt=DT)

    # 2. The payload: a free box whose top face touches the bottom face of the block.
    payload = scene.add_box(PAYLOAD_SIZE, name='payload', pos=PAYLOAD_POS, mass=PAYLOAD_MASS,
                            rgba=(0.8, 0.4, 0.1, 1.0))

    # 3. The block: Young's modulus 50 kPa (soft rubber foam), 1 kg. pin= holds the top face still; attach= ties
    #    every bottom-face node to the payload with a critically damped spring (the link's own defaults).
    material = nd.FemElastic(youngs_modulus=5e4, poisson_ratio=0.3, density=500.0)
    block = scene.add_deformable('fem', nd.Box(BLOCK_SIZE), name='block', material=material, pos=BLOCK_CENTRE,
                                 resolution=RESOLUTION, pin=face_box(TOP),
                                 attach=[(face_box(BOTTOM), 'payload')])
    rest = block.rest_positions                       # (count, 3) world positions as built
    top = block.pinned                                # the nodes pin= selected
    bottom, target = block.attachments[0]             # the nodes attach= selected, and what they are tied to
    rest_length = rest[top, 2].mean() - rest[bottom, 2].mean()
    print(f'block: {block.count} nodes, {int(top.sum())} pinned, {int(bottom.sum())} attached to {target!r}; '
          f'rest length {rest_length:.3f} m')

    # 4. Build, then give the payload a downward start speed of its own in every environment. A free body's
    #    qvel is (vx, vy, vz) in the world frame followed by its angular velocity.
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)
    speeds = np.linspace(0.0, MAX_SPEED, args.nenv)
    qvel = np.zeros((args.nenv, payload.n_dofs))
    qvel[:, 2] = -speeds
    payload.set_qvel(qvel)
    print('payload start speed per env (m/s, downward):', speeds)

    def measure():
        nodes = block.get_positions().astype(np.float64)           # (nenv, count, 3)
        place = payload.get_pos().astype(np.float64)                # (nenv, 3)
        gap = block.attachment_gaps(refresh=True)[0].astype(np.float64).max(axis=1)   # one attach= entry
        length = nodes[:, top, 2].mean(axis=1) - nodes[:, bottom, 2].mean(axis=1)
        return place[:, 2], length - rest_length, gap

    # 5. Step and report.
    rows = []
    done = 0
    while True:
        height, stretch, gap = measure()
        rows.append(dict(step=done, payload_height=height.tolist(), stretch_mm=(1000 * stretch).tolist(),
                         gap_mm=(1000 * gap).tolist()))
        print(f'step {done:5d}  t {done * DT:.3f} s  payload z {height} m  stretch {1000 * stretch} mm  '
              f'largest gap {1000 * gap} mm')
        if done >= args.steps:
            break
        count = min(REPORT_EVERY, args.steps - done)
        sim.step(count)
        done += count

    # 6. The summary: every printed row and the final values.
    summary = dict(example='tutorials/05_soft_and_rigid.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   dt=DT, nodes=block.count, pinned=int(top.sum()), attached=int(bottom.sum()),
                   payload_mass=PAYLOAD_MASS, start_speed=speeds.tolist(), rows=rows,
                   final_payload_height=height.tolist(), final_stretch_mm=(1000 * stretch).tolist(),
                   final_gap_mm=(1000 * gap).tolist())
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
