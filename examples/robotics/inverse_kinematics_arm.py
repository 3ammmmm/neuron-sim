"""Inverse kinematics for a batch of arms: every environment reaches its own target with one call.

The six-joint arm of ``examples/assets/arm6.xml`` is added to a scene with a position servo on every
joint (``kp=20``, ``kv=2``). Each environment gets a target on a circle in front of the arm for the hand's
tip, the site ``hand_tip`` 2 cm beyond the hand body origin. ``Entity.inverse_kinematics`` with
``local_pos`` set to that point solves all of them at once by damped least squares.

What main() does:

1. Build the scene on the chosen device.
2. Solve with ``apply=True``: the answer is written to the simulation (joint positions, zero velocities)
   and the tip positions the simulation then reports (``arm.get_sites_pos('hand_tip')``, the site's world
   position from the last kinematics pass) are compared with the targets.
3. Set the servo targets to the solution (``control_dofs_position(result.qpos)``) and run ``--steps``
   simulation steps. A position servo makes torque only from an error, so gravity pulls the tip a little
   away from where the solver put it; that drift is printed and saved.

Devices: the link poses and Jacobians of each iteration run on the simulation's device; the small linear
solve of every iteration runs on the host in float64. On ``simulator`` the simulation must be float32
(the default). On ``trainium`` the candidate joint positions are written to the simulation on the
NeuronCore, its state is saved before the solve and put back after, and a last forward pass recomputes
the derived fields (body poses, contacts, sensors); this needs one environment per partition (the
default; a simulation built under ``envs_per_partition`` above 1 is refused).

Outputs go to ``--out``: ``summary.json`` with the converged count, errors and the tip drift.

    python examples/robotics/inverse_kinematics_arm.py
    python examples/robotics/inverse_kinematics_arm.py --device simulator --nenv 16 --iters 100 --steps 200
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
ARM6 = Path(__file__).resolve().parents[1] / 'assets' / 'arm6.xml'
KP, KV = 20.0, 2.0               # position servo gains, the same for every joint and environment
RADIUS, HEIGHT = 0.35, 0.5       # metres: the targets lie on this circle around the base
TOL = 1e-4                       # metres: convergence threshold of the solver
TIP = (0.0, 0.0, 0.02)           # metres: the site hand_tip of arm6.xml, in the frame of the body hand


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=8, help='number of environments (one target each)')
    parser.add_argument('--steps', type=int, default=100,
                        help='simulation steps run after the solve, with the servos holding the solution')
    parser.add_argument('--iters', type=int, default=200, help='largest number of solver iterations')
    parser.add_argument('--out', default='inverse_kinematics_arm_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The arm, fixed to the world, with a position servo on each of its six joints.
    scene = ns.Scene()
    scene.add_plane()
    arm = scene.add_robot(ARM6, name='arm', fixed_base=True, kp=KP, kv=KV)
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)
    print('joints:', arm.dof_names)

    # One tip target per environment: points on a circle around the base.
    print('sites:', arm.sites)
    angle = np.linspace(0.0, 2.0 * np.pi, args.nenv, endpoint=False)
    targets = np.stack([RADIUS * np.cos(angle), RADIUS * np.sin(angle), np.full(args.nenv, HEIGHT)], axis=1)

    # 2. Solve and write the answer. Start from a bent arm: with every joint at zero the arm points straight
    # up, where the joints cannot move the hand sideways and the solver would have no direction to follow.
    start = np.array([0.0, 0.4, 0.9, 0.0, 0.6, 0.0])
    result = arm.inverse_kinematics('hand', pos=targets, local_pos=TIP, init_qpos=start, iters=args.iters,
                                    tol=TOL, apply=True)
    converged = int(np.count_nonzero(result.converged))
    print('converged:', converged, 'of', args.nenv, 'in', result.iterations, 'iterations')
    print('largest error (m):', float(np.max(result.error)))
    placed = np.asarray(arm.get_sites_pos('hand_tip')[:, 0], dtype=np.float64)
    applied = np.linalg.norm(placed - targets, axis=1)
    print('distance to target after apply (m):', np.round(applied, 6))
    print('joint positions of environment 0 (rad):', np.round(result.qpos[0], 3))

    # 3. Hold the pose with the servos. The arm has hinges only, so its qpos columns are its dofs, in order.
    arm.control_dofs_position(result.qpos)
    sim.step(args.steps)
    sim.forward()                # positions read after a step describe its start; refresh them
    held = np.asarray(arm.get_sites_pos('hand_tip')[:, 0], dtype=np.float64)
    drift = np.linalg.norm(held - placed, axis=1)
    final = np.linalg.norm(held - targets, axis=1)
    print(f'tip drift after {args.steps} steps of holding (m):', np.round(drift, 4))
    print('distance to target after holding (m):', np.round(final, 4))

    summary = dict(example='robotics/inverse_kinematics_arm.py', device=args.device, nenv=args.nenv,
                   steps=args.steps, iters=args.iters, tol=TOL, kp=KP, kv=KV, timestep=sim.timestep,
                   converged=converged, iterations=int(result.iterations),
                   error=np.asarray(result.error, dtype=np.float64).tolist(),
                   targets=targets.tolist(), qpos=np.asarray(result.qpos, dtype=np.float64).tolist(),
                   distance_after_apply=applied.tolist(), tip_drift=drift.tolist(),
                   distance_after_hold=final.tolist())
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
