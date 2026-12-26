"""Tutorial 3: PD control of a quadruped: joint targets, tracking error and joint forces in a batch.

The shipped quadruped stands on its own rough floor and bobs up and down on position servos.

1. Scene: the quadruped with ``kp=35``, ``kv=0.65`` and a force limit of 18 N m on every joint, the gains and
   limit of the file's own servos. Passing gains replaces the file's actuators by one position servo per
   joint, named like the joint. The file's height-field floor (bumps up to 5 cm) comes with the robot, so the
   scene adds no plane.
2. Build; print the dof names and the control kind of every driven dof.
3. Standing pose: the file's ``standing`` keyframe, ``(abduction, hip, knee) = (0, 0.5, 1.0)`` on every leg.
   A scene keeps the keyframes of a robot file: ``dog.keyframes`` lists them and ``dog.keyframe(name)``
   gives ``{'qpos', 'qvel'}`` in the order of ``get_qpos`` / ``get_qvel``, written with ``set_qpos``. The
   body is then placed 30 cm up with ``set_pos`` (the keyframe stands it at 0.21 m, so it drops onto the
   bumps of the floor), and the joint angles of the pose are read back by name with ``dog.dofs(names)`` and
   ``get_dofs_position``.
4. Step ``--steps`` times. Every step the targets are the standing pose plus a sine on the hip and knee
   joints, with its own phase in each environment, written with ``control_dofs_position``. Every 50 steps
   print the tracking error (joint position minus target), the largest joint force and the body height.
5. Write ``summary.json``: tracking error RMS per environment, body heights and the peak joint force.

Run it:

    python examples/tutorials/03_pd_control.py
    python examples/tutorials/03_pd_control.py --device trainium --nenv 64 --steps 1000
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
LEGS = ('front_right', 'front_left', 'hind_right', 'hind_left')
JOINTS = tuple(f'{part}_{leg}' for leg in LEGS for part in ('abduction', 'hip', 'knee'))
AMPLITUDE = np.tile([0.0, 0.15, 0.3], len(LEGS))       # sine amplitude per joint (rad): hips and knees only
FREQUENCY = 2.0                                        # Hz
START_HEIGHT = 0.3     # body height at the start (m); the 'standing' keyframe stands it at 0.21
PRINT_EVERY = 50


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=400, help='simulation steps (0.002 s each)')
    parser.add_argument('--out', default='03_pd_control_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Scene: the quadruped and its own floor, position servos on all twelve joints.
    scene = ns.Scene(dt=0.002)
    dog = scene.add_robot(ns.asset('quadruped'), name='dog', fixed_base=False, kp=35.0, kv=0.65,
                          force_range=(-18.0, 18.0))

    # 2. Build and look at what can be controlled.
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)
    print('dofs:', dog.dof_names)
    print('control:', {name: kinds for name, kinds in dog.control_kinds().items() if kinds})

    # 3. Standing pose from the file's keyframe, the body placed above the floor, the pose read back by name.
    print('keyframes:', dog.keyframes)
    standing = dog.keyframe('standing')
    dog.set_qpos(standing['qpos'], zero_velocity=True)
    dog.set_pos([0.0, 0.0, START_HEIGHT], zero_velocity=True)
    dofs = dog.dofs(JOINTS)
    stand = dog.get_dofs_position(dofs)[0]                 # (abduction, hip, knee) per leg, in JOINTS order
    print('standing pose (rad):', np.round(stand, 3).tolist())

    # 4. Follow a sine around the standing pose; each environment has its own phase.
    phase = 2 * np.pi * np.arange(args.nenv) / args.nenv
    squared = np.zeros(args.nenv)              # summed squared tracking error per environment
    peak_force = 0.0
    log = []
    for step in range(1, args.steps + 1):
        t = step * sim.timestep
        target = stand + AMPLITUDE * np.sin(2 * np.pi * FREQUENCY * t + phase)[:, None]
        dog.control_dofs_position(target, dofs)
        sim.step()
        error = dog.get_dofs_position(dofs) - target
        force = np.abs(dog.get_dofs_force(dofs)).max(axis=1)
        squared += np.mean(error ** 2, axis=1)
        peak_force = max(peak_force, float(force.max()))
        if step % PRINT_EVERY == 0 or step == args.steps:
            height = dog.get_pos()[:, 2]
            rms = np.sqrt(np.mean(error ** 2, axis=1))
            log.append({'step': step, 'tracking_rms': rms.tolist(), 'max_force': force.tolist(),
                        'height': height.tolist()})
            print(f'step {step:4d}  tracking RMS (rad) {np.round(rms, 3)}  max |force| (N m) {np.round(force, 2)}'
                  f'  height (m) {np.round(height, 3)}')

    # 5. Summary.
    summary = dict(
        example='tutorials/03_pd_control.py', device=args.device, nenv=args.nenv, steps=args.steps,
        dt=sim.timestep, kp=35.0, kv=0.65, joints=list(JOINTS), keyframes=list(dog.keyframes),
        standing_pose=stand.tolist(), phase=phase.tolist(),
        tracking_rms=np.sqrt(squared / args.steps).tolist(), peak_force=peak_force,
        final_height=dog.get_pos()[:, 2].tolist(), log=log,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
