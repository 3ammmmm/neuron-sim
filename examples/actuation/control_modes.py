"""Actuation: one arm driven three ways at once: position servos, velocity servos and a torque motor.

The six-joint arm of ``examples/assets/arm6.xml`` is added with ``Scene.add_robot(..., fixed_base=True,
control={...}, kp=30, kv=3, force_range=(-20, 20))``. The ``control`` mapping picks the kind of actuator per
joint, and the scene puts one actuator named like the joint on each:

- ``yaw``, ``pitch``, ``elbow``: position servos, force ``kp * (target - q) - kv * qdot``;
- ``roll``, ``bend``: velocity servos, force ``kv * (target - qdot)``;
- ``twist``: a motor, force as asked (``kp`` and ``kv`` are not used).

``force_range`` limits the force of the servos and the command of the motor to 20 N m. Gains are fixed when
the scene is built and are the same in every environment.

What ``main()`` does:

1. Build; print ``arm.control_kinds()``, the actuator kinds on every dof. Read the joint damping of the
   file from ``sim.mjmodel.dof_damping`` at the dof ids that ``sim.joint('arm/<joint>').qvel`` gives.
2. Every step write the commands: a step target for the position joints (each environment its own size of
   step, from half to the full ``STEP_TARGET``) with ``control_dofs_position``, a constant speed for the
   velocity joints with ``control_dofs_velocity`` and a small torque on ``twist`` with
   ``control_dofs_force``.
3. Every 50 steps print the position and velocity tracking errors and ``arm.get_dofs_force()``, the force
   every actuator put on its joint in the last step.
4. Write ``summary.json``: final position errors, velocity errors, the speed of the motor joint and the
   speed it should settle at.

What to expect. The position joints settle close to their targets (gravity on the arm leaves a small
offset). The velocity joints settle a little below their targets: the file gives every joint a damping of
0.5, so the servo reaches ``kv / (kv + 0.5)`` of the speed asked. The motor joint settles where the torque
equals its damping, ``torque / 0.5``. The velocity joints and the motor joint keep turning, so a run much
longer than the default reaches their joint limits (``roll`` after about 6 s, ``bend`` after about 8 s),
and from then on their speeds drop to zero.

Run it:

    python examples/actuation/control_modes.py
    python examples/actuation/control_modes.py --device trainium --nenv 32 --steps 1000
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
ARM6 = Path(__file__).resolve().parents[1] / 'assets' / 'arm6.xml'
POSITION = ('yaw', 'pitch', 'elbow')
VELOCITY = ('roll', 'bend')
FORCE = ('twist',)
CONTROL = {**{name: 'position' for name in POSITION}, **{name: 'velocity' for name in VELOCITY},
           **{name: 'force' for name in FORCE}}
KP, KV, FORCE_RANGE = 30.0, 3.0, (-20.0, 20.0)
STEP_TARGET = np.array([0.6, 0.5, -0.8])     # largest step target of the position joints (rad)
SPEED = np.array([0.5, -0.3])                # target speed of the velocity joints (rad/s)
TORQUE = 0.05                                # torque on the motor joint (N m)
PRINT_EVERY = 50


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=300, help='simulation steps (0.002 s each)')
    parser.add_argument('--out', default='control_modes_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The arm with one actuator kind per joint.
    scene = ns.Scene(dt=0.002)
    arm = scene.add_robot(ARM6, name='arm', fixed_base=True, control=CONTROL, kp=KP, kv=KV,
                          force_range=FORCE_RANGE)
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)
    print('control kinds:', arm.control_kinds())

    # The joint damping of the file, read from the compiled model, gives the speeds to expect. sim.joint(name)
    # describes a joint by its scene name; its qvel holds the model dof ids, which index dof_damping.
    model = sim.mjmodel
    damping = {name: float(model.dof_damping[sim.joint(f'arm/{name}').qvel[0]]) for name in (*VELOCITY, *FORCE)}
    expected_speed = SPEED * np.array([KV / (KV + damping[name]) for name in VELOCITY])
    expected_twist = TORQUE / damping[FORCE[0]]

    # 2. and 3. Command every step; print the tracking every PRINT_EVERY steps.
    size = np.linspace(0.5, 1.0, args.nenv) if args.nenv > 1 else np.ones(1)
    target = size[:, None] * STEP_TARGET                       # (nenv, 3): each environment its own step
    log = []
    for step in range(1, args.steps + 1):
        arm.control_dofs_position(target, POSITION)
        arm.control_dofs_velocity(SPEED, VELOCITY)
        arm.control_dofs_force([TORQUE], FORCE)
        sim.step()
        if step % PRINT_EVERY == 0 or step == args.steps:
            position_error = arm.get_dofs_position(POSITION) - target
            velocity_error = arm.get_dofs_velocity(VELOCITY) - SPEED
            twist = arm.get_dofs_velocity(FORCE)[:, 0]
            force = arm.get_dofs_force()
            log.append({'step': step, 'position_error': position_error.tolist(),
                        'velocity_error': velocity_error.tolist(), 'twist_speed': twist.tolist(),
                        'dofs_force': force.tolist()})
            print(f'step {step:4d}  env 0: position error (rad) {np.round(position_error[0], 4)}  '
                  f'velocity error (rad/s) {np.round(velocity_error[0], 3)}  twist speed {twist[0]:.3f} rad/s')
            print(f'           joint forces (N m) {np.round(force[0], 3)}')

    # 4. Summary.
    summary = dict(
        example='actuation/control_modes.py', device=args.device, nenv=args.nenv, steps=args.steps,
        dt=sim.timestep, control=CONTROL, kp=KP, kv=KV, force_range=list(FORCE_RANGE),
        dof_names=list(arm.dof_names), position_target=target.tolist(), speed_target=SPEED.tolist(),
        torque=TORQUE, joint_damping=damping,
        final_position_error=(arm.get_dofs_position(POSITION) - target).tolist(),
        final_velocity_error=(arm.get_dofs_velocity(VELOCITY) - SPEED).tolist(),
        expected_speed=expected_speed.tolist(),
        twist_speed=arm.get_dofs_velocity(FORCE)[:, 0].tolist(), expected_twist_speed=expected_twist,
        log=log,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
