"""Drone hover: a batch of quadrotors climbs to a target height and holds it.

``Scene.add_drone`` adds the shipped 27 g quadrotor and returns a ``Drone`` handle. Each environment has
its own target height.

What main() does:

1. Build a scene with a ground plane and one drone, on the chosen device.
2. Every 10 simulation steps an altitude controller on the host sets the rotor speeds of all
   environments: the hover thrust, plus a term proportional to the height error, minus a term
   proportional to the climb rate. ``Drone.set_rotor_speeds`` writes the rotor thrusts as actuator
   controls; the actuation step turns them into force and drag torque on every device.
3. Run ``--steps`` simulation steps in all (1500 steps of 2 ms is 3 s), printing the heights a few times.
4. Print and save the targets, the final heights and the rotor speeds of environment 0.

Outputs go to ``--out``: ``summary.json``.

    python examples/robotics/drone_hover.py
    python examples/robotics/drone_hover.py --device simulator --nenv 8 --steps 3000
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
KP = 4.0            # 1/m: extra thrust fraction per metre below the target
KD = 2.0            # s/m: thrust fraction removed per m/s of climb
EVERY = 10          # simulation steps between controller updates
PRINTS = 6          # about this many height lines are printed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments (one drone each)')
    parser.add_argument('--steps', type=int, default=1500,
                        help=f'simulation steps; the controller acts every {EVERY} steps')
    parser.add_argument('--out', default='drone_hover_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. A ground plane and the drone, 0.3 m up.
    scene = ns.Scene()
    scene.add_plane()
    drone = scene.add_drone(pos=(0.0, 0.0, 0.3))
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)

    rotor = drone.rotor
    hover = rotor.thrust(drone.hover_speed())                 # thrust per rotor that carries the weight
    target = np.linspace(0.6, 1.2, args.nenv)                 # one target height per environment

    # 2-3. The controller acts every EVERY steps; the last update runs only the steps that are left.
    updates = -(-args.steps // EVERY)                         # ceiling division
    every_print = max(1, updates // PRINTS)
    trace = []
    done = 0
    for k in range(updates):
        height = np.asarray(drone.get_pos()[:, 2], dtype=np.float64)
        climb = np.asarray(drone.get_vel()[:, 2], dtype=np.float64)
        scale = np.clip(1.0 + KP * (target - height) - KD * climb, 0.0, 2.0)
        speed = rotor.speed_for_thrust(hover * scale)          # (nenv,) rad/s, the same for the four rotors
        drone.set_rotor_speeds(np.repeat(speed[:, None], drone.n_rotors, axis=1))
        n = min(EVERY, args.steps - done)
        sim.step(n)
        done += n
        if k % every_print == 0 or k == updates - 1:
            now = np.asarray(drone.get_pos()[:, 2], dtype=np.float64)
            trace.append(dict(step=done, time=done * sim.timestep, height=now.tolist()))
            print(f'step {done:5d}  t = {done * sim.timestep:5.2f} s  height:', np.round(now, 3))

    # 4. Targets against final heights.
    final = np.asarray(drone.get_pos()[:, 2], dtype=np.float64)
    speeds = np.asarray(drone.get_rotor_speeds()[0], dtype=np.float64)
    print('target:', np.round(target, 3))
    print('final :', np.round(final, 3))
    print('rotor speeds of environment 0 (rad/s):', np.round(speeds, 1))

    summary = dict(example='robotics/drone_hover.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   timestep=sim.timestep, controller_every=EVERY, hover_speed=float(drone.hover_speed()),
                   target_height=target.tolist(), final_height=final.tolist(),
                   height_error=(final - target).tolist(), rotor_speeds_env0=speeds.tolist(), trace=trace)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
