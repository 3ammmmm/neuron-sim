"""IMU readings: the gyro and accelerometer of a batch of hovering drones that rock about their roll axis.

``Scene.add_drone`` adds the shipped 27 g quadrotor, whose model declares three sensors on its body: a
gyro (angular velocity, rad/s, body frame), an accelerometer (specific force, m/s^2, body frame; about
+9.81 on z while hovering) and a frame orientation quaternion. Every step computes them into the batch
field ``sensordata``: one row per environment, the readings of all sensors side by side. ``sim.sensor(name)``
reads one sensor's slice of it, ``(nenv, width)``, by name; the scene calls the gyro ``drone/gyro``, and the
short name ``gyro`` finds it because exactly one sensor ends with it.

What main() does:

1. Build a scene with a plane and the drone, on the chosen device.
2. List the sensors: ``sim.names("sensor")`` gives the names in id order, and ``sim.sensor(name)`` the
   readings, whose second axis is the width of each sensor.
3. Run ``--steps`` steps. Every rotor carries the hover thrust; environment ``e`` adds a small roll
   command, a sine of its own amplitude, by pushing the right rotors a little harder than the left ones
   and back. After every step read ``sim.sensor("gyro")`` and ``sim.sensor("accelerometer")``; every 20
   steps print those of environment 0.
4. With ``--delay`` above zero, build the same scene again with ``ns.sensors.Options(delay=...)``: a
   sample-and-hold schedule that delivers every reading that many seconds late (rounded up to whole
   steps). Run the same commands and find the lag, in steps, that best lines up the delayed gyro with the
   plain one. ``--delay 0`` leaves this part out.
5. Write ``summary.json`` to ``--out``: the sensor table, the gyro and accelerometer series of
   environment 0 at every print, and the expected and measured delay.

The model sensors and the delivery schedule run inside the step on every device, so all three devices
run this example. The other ``ns.sensors.Options`` fields (noise, drift, digitizers, outages) run on cpu
and simulator only; this example does not use them.

    python examples/sensors/imu_readings.py
    python examples/sensors/imu_readings.py --device simulator --nenv 8 --steps 400 --delay 0.01
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
START = (0.0, 0.0, 0.5)    # m, start position of every drone
EVERY = 20                 # steps between printed readings
ROCK = 2.0                 # Hz, frequency of the roll command
AMPLITUDE = (0.01, 0.03)   # thrust fraction of the roll command, from environment 0 to the last one
RIGHT = np.array([1.0, 1.0, -1.0, -1.0])   # +1 for the rotors on the right (rotor0, rotor1), -1 on the left


def build(args, delay=None):
    """The scene built on ``args.device``: a plane and the drone; with ``delay``, the delayed sensors."""
    scene = ns.Scene()
    scene.add_plane()
    drone = scene.add_drone(pos=START)
    if delay is not None:
        scene.add_options(ns.sensors.Options(delay=delay))
    sim = scene.build(nenv=args.nenv, device=args.device)
    return sim, drone


def sensor_table(sim):
    """``{short name: (full name, width)}``; a scene names the sensors ``"drone/gyro"``; ids name unnamed ones."""
    return {(name.rpartition('/')[2] or f'sensor{index}'): (name, int(sim.sensor(name or index).shape[1]))
            for index, name in enumerate(sim.names('sensor'))}


def hover_thrust(drone):
    """Thrust in N of one rotor when the four rotors together carry the drone's weight."""
    return float(drone.rotor.thrust(drone.hover_speed()))


def thrusts(hover, step, amplitude, dt):
    """Rotor thrusts ``(nenv, 4)`` in N at ``step``: the hover thrust plus each environment's roll command."""
    roll = amplitude * math.sin(2.0 * math.pi * ROCK * step * dt)          # (nenv,)
    return hover * (1.0 + roll[:, None] * RIGHT[None, :])


def gyro_series(sim, drone, steps, amplitude):
    """Run ``steps`` steps with the roll commands and return the gyro of environment 0 after each one."""
    hover, series = hover_thrust(drone), []
    for step in range(steps):
        drone.set_thrusts(thrusts(hover, step, amplitude, sim.timestep))
        sim.step()
        series.append(sim.sensor('gyro', env_ids=[0])[0])
    return np.asarray(series, dtype=np.float64)


def best_lag(delayed, plain, most):
    """The shift ``k`` in ``0 .. most`` for which ``delayed[k:]`` matches ``plain[:-k]`` best."""
    errors = [float(np.mean(np.abs(delayed[k:] - plain[:len(plain) - k]))) for k in range(most + 1)]
    return int(np.argmin(errors)), errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=200, help='simulation steps (2 ms each)')
    parser.add_argument('--delay', type=float, default=0.02,
                        help='seconds of sensor delivery delay for the second part; 0 leaves it out')
    parser.add_argument('--out', default='imu_readings_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error(f'--delay must be a finite number of seconds, 0 or more; got {args.delay}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The drone scene.
    sim, drone = build(args)
    dt = sim.timestep
    amplitude = np.linspace(AMPLITUDE[0], AMPLITUDE[1], args.nenv)
    hover = hover_thrust(drone)
    print(f'hover thrust {hover * 1e3:.1f} mN per rotor; roll amplitude per environment:', np.round(amplitude, 3))

    # 2. The sensors of the model and the width of each one.
    table = sensor_table(sim)
    for name, width in table.values():
        print(f'sensor {name!r}: {width} value(s) per environment')

    # 3. Hover with a rocking roll command; print the IMU of environment 0 every EVERY steps.
    printed = dict(step=[], gyro=[], accelerometer=[])
    plain = []
    for step in range(args.steps):
        drone.set_thrusts(thrusts(hover, step, amplitude, dt))
        sim.step()
        gyro, accel = sim.sensor('gyro'), sim.sensor('accelerometer')     # (nenv, 3) each
        plain.append(np.asarray(gyro[0], dtype=np.float64))
        if (step + 1) % EVERY == 0 or step + 1 == args.steps:
            printed['step'].append(step + 1)
            printed['gyro'].append([float(value) for value in gyro[0]])
            printed['accelerometer'].append([float(value) for value in accel[0]])
            print(f'step {step + 1:4d}  gyro {np.round(gyro[0], 4)} rad/s  '
                  f'accelerometer {np.round(accel[0], 3)} m/s^2')
    plain = np.asarray(plain)
    heights = drone.get_pos()[:, 2]
    print('final heights (m):', np.round(heights, 3))

    # 4. The same run with delayed sensor delivery; the lag that lines the two gyro series up.
    delay = None
    if args.delay > 0:
        expected = math.ceil(round(args.delay / dt, 9))                  # whole steps of delay
        delay = dict(seconds=args.delay, expected_lag_steps=expected)
        if args.steps <= expected + 1:
            delay['skipped'] = f'{args.steps} steps are too few to measure a lag of {expected} steps'
            print(f'delay part skipped: {delay["skipped"]}')
        else:
            delayed_sim, delayed_drone = build(args, delay=args.delay)
            delayed = gyro_series(delayed_sim, delayed_drone, args.steps, amplitude)
            lag, errors = best_lag(delayed, plain, min(args.steps - 2, 2 * expected + 2))
            delay.update(measured_lag_steps=lag, mean_error_at_lag=errors[lag], mean_error_without_lag=errors[0])
            print(f'delay {args.delay:g} s: the delayed gyro lags by {lag} steps (expected {expected}); mean '
                  f'difference {errors[lag]:.2e} at that lag, {errors[0]:.2e} without a shift')

    # 5. Summary.
    summary = dict(
        example='sensors/imu_readings.py', device=args.device, nenv=args.nenv, steps=args.steps,
        timestep=dt, sensors={short: dict(name=name, width=width) for short, (name, width) in table.items()},
        roll_amplitude=amplitude.tolist(), env0=printed, final_height=[float(value) for value in heights],
        delay=delay if delay is not None else dict(skipped='--delay 0'),
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()
