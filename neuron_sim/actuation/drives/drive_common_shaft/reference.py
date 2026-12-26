"""Rigid geared rotors sharing independently loaded shafts."""

from typing import NamedTuple

import numpy as np


class ShaftResult(NamedTuple):
    effective_inertia: np.ndarray
    effective_damping: np.ndarray
    drive_torque: np.ndarray
    shaft_acceleration: np.ndarray
    shaft_velocity: np.ndarray
    support_torque: np.ndarray
    rotor_velocity: np.ndarray
    reaction_torque: np.ndarray
    drive_power: np.ndarray
    transmitted_power: np.ndarray


def run(shaft_velocity, load_inertia, load_torque, shaft_id, gear, rotor_inertia, rotor_torque,
        timestep, rotor_damping=0, load_damping=0, enabled=True, fixed=False) -> ShaftResult:
    """Advance with backward Euler drag and constant applied torques.

    Shaft velocity (env, shaft) and rotor torque (env, rotor) set shapes and
    precision. Load parameters and fixed broadcast over shafts; shaft_id,
    gear, rotor parameters and enabled over rotors. A -1 id or disabled lane
    disconnects the rotor. On reassignment, initial rotor speed is gear times
    the new shaft's initial speed; no engagement impulse is modeled. Fixed
    shafts start and end at rest. Load torque is signed and additive.

    Effective coefficients include the load. Drive torque excludes drag and
    load. Reaction acts on the rotor, support on the fixed shaft. Per-rotor
    powers are motor input and delivery to shaft, both at end speed.
    """
    speed, torque = map(np.asarray, (shaft_velocity, rotor_torque))
    dtype = speed.dtype
    if dtype not in (np.float32, np.float64) or torque.dtype != dtype:
        raise ValueError('expected matching float32 or float64 state')
    if speed.ndim != 2 or torque.ndim != 2 or speed.shape[0] != torque.shape[0]:
        raise ValueError('expected two matrices with matching environment counts')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    ids = np.broadcast_to(shaft_id, torque.shape)
    active = np.broadcast_to(enabled, torque.shape)
    locked = np.broadcast_to(fixed, speed.shape)
    if ids.dtype.kind not in 'iu' or active.dtype.kind != 'b' or locked.dtype.kind != 'b':
        raise ValueError('expected integer shaft ids and boolean masks')
    active = active & (ids != -1)
    if np.any(active & ((ids < 0) | (ids >= speed.shape[1]))):
        raise ValueError('invalid shaft id')
    index = (np.nonzero(active)[0], ids[active])

    def rotor(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), torque.shape)[active]

    def load(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), speed.shape)

    ratio, inertia, damping, effort = map(rotor, (gear, rotor_inertia, rotor_damping, torque))
    mass, drag, external = map(load, (load_inertia, load_damping, load_torque))
    if any(not np.isfinite(value).all() for value in (ratio, inertia, damping, effort, mass, drag, external, speed)):
        raise ValueError('expected finite shaft and connected rotor data')
    if any(np.any(value < 0) for value in (mass, drag, inertia, damping)):
        raise ValueError('negative inertia or damping')

    def combine(base, terms):
        total = base.copy()
        np.add.at(total, index, terms)
        return total

    squared = ratio**2
    mass = combine(mass, squared * inertia)
    drag = combine(drag, squared * damping)
    drive = combine(np.zeros_like(speed), ratio * effort)
    if np.any(~locked & (mass <= 0)):
        raise ValueError('free shaft requires positive effective inertia')
    initial = np.where(locked, 0, speed)
    net = external + drive - drag * initial
    acceleration = np.divide(net, mass + dt * drag, out=np.zeros_like(speed), where=~locked)
    velocity = initial + dt * acceleration
    support = np.where(locked, -net, 0)
    omega = np.zeros_like(torque)
    reaction = np.zeros_like(torque)
    power = np.zeros_like(torque)
    omega[active] = ratio * velocity[index]
    reaction[active] = inertia * ratio * acceleration[index] + damping * omega[active] - effort
    power[active] = effort * omega[active]
    return ShaftResult(mass, drag, drive, acceleration, velocity, support, omega, reaction, power, -reaction * omega)
