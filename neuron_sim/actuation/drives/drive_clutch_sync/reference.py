"""Finite-rate friction clutches between independent pairs of shafts."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.drives.drive_slew import reference as drive_slew


class ClutchSyncResult(NamedTuple):
    rotor_velocity: np.ndarray
    qvel: np.ndarray
    pressure: np.ndarray
    sync_impulse: np.ndarray
    impulse: np.ndarray
    actuator_force: np.ndarray
    dissipated_work: np.ndarray
    released: np.ndarray
    sliding: np.ndarray
    locked: np.ndarray
    history: np.ndarray


def run(rotor_velocity, qvel, previous, ctrl, timestep, rotor_inertia, load_inertia,
        torque_limit, rise, fall) -> ClutchSyncResult:
    """Advance free rotor/load velocities once, after any external torques.

    Velocities, previous pressure and ctrl are matching (nenv, nu) float32
    or float64 arrays. Other parameters broadcast to that shape except for
    scalar timestep (seconds). Pressure slews toward ctrl clipped to [0, 1]
    at rise/fall per second. Feed history back as previous, not the target.

    End pressure scales full torque_limit for this step. Positive impulse
    transfers momentum from rotor to load. actuator_force is the corresponding
    mean load torque, already applied. Zero capacity releases even at equal
    speeds; otherwise exact capacity suffices to lock. Work is kinetic energy
    lost to friction in this step. Inputs are not modified.
    """
    dtype = qvel.dtype
    if qvel.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected (nenv, nu) float32 or float64 velocities')
    for state in (qvel, rotor_velocity, previous, ctrl):
        if state.shape != qvel.shape or state.dtype != dtype or not np.isfinite(state).all():
            raise ValueError('expected matching finite state and control arrays')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar timestep')
    rotor_inertia, load_inertia, torque_limit = (
        np.broadcast_to(np.asarray(value, dtype=dtype), qvel.shape)
        for value in (rotor_inertia, load_inertia, torque_limit)
    )
    if (not all(np.isfinite(value).all() for value in (rotor_inertia, load_inertia, torque_limit))
            or np.any(rotor_inertia <= 0) or np.any(load_inertia <= 0) or np.any(torque_limit < 0)):
        raise ValueError('expected finite positive inertias and nonnegative torque limits')

    engagement = drive_slew.run(previous, ctrl, dt, rise, fall, 0, 1)
    budget = dt * torque_limit * engagement.ctrl
    slip = rotor_velocity - qvel
    sync = slip / (1 / rotor_inertia + 1 / load_inertia)
    released = budget == 0
    locked = ~released & (np.abs(sync) <= budget)
    sliding = ~released & ~locked
    impulse = np.clip(sync, -budget, budget)
    rotor = rotor_velocity - impulse / rotor_inertia
    load = qvel + impulse / load_inertia
    common = np.where(rotor_inertia >= load_inertia, rotor, load)
    rotor = np.where(locked, common, rotor)
    load = np.where(locked, common, load)
    work = 0.5 * impulse * (slip + (rotor - load))
    return ClutchSyncResult(rotor, load, engagement.ctrl, sync, impulse, impulse / dt, work,
                            released, sliding, locked, engagement.history)
