"""Shared regenerative braking with a charge sink and a thermal dump load."""

from typing import NamedTuple

import numpy as np


class DiversionResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    unmet_force: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    shared_power: np.ndarray
    supply_power: np.ndarray
    charge_power: np.ndarray
    dump_power: np.ndarray
    energy: np.ndarray
    temperature: np.ndarray


def run(actuator_moment, qvel, requested_force, group_slots, energy, capacity, charge_limit,
        dump_limit, temperature, dt, ambient, heat_capacity, conductance, onset, cutoff) -> DiversionResult:
    """Settle one constant-speed interval on ideal, independent buses.

    Moment (env, actuator, dof), qvel (env, dof) and signed force (env,
    actuator) share precision. Static integer group_slots lists each actuator
    at most once, padded by -1. Unlisted requests are wholly unmet. Group
    parameters broadcast to (env, group); dt is a positive scalar in seconds.

    Negative shaft watts first offset positive loads; an external supply
    covers any deficit. Surplus charges storage (J), then heats the dump.
    Its watt limit fades linearly from onset to cutoff at entry temperature.
    Scale braking forces proportionally only if some surplus is rejected.
    Group powers are nonnegative watts. Feed back energy and temperature;
    cooling uses heat_capacity (J/K) and conductance (W/K) even when idle.
    """
    moment, velocity, request = map(np.asarray, (actuator_moment, qvel, requested_force))
    dtype = velocity.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or request.dtype != dtype:
        raise ValueError('expected matching float32 or float64 inputs')
    nenv, nu, nv = moment.shape
    if velocity.shape != (nenv, nv) or request.shape != (nenv, nu):
        raise ValueError('inconsistent transmission shapes')
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('invalid group slots')
    groups, positions = np.nonzero(slots >= 0)
    members = slots[groups, positions]
    if np.unique(members).size != members.size:
        raise ValueError('duplicate actuator')
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')

    def parameter(value):
        array = np.asarray(value, dtype=dtype)
        if not np.isfinite(array).all():
            raise ValueError('expected finite group parameters')
        return np.broadcast_to(array, (nenv, len(slots)))

    energy, capacity, charge_limit, dump_limit = map(parameter, (energy, capacity, charge_limit, dump_limit))
    temperature, ambient, heat_capacity, conductance, onset, cutoff = map(
        parameter, (temperature, ambient, heat_capacity, conductance, onset, cutoff))
    if not all(np.isfinite(value).all() for value in (moment, velocity, request)):
        raise ValueError('expected finite inputs')
    if np.any((energy < 0) | (energy > capacity) | (charge_limit < 0) | (dump_limit < 0)):
        raise ValueError('invalid stored energy or power limits')
    if np.any((heat_capacity <= 0) | (conductance < 0) | (onset >= cutoff)):
        raise ValueError('invalid thermal parameters')

    speed = (moment @ velocity[..., None])[..., 0]
    power = speed * request
    drive = np.zeros_like(energy)
    regen = np.zeros_like(energy)
    demand = power[:, members]
    np.add.at(drive, (slice(None), groups), np.maximum(demand, 0))
    np.add.at(regen, (slice(None), groups), np.maximum(-demand, 0))
    shared = np.minimum(drive, regen)
    surplus = regen - shared
    room = (capacity - energy) / dt
    charge = np.minimum(surplus, np.minimum(room, charge_limit))
    updated = np.where(charge == room, capacity, np.minimum(capacity, energy + charge * dt))
    fade = np.clip((cutoff - temperature) / (cutoff - onset), 0, 1)
    remaining = surplus - charge
    dump = np.minimum(remaining, dump_limit * fade)
    accepted = np.minimum(regen, shared + charge + dump)
    scale = np.divide(accepted, regen, out=np.ones_like(regen), where=dump < remaining)
    force = np.zeros_like(request)
    force[:, members] = request[:, members] * np.where(demand < 0, scale[:, groups], 1)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]

    decay = conductance * dt / heat_capacity
    fraction = -np.expm1(-decay)
    gain = np.divide(fraction, decay, out=np.ones_like(decay), where=decay > 0)
    end = temperature + (ambient - temperature) * fraction + dump * dt / heat_capacity * gain
    return DiversionResult(speed, force, request - force, load, speed * force, shared, drive - shared,
                           charge, dump, updated, end)
