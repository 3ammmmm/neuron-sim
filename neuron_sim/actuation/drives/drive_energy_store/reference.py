"""Finite elastic energy reservoirs shared by transmission axes."""

from typing import NamedTuple

import numpy as np


class StoreResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    unmet_force: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    charge_power: np.ndarray
    discharge_power: np.ndarray
    energy: np.ndarray
    loss: np.ndarray
    bypass_work: np.ndarray


def run(actuator_moment, qvel, requested_force, group_slots, energy, capacity, charge_limit, discharge_limit,
        dt, *, charge_efficiency=1, discharge_efficiency=1, bypass=False, reset=False, reset_energy=0) -> StoreResult:
    """Advance one fixed-velocity interval without mutating the input state.

    Moment (nenv, nu, nv), qvel (nenv, nv) and request (nenv, nu) share
    precision. Static group_slots (ngroup, nslot) lists each axis at most
    once, padded with -1. Unlisted axes are off. A listed bypass axis
    passes its request externally, recording signed work outside the store.

    Except for the per-axis bypass mask and scalar positive dt, parameters
    broadcast to (nenv, ngroup). Reset replaces energy before the interval.
    Limits and returned directional powers are nonnegative shaft watts.
    Negative work charges; positive work discharges. Limit each direction
    proportionally, allowing concurrent exchange subject to net headroom
    after efficiency. Zero capacity blocks both directions, not holding
    force at rest. Energy, interval loss and bypass work are in joules.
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
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError('duplicate actuator')
    shape = (nenv, len(slots))
    dt = np.asarray(dt, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a positive finite timestep')
    bypass = np.broadcast_to(bypass, request.shape)
    reset = np.broadcast_to(reset, shape)
    if bypass.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean masks')

    def parameter(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    start = np.where(reset, parameter(reset_energy), parameter(energy))
    capacity, charge_limit, discharge_limit = map(parameter, (capacity, charge_limit, discharge_limit))
    eta_in, eta_out = map(parameter, (charge_efficiency, discharge_efficiency))
    if not np.all(np.isfinite(capacity) & (start >= 0) & (start <= capacity)):
        raise ValueError('expected energy in [0, capacity]')
    if not np.all((charge_limit >= 0) & (discharge_limit >= 0)):
        raise ValueError('expected nonnegative power limits')
    if not np.all((eta_in > 0) & (eta_in <= 1) & (eta_out > 0) & (eta_out <= 1)):
        raise ValueError('expected efficiencies in (0, 1]')

    speed = (moment @ velocity[..., None])[..., 0]
    demand = np.where(bypass, 0, speed * request)
    force = np.zeros_like(request)
    charge = np.zeros(shape, dtype=dtype)
    discharge = np.zeros_like(charge)
    external = np.zeros_like(charge)
    end = np.empty_like(charge)
    for group, row in enumerate(slots):
        axes = row[row >= 0]
        power = demand[:, axes]
        braking = np.maximum(-power, 0).sum(axis=1)
        driving = np.maximum(power, 0).sum(axis=1)
        available = start[:, group]
        room = capacity[:, group] - available
        enabled = capacity[:, group] > 0
        incoming = np.where(enabled, np.minimum(braking, charge_limit[:, group]), 0)
        outgoing = np.where(enabled, np.minimum(driving, discharge_limit[:, group]), 0)
        gain = eta_in[:, group] * dt
        cost = dt / eta_out[:, group]
        delta = incoming * gain - outgoing * cost
        incoming = np.where(delta > room, (room + outgoing * cost) / gain, incoming)
        outgoing = np.where(delta < -available, (available + incoming * gain) / cost, outgoing)
        scale_in = np.divide(incoming, braking, out=np.ones_like(braking), where=braking > 0)
        scale_out = np.divide(outgoing, driving, out=np.ones_like(driving), where=driving > 0)
        scale = np.where(power < 0, scale_in[:, None], np.where(power > 0, scale_out[:, None], 1))
        force[:, axes] = request[:, axes] * scale
        actual = speed[:, axes] * force[:, axes]
        stored = np.where(bypass[:, axes], 0, actual)
        charge[:, group] = np.maximum(-stored, 0).sum(axis=1)
        discharge[:, group] = np.maximum(stored, 0).sum(axis=1)
        external[:, group] = np.where(bypass[:, axes], actual, 0).sum(axis=1) * dt
        change = charge[:, group] * gain - discharge[:, group] * cost
        end[:, group] = np.where(delta <= -available, 0,
                                 np.where(delta >= room, capacity[:, group], available + change))

    end = np.clip(end, 0, capacity)
    loss = charge * dt * (1 - eta_in) + discharge * (dt / eta_out) * (1 - eta_out)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return StoreResult(speed, force, request - force, load, speed * force, charge, discharge, end, loss, external)
