"""Batched DC supplies with resistive losses and shared regenerative loads."""

from typing import NamedTuple

import numpy as np


class BusResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    electrical_power: np.ndarray
    bus_power: np.ndarray
    bus_voltage: np.ndarray
    current: np.ndarray
    loss: np.ndarray
    storage_power: np.ndarray
    energy: np.ndarray


def _share(demand, budget):
    """Max-min fair allocation: freeze small requests and redistribute their surplus."""
    pending = demand > 0
    remaining = budget.copy()
    for _ in range(demand.shape[1]):
        count = np.maximum(pending.sum(axis=1), 1).astype(demand.dtype)
        share = remaining[:, None] / count[:, None]
        small = pending & (demand <= share)
        remaining -= np.where(small, demand, 0).sum(axis=1)
        pending &= ~small
    return np.where(pending, share, demand)


def run(actuator_moment, qvel, candidate_force, group_slots, energy, capacity, timestep,
        open_voltage, resistance, drive_budget, regen_budget, drive_efficiency=1, regen_efficiency=1,
        enabled=True) -> BusResult:
    """Advance one step, returning new storage energy without modifying inputs.

    Moment (env, motor, dof), qvel (env, dof), force (env, motor) and energy
    (env, group) share float32 or float64. Each motor occurs at most once in
    group_slots (group, slot), padded by -1. Efficiencies and boolean enabled
    broadcast over force; other parameters broadcast over energy (SI units).
    Disabled/unlisted motors produce zero; active stalled motors retain force.

    Positive electrical power draws from the bus, negative feeds it. Opposite
    requests offset before applying nonnegative terminal watt budgets. Empty
    storage forbids net draw, full forbids net return, neither forbids sharing.
    Only the excess direction is rationed, in one round per listed motor.
    For ideal source U and series R, use the high-voltage branch of
    P = (U - R I) I; storage pays U I including the resistive loss.
    """
    moment, speed, candidate, energy = map(np.asarray, (actuator_moment, qvel, candidate_force, energy))
    dtype = speed.dtype
    if dtype not in (np.float32, np.float64) or any(arr.dtype != dtype for arr in (moment, candidate, energy)):
        raise ValueError('expected matching float32 or float64 state')
    nenv, nu, nv = moment.shape
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('expected a matrix of actuator indices or -1')
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError('duplicate actuator')
    if speed.shape != (nenv, nv) or candidate.shape != (nenv, nu) or energy.shape != (nenv, len(slots)):
        raise ValueError('inconsistent state shapes')

    def parameter(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative parameter')
        return array

    capacity, dt, source, resistance, drive, regen = (
        parameter(value, energy.shape) for value in
        (capacity, timestep, open_voltage, resistance, drive_budget, regen_budget))
    if np.any(dt == 0) or np.any(source == 0) or not np.all((energy >= 0) & (energy <= capacity)):
        raise ValueError('expected positive timestep and voltage, energy within capacity')
    motor = parameter(drive_efficiency, candidate.shape)
    generator = parameter(regen_efficiency, candidate.shape)
    if np.any((motor == 0) | (motor > 1) | (generator == 0) | (generator > 1)):
        raise ValueError('expected efficiencies in (0, 1]')
    enabled = np.broadcast_to(enabled, candidate.shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    active = np.zeros_like(enabled)
    active[:, members] = enabled[:, members]
    moment = np.where(active[..., None], moment, 0)
    force = np.where(active, candidate, 0)
    if not all(np.isfinite(arr).all() for arr in (moment, speed, force)):
        raise ValueError('nonfinite active state')
    velocity = (moment @ speed[..., None])[..., 0]
    shaft = velocity * force
    requested = np.where(shaft >= 0, shaft / motor, shaft * generator)

    peak = np.divide(source / 2, resistance, out=np.full_like(source, np.inf), where=resistance > 0)
    discharge = np.minimum(energy / dt / source, peak)
    charge = (capacity - energy) / dt / source
    upper = discharge * (source - resistance * discharge)
    lower = charge * (source + resistance * charge)
    power = np.zeros_like(energy)
    for group, row in enumerate(slots):
        index = row[row >= 0]
        if not index.size:
            continue
        demand = requested[:, index]
        net = demand.sum(axis=1)
        target = np.clip(net, -np.minimum(regen[:, group], lower[:, group]),
                         np.minimum(drive[:, group], upper[:, group]))
        power[:, group] = target
        direction = np.sign(net - target)[:, None]
        directed = direction * demand
        budget = np.abs(target) - np.minimum(directed, 0).sum(axis=1)
        allowed = _share(np.maximum(directed, 0), budget)
        applied = np.where(direction > 0, allowed * motor[:, index], -allowed / generator[:, index])
        force[:, index] = np.divide(applied, velocity[:, index], out=force[:, index], where=directed > allowed)

    voltage = (source + np.sqrt(np.maximum(source**2 - 4 * resistance * power, 0))) / 2
    voltage = np.where(power == upper, source - resistance * discharge, voltage)
    current = power / voltage
    storage = source * current
    updated = np.clip(energy - dt * storage, 0, capacity)
    updated = np.where((power == upper) & (energy / dt / source <= peak), 0, updated)
    updated = np.where(power == -lower, capacity, updated)
    shaft = velocity * force
    electrical = np.where(shaft >= 0, shaft / motor, shaft * generator)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return BusResult(velocity, force, load, shaft, electrical, power, voltage, current,
                     resistance * current**2, storage, updated)
