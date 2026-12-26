"""Persistent energy tanks for implicit transmission PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.actuation.pd.implicit_pd_energy_budget import reference as implicit_pd_energy_budget


class TankResult(NamedTuple):
    unlimited_force: np.ndarray
    predicted_work: np.ndarray
    demand: np.ndarray
    scale: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    qvel: np.ndarray
    actual_work: np.ndarray
    spent: np.ndarray
    braking: np.ndarray
    recovered: np.ndarray
    overflow: np.ndarray
    dissipated: np.ndarray
    energy: np.ndarray


def step(inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity, kp, kd,
         timestep, group_slots, energy, capacity, recovery_ratio, *, reset=False, initial_energy=0,
         enabled=True, qfrc_applied=0) -> TankResult:
    """Advance one frame using the shapes and fixed J of implicit_pd_energy_budget.

    Each group owns a tank (nenv, ngroup), in joules. Reset (per environment
    or per tank) selects initial_energy before allocation, even if disabled.
    Disabled drives do no work. Feed energy and qvel back on the next frame.

    Scale is the first-pass positive-work allocation. If coupling makes a
    group overspend, cut its now injecting drives and solve again, without
    refitting other forces. Every pass removes at least one drive. Only
    final h * force * J @ v_end is settled. Braking cannot finance this
    frame; dissipated includes conversion loss and rejected charge (overflow).
    """
    inertia = np.asarray(inertia)
    slots = np.asarray(group_slots)
    if inertia.ndim != 3 or slots.ndim != 2:
        raise ValueError('Expected batched inertia and a group slot matrix')
    dtype = inertia.dtype
    shape = (len(inertia), len(slots))
    energy, capacity, recovery_ratio, initial_energy = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        for value in (energy, capacity, recovery_ratio, initial_energy)
    )
    reset = np.asarray(reset)
    if reset.dtype != np.bool_ or np.asarray(enabled).dtype != np.bool_:
        raise ValueError('Expected boolean reset and enabled masks')
    if reset.ndim == 1:
        reset = reset[:, None]
    available = np.where(np.broadcast_to(reset, shape), initial_energy, energy)
    if not np.all(np.isfinite(capacity) & (recovery_ratio >= 0) & (recovery_ratio <= 1)):
        raise ValueError('Expected finite capacity and recovery ratio in [0, 1]')
    request = implicit_pd_energy_budget.step(
        inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity, kp, kd,
        timestep, slots, available, capacity, enabled=enabled, qfrc_applied=qfrc_applied,
    )
    force, load, velocity = request.actuator_force, request.qfrc_actuator, request.qvel
    work, spent, braking = request.actual_work, request.spent, request.dissipated
    if np.any(spent > available):
        moment, velocity0, applied, dt = (
            np.asarray(value, dtype=dtype) for value in (actuator_moment, qvel, qfrc_applied, timestep)
        )
        dt = dt.reshape(-1, 1)
        membership = np.zeros((len(slots), force.shape[1]), dtype=dtype)
        groups, columns = np.nonzero(slots >= 0)
        membership[groups, slots[groups, columns]] = 1
        lower, _ = _chol.factor(inertia)
        for _ in range(force.shape[1]):
            cut = ((spent > available) @ membership > 0) & (work > 0)
            force = np.where(cut, 0, force)
            load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
            velocity = velocity0 + _chol.solve(lower, dt * (load + applied))
            work = dt * force * (moment @ velocity[..., None])[..., 0]
            spent = np.maximum(work, 0) @ membership.T
            braking = np.maximum(-work, 0) @ membership.T
            if not np.any(spent > available):
                break

    remaining = available - spent
    charge = recovery_ratio * braking
    recovered = np.minimum(charge, capacity - remaining)
    balance = np.minimum(capacity, remaining + recovered)
    return TankResult(request.unlimited_force, request.predicted_work, request.demand, request.scale,
                      force, load, velocity, work, spent, braking, recovered, charge - recovered,
                      braking - recovered, balance)
