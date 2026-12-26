"""One-step energy allocation for coupled implicit transmission PD."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd


class EnergyResult(NamedTuple):
    unlimited_force: np.ndarray
    predicted_qvel: np.ndarray
    predicted_work: np.ndarray
    demand: np.ndarray
    scale: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    qvel: np.ndarray
    actual_work: np.ndarray
    spent: np.ndarray
    recovered: np.ndarray
    dissipated: np.ndarray
    energy: np.ndarray


def step(inertia, actuator_moment, actuator_length, qvel, target_length, target_velocity, kp, kd,
         timestep, group_slots, energy, capacity, regen_limit=0, enabled=True, qfrc_applied=0) -> EnergyResult:
    """Return the response and new energy history without modifying the inputs.

    As in transmission_pd, M is SPD (nenv, nv, nv), J is (nenv, nu, nv),
    and targets and J stay fixed. qvel is (nenv, nv). Integer group_slots
    lists each drive at most once, with -1 padding; unlisted or disabled
    drives are off. Energy, capacity and per-step regeneration limit are
    in joules and broadcast to (nenv, ngroup), as are all group results.

    Work is force times semi-implicit displacement h J v_end. Allocate
    once against positive predicted work, never netting braking against
    demand. Zero energy suppresses only positive work; empty groups keep
    unit scale and unchanged energy. Recompute signed work after scaling:
    coupling can change signs or exceed the prediction, so debit actual
    positive work down to zero, then store braking up to both limits.
    Excess braking dissipates. Pass result.energy to the next step.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    moment = np.asarray(actuator_moment, dtype=dtype)
    qvel = np.asarray(qvel, dtype=dtype)
    if moment.ndim != 3 or qvel.shape != moment.shape[::2]:
        raise ValueError('Expected batched moment and generalized velocity')
    nenv, nu, _ = moment.shape
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('Expected a matrix of drive indices or -1')
    groups, columns = np.nonzero(slots >= 0)
    members = slots[groups, columns]
    if np.unique(members).size != members.size:
        raise ValueError('Duplicate drive in group slots')
    membership = np.zeros((len(slots), nu), dtype=dtype)
    membership[groups, members] = 1
    active = np.broadcast_to(enabled, (nenv, nu)) & membership.any(axis=0)
    energy, capacity, regen_limit = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, len(slots)))
        for value in (energy, capacity, regen_limit)
    )
    if not np.all((energy >= 0) & (energy <= capacity) & (regen_limit >= 0)):
        raise ValueError('Expected energy in [0, capacity] and nonnegative regeneration limit')
    timestep = np.asarray(timestep, dtype=dtype)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    applied = np.asarray(qfrc_applied, dtype=dtype)

    def shaft_velocity(velocity):
        return (moment @ velocity[..., None])[..., 0]

    raw, _, _, delta = transmission_pd.step(
        inertia, moment, actuator_length, shaft_velocity(qvel), target_length, target_velocity,
        kp, kd, timestep, enabled=active, qfrc_applied=applied,
    )
    predicted_qvel = qvel + delta
    predicted_work = timestep * raw * shaft_velocity(predicted_qvel)
    demand = np.maximum(predicted_work, 0) @ membership.T
    scale = np.divide(energy, demand, out=np.ones_like(demand), where=demand > energy)
    force = raw * np.where(predicted_work > 0, scale @ membership, 1)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    lower, failed = _chol.factor(inertia)
    if np.any(failed):
        raise ValueError('Expected positive definite inertia')
    actual_qvel = qvel + _chol.solve(lower, timestep * (load + applied))
    actual_work = timestep * force * shaft_velocity(actual_qvel)
    spent = np.maximum(actual_work, 0) @ membership.T
    braking = np.maximum(-actual_work, 0) @ membership.T
    remaining = np.maximum(energy - spent, 0)
    recovered = np.minimum(braking, np.minimum(regen_limit, capacity - remaining))
    return EnergyResult(raw, predicted_qvel, predicted_work, demand, scale, force, load, actual_qvel,
                        actual_work, spent, recovered, braking - recovered, remaining + recovered)
