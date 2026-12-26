"""Shared mechanical power budgets for a batched transmission."""

from typing import NamedTuple

import numpy as np


class PowerResult(NamedTuple):
    actuator_velocity: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    shaft_power: np.ndarray
    drive_used: np.ndarray
    regen_used: np.ndarray
    drive_limited: np.ndarray
    regen_limited: np.ndarray
    limited: np.ndarray


def run(actuator_moment, qvel, candidate_force, group_slots, drive_budget, regen_budget, enabled=True) -> PowerResult:
    """Limit positive and negative shaft power independently at the current qvel.

    Moment (nenv, nu, nv), qvel (nenv, nv) and candidate force (nenv, nu)
    share float32 or float64 precision. Integer group_slots (ngroup, nslot)
    lists each actuator at most once; -1 is padding. Unlisted and disabled
    actuators contribute nothing. Boolean enabled broadcasts to (nenv, nu).

    Nonnegative budgets broadcast to (nenv, ngroup). Group usage is the
    nonnegative magnitude in each direction after scaling; shaft_power is
    signed. Only strict excess sets a group bit and limits its corresponding
    channels. Zero-power channels retain their force even at zero budget.
    """
    moment, qvel, candidate = map(np.asarray, (actuator_moment, qvel, candidate_force))
    dtype = qvel.dtype
    if dtype not in (np.float32, np.float64) or moment.dtype != dtype or candidate.dtype != dtype:
        raise ValueError('expected matching float32 or float64 arrays')
    nenv, nu, nv = moment.shape
    if qvel.shape != (nenv, nv) or candidate.shape != (nenv, nu):
        raise ValueError('inconsistent velocity or candidate force shape')
    slots = np.asarray(group_slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or np.any(slots < -1) or np.any(slots >= nu):
        raise ValueError('expected a matrix of actuator indices or -1')
    members = slots[slots >= 0]
    if np.unique(members).size != members.size:
        raise ValueError('duplicate actuator in group slots')
    active = np.zeros(candidate.shape, dtype=bool)
    active[:, members] = True
    enabled = np.broadcast_to(enabled, candidate.shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean enabled')
    active &= enabled
    moment = np.where(active[..., None], moment, 0)
    velocity = (moment @ qvel[..., None])[..., 0]
    force = np.where(active, candidate, 0)
    power = velocity * force
    limited = np.zeros_like(active)

    def apply_direction(signed_power, budget):
        shape = (nenv, len(slots))
        budget = np.broadcast_to(np.asarray(budget, dtype=dtype), shape)
        if not np.all(budget >= 0):
            raise ValueError('expected nonnegative power budgets')
        used = np.zeros(shape, dtype=dtype)
        exceeded = np.zeros(shape, dtype=bool)
        for group, row in enumerate(slots):
            index = row[row >= 0]
            demand = np.maximum(signed_power[:, index], 0)
            total = demand.sum(axis=1)
            excess = total > budget[:, group]
            exceeded[:, group] = excess
            scale = np.divide(budget[:, group], total, out=np.ones_like(total), where=excess)
            affected = (demand > 0) & excess[:, None]
            limited[:, index] |= affected
            force[:, index] *= np.where(affected, scale[:, None], 1)
            actual = velocity[:, index] * force[:, index]
            used[:, group] = np.where(demand > 0, np.abs(actual), 0).sum(axis=1)
        return used, exceeded

    drive_used, drive_limited = apply_direction(power, drive_budget)
    regen_used, regen_limited = apply_direction(-power, regen_budget)
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return PowerResult(velocity, force, load, velocity * force, drive_used, regen_used,
                       drive_limited, regen_limited, limited)
