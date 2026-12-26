"""Compliant point drives with per-drive energy carried between substeps."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class AnchorBudget(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction_force: np.ndarray
    work: np.ndarray
    balance: np.ndarray


def pbd_anchor_budget(timestep, position, velocity, acceleration, inv_mass, bindings,
                      previous_anchor, current_anchor, compliance, valid, constraint_valid,
                      balance, capacity, recovery, *, reset=None) -> AnchorBudget:
    """Advance one substep, visiting shared (node, drive) pairs once in table order.

    Anchor endpoints (E,C,3) are prescribed, even on partial response. Scale
    the whole force, not the travel. Work is minus the committed reaction on
    the anchor dotted with travel. Each row immediately sees earlier node
    corrections and account changes. A limited row exhausts its account exactly.
    Compliance and constraint_valid are (E,C).

    Accounts (E,D) store joules; reset refills selected accounts before solving.
    Recovery is a fraction in [0,1]. Disabled, invalid and fixed bindings do
    nothing. Supply fresh endpoints on reactivation; no hidden motion history.
    Pass position, velocity and balance back for the next (possibly different) dt.
    """
    dtype = position.dtype
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    unit_mass = np.where(inv_mass > 0, 1, inv_mass)
    prediction = pbd_predict(step, position, velocity, unit_mass, acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if bindings.ndim != 2 or bindings.shape[1] != 2 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (node, drive) pairs')
    if (balance.ndim != 2 or len(balance) != len(position) or capacity.shape != balance.shape
            or recovery.shape != balance.shape):
        raise ValueError('expected (E,D) account arrays')
    nodes, drives = bindings.T
    if np.any(bindings < 0) or np.any(nodes >= position.shape[1]) or np.any(drives >= balance.shape[1]):
        raise ValueError('binding index out of range')
    shape = (len(position), len(bindings))
    if (constraint_valid.shape != shape or constraint_valid.dtype != np.bool_ or compliance.shape != shape
            or previous_anchor.shape != shape + (3,) or current_anchor.shape != previous_anchor.shape):
        raise ValueError('expected (E,C,3) anchors, (E,C) compliance and boolean mask')
    arrays = (previous_anchor, current_anchor, compliance, balance, capacity, recovery)
    if any(array.dtype != dtype for array in arrays):
        raise TypeError('anchor and account precision must match particle precision')
    if reset is not None and (reset.shape != balance.shape or reset.dtype != np.bool_):
        raise ValueError('expected boolean (E,D) reset')
    remaining = balance.copy() if reset is None else np.where(reset, capacity, balance)
    if not np.all(np.isfinite(capacity) & (remaining >= 0) & (remaining <= capacity)
                  & (recovery >= 0) & (recovery <= 1)):
        raise ValueError('expected 0 <= balance <= finite capacity and recovery in [0,1]')
    active = constraint_valid & prediction.dynamic[:, nodes]
    if (not np.isfinite(previous_anchor[active]).all() or not np.isfinite(current_anchor[active]).all()
            or not np.all(np.isfinite(compliance[active]) & (compliance[active] >= 0))):
        raise ValueError('expected finite active anchors and finite nonnegative compliance')

    projected = prediction.predicted_position.copy()
    reaction = np.zeros_like(current_anchor)
    work = np.zeros_like(compliance)
    for row, (node, drive) in enumerate(bindings):
        env = np.flatnonzero(active[:, row])
        available = remaining[env, drive]
        travel = current_anchor[env, row] - previous_anchor[env, row]
        response = inv_mass[env, node] * (step * step)
        error = projected[env, node] - current_anchor[env, row]
        target = error / (response + compliance[env, row])[:, None]
        requested = -np.sum(target * travel, axis=1)
        limited = requested > available
        scale = np.divide(available, requested, out=np.ones_like(available), where=limited)
        committed = target * scale[:, None]
        actual = -np.sum(committed * travel, axis=1)
        reaction[env, row] = committed
        work[env, row] = actual
        projected[env, node] -= response[:, None] * committed
        debit = np.where(actual >= 0, actual, actual * recovery[env, drive])
        remaining[env, drive] = np.where(limited, 0, np.minimum(available - debit, capacity[env, drive]))

    speed = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
    return AnchorBudget(prediction.predicted_position, projected, speed, reaction, work, remaining)
