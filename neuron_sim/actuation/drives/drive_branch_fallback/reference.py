"""Weighted torque sharing between parallel branches on independent shafts."""

from typing import NamedTuple

import numpy as np


class BranchResult(NamedTuple):
    branch_torque: np.ndarray
    unmet: np.ndarray
    shaft_torque: np.ndarray
    recovery: np.ndarray


def run(request, available, positive_capacity, negative_capacity, weight,
        recovery=1., recovery_step=1.) -> BranchResult:
    """Allocate one step of signed (nenv, naxis) float32 or float64 requests.

    Boolean available adds a final branch axis. All other arguments broadcast
    to that shape. Both capacities are nonnegative magnitudes. Zero weight
    excludes a branch. Feed recovery back on the next step: unavailable
    branches reset to zero, others add recovery_step up to one before sharing.
    This fraction scales both capacity and weight, even after a sign change.
    History defaults to fully online. unmet is signed request minus actual.
    """
    request, available = np.asarray(request), np.asarray(available)
    if request.ndim != 2 or request.dtype not in (np.float32, np.float64) or not np.isfinite(request).all():
        raise ValueError('expected finite (nenv, naxis) float32 or float64 request')
    if available.ndim != 3 or available.shape[:2] != request.shape or available.dtype != np.bool_:
        raise ValueError('expected boolean (nenv, naxis, nbranch) availability')

    def parameter(value):
        value = np.broadcast_to(np.asarray(value, dtype=request.dtype), available.shape)
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('expected finite nonnegative branch parameters')
        return value

    positive, negative, weight = map(parameter, (positive_capacity, negative_capacity, weight))
    recovery, increment = map(parameter, (recovery, recovery_step))
    if np.any(recovery > 1) or np.any(increment > 1):
        raise ValueError('expected recovery fractions in [0, 1]')
    recovery = np.where(available, np.minimum(recovery + increment, 1), 0)
    demand = request[..., None]
    capacity = np.where(demand < 0, negative, positive) * recovery
    free = np.where(capacity > 0, weight * recovery, 0)
    locked = np.zeros_like(capacity)
    magnitude = locked
    for _ in range(available.shape[-1]):
        remaining = np.maximum(np.abs(demand) - locked.sum(axis=-1, keepdims=True), 0)
        total = free.sum(axis=-1, keepdims=True)
        fraction = np.divide(free, total, out=np.zeros_like(free), where=total > 0)
        share = remaining * fraction
        magnitude = locked + np.minimum(share, capacity)
        saturated = share > capacity
        locked = np.where(saturated, capacity, locked)
        free = np.where(saturated, 0, free)

    branch = np.where(magnitude > 0, np.copysign(magnitude, demand), 0)
    shaft = branch.sum(axis=-1)
    return BranchResult(branch, request - shaft, shaft, recovery)
