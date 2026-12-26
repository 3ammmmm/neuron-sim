"""Batched directional mobility under ideal degree-of-freedom locks."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class TaskEffectiveMass(NamedTuple):
    unit_direction: np.ndarray
    generalized_response: np.ndarray
    directional_response: np.ndarray
    effective_mass: np.ndarray
    reachable: np.ndarray


def _factor(matrix):
    lower, failed = _chol.factor(matrix)
    pivots = lower.diagonal(axis1=1, axis2=2) ** 2
    cutoff = matrix.shape[1] * np.finfo(matrix.dtype).eps * matrix.diagonal(axis1=1, axis2=2)
    valid = ~failed & np.all(np.isfinite(pivots) & (pivots > cutoff), axis=1)
    return lower, valid


def task_effective_mass(mass, jacobian, direction, dof_mask) -> TaskEffectiveMass:
    """Apply one unit task load per environment; True denotes a free DOF.

    Inputs are (batch, nv, nv), (batch, task, nv), (batch, task) and
    boolean (batch, nv). For unit u solve M_ff x_f = J_f.T u, x_locked = 0.
    Reachability means positive projected mobility u.T J x, not full task rank.
    Zero/nonfinite directions normalize to zero. Invalid data, unresolved
    Cholesky pivots, null loads and unrepresentable results give zero response,
    infinite mass and False. Direction normalization is independent of locks.
    """
    mass, jacobian, direction, dof_mask = map(np.asarray, (mass, jacobian, direction, dof_mask))
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or jacobian.dtype != dtype or direction.dtype != dtype:
        raise ValueError("mass, jacobian and direction must share float32 or float64 dtype")
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2]:
        raise ValueError("expected mass of shape (batch, nv, nv)")
    batch, nv = mass.shape[:2]
    if dof_mask.shape != (batch, nv) or dof_mask.dtype != np.bool_:
        raise ValueError("expected boolean dof_mask of shape (batch, nv)")
    if jacobian.ndim != 3 or jacobian.shape[::2] != (batch, nv) or direction.shape != jacobian.shape[:2]:
        raise ValueError("expected jacobian (batch, task, nv) and direction (batch, task)")

    clean = np.where(np.isfinite(direction).all(axis=1, keepdims=True), direction, 0)
    scale = np.max(np.abs(clean), axis=1, keepdims=True, initial=0)
    with np.errstate(under="ignore"):
        scaled = clean / np.where(scale > 0, scale, 1)
        norm = np.sqrt(np.sum(scaled * scaled, axis=1, keepdims=True))
        unit = scaled / np.where(norm > 0, norm, 1)

    valid = np.isfinite(mass).all(axis=(1, 2)) & np.isfinite(jacobian).all(axis=(1, 2))
    valid &= (mass == mass.swapaxes(1, 2)).all(axis=(1, 2))
    identity = np.eye(nv, dtype=dtype)
    matrix = np.where(valid[:, None, None], mass, identity)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        lower, positive = _factor(matrix)
        valid &= positive
        if not dof_mask.all():
            free = dof_mask[:, :, None] & dof_mask[:, None, :]
            lower, positive = _factor(np.where(free, matrix, identity))
            valid &= positive

        terms = jacobian * unit[:, :, None]
        load = np.where(dof_mask & valid[:, None], terms.sum(axis=1), 0)
        noise = jacobian.shape[1] * np.finfo(dtype).eps * np.abs(terms).sum(axis=1)
        resolved = (np.abs(load) > noise).any(axis=1)
        response = _chol.solve(lower, load)
        mobility = np.sum(load * response, axis=1)
        effective = np.divide(1, mobility, out=np.full_like(mobility, np.inf), where=mobility > 0)
    reachable = resolved & np.isfinite(response).all(axis=1) & np.isfinite(effective) & (effective > 0)
    return TaskEffectiveMass(unit, np.where(reachable[:, None], response, 0),
                             np.where(reachable, mobility, 0), np.where(reachable, effective, np.inf), reachable)
