"""Directional mobility under supplied bilateral constraints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class TaskResponse(NamedTuple):
    free: np.ndarray
    efc_force: np.ndarray
    qfrc_constraint: np.ndarray
    constrained: np.ndarray
    mobility: np.ndarray
    effective_mass: np.ndarray
    reachable: np.ndarray
    valid: np.ndarray


def _eliminate(lower, jac, reg, active, task, free, mobility, valid):
    """Project [L^-1 task, 0] onto the null space of [J L^-T, sqrt(R)].

    For M = L L.T, the row Gram matrix is J M^-1 J.T + R. Use the
    unsquared singular values for rank and the squared projected norm for
    mobility. Both rank and reachability use relative norm cutoff
    (nv + nrow) * eps against the largest singular value and load norm.
    """
    nrow, nv = jac.shape[1:]
    whitened = np.linalg.solve(lower, jac.swapaxes(1, 2)).swapaxes(1, 2)
    soft = np.sqrt(reg)[..., None] * np.eye(nrow, dtype=task.dtype)
    rows = np.concatenate((whitened, soft), axis=2)
    valid = valid & np.isfinite(rows).all(axis=(1, 2))
    left, singular, right = np.linalg.svd(np.where(valid[:, None, None], rows, 0))
    rtol = np.finfo(task.dtype).eps * (nv + nrow)
    retained = singular > rtol * singular[:, :1]
    load = np.linalg.solve(lower, task[..., None])
    components = (right[:, :, :nv] @ load)[..., 0]
    weights = np.divide(-components[:, :nrow], singular, out=np.zeros_like(reg), where=retained)
    force = np.where(active, (left @ weights[..., None])[..., 0], 0)
    components[:, :nrow] = np.where(retained, 0, components[:, :nrow])
    energy = np.sum(components**2, axis=1)
    valid &= np.isfinite(energy) & np.isfinite(singular).all(axis=1)
    mobile = energy > rtol**2 * mobility
    projected = right[:, :, :nv].swapaxes(1, 2) @ components[..., None]
    response = np.linalg.solve(lower.swapaxes(1, 2), projected)[..., 0]
    restricted = retained.any(axis=1)
    constrained = np.where(restricted[:, None], np.where(mobile[:, None], response, 0), free)
    mobility = np.where(restricted, np.where(mobile, energy, 0), mobility)
    return force, constrained, mobility, valid


def run(mass, direction, efc_J, efc_R, active) -> TaskResponse:
    """Solve M x = direction + J.T f, J x + R f = 0, without contact selection.

    M is SPD (nenv, nv, nv), float32/64. Each (nenv, nv) direction is
    used as supplied, not normalized. J has shape (nenv, nrow, nv);
    nonnegative diagonal R and boolean active have shape (nenv, nrow).
    Inactive slots are ignored and return zero force. Redundant hard rows
    share the minimum-norm force. Mobility is direction.T x; its reciprocal
    is zero by convention for locked or zero directions. Invalid environments
    (bad active data, non-SPD mass or nonfinite arithmetic) return all zeros.
    """
    mass = np.asarray(mass)
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or mass.ndim != 3 or mass.shape[1] != mass.shape[2]:
        raise ValueError("Expected square float32/64 mass matrices")
    nenv, nv = mass.shape[:2]
    task, jac, reg = (np.asarray(value, dtype=dtype) for value in (direction, efc_J, efc_R))
    active = np.asarray(active)
    if task.shape != (nenv, nv) or jac.ndim != 3 or jac.shape[0] != nenv or jac.shape[2] != nv:
        raise ValueError("Incompatible direction or efc_J shape")
    if reg.shape != jac.shape[:2] or active.shape != reg.shape or active.dtype != bool:
        raise ValueError("Expected efc_R and boolean active per row")

    jac = np.where(active[..., None], jac, 0)
    reg = np.where(active, reg, 0)
    valid = np.all(np.isfinite(mass) & (mass == mass.swapaxes(1, 2)), axis=(1, 2))
    valid &= np.isfinite(task).all(axis=1) & np.isfinite(jac).all(axis=(1, 2))
    valid &= np.all(np.isfinite(reg) & (reg >= 0), axis=1)
    identity = np.eye(nv, dtype=dtype)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        lower, failed = _chol.factor(np.where(valid[:, None, None], mass, identity))
        valid &= ~failed & np.isfinite(lower).all(axis=(1, 2))
        lower = np.where(valid[:, None, None], lower, identity)
        task = np.where(valid[:, None], task, 0)
        free = _chol.solve(lower, task)
        mobility = np.sum(task * free, axis=1)
        valid &= np.isfinite(mobility)
        if jac.shape[1]:
            force, constrained, mobility, valid = _eliminate(lower, jac, reg, active, task, free, mobility, valid)
        else:
            force, constrained = np.zeros_like(reg), free
        reaction = (jac.swapaxes(1, 2) @ force[..., None])[..., 0]
        reachable = mobility > 0
        reaction = np.where(reachable[:, None], reaction, -task)
        effective = np.divide(1, mobility, out=np.zeros_like(mobility), where=reachable)
    vectors = free, force, reaction, constrained
    for vector in vectors:
        valid &= np.isfinite(vector).all(axis=1)
    valid &= np.isfinite(mobility) & np.isfinite(effective)
    return TaskResponse(*(np.where(valid[:, None], vector, 0) for vector in vectors),
                        np.where(valid, mobility, 0), np.where(valid, effective, 0), reachable & valid, valid)
