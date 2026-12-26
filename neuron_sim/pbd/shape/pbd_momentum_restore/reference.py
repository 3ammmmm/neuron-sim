"""Constrained momentum recovery from a post-projection particle snapshot."""

from typing import NamedTuple

import numpy as np


class MomentumRestore(NamedTuple):
    center: np.ndarray
    linear_delta: np.ndarray
    angular_delta: np.ndarray
    response: np.ndarray
    inertia: np.ndarray
    rank: np.ndarray
    correction: np.ndarray
    velocity: np.ndarray
    linear_residual: np.ndarray
    angular_residual: np.ndarray


def pbd_momentum_restore(position, velocity, mass, target_linear, target_angular, fixed, valid) -> MomentumRestore:
    """Restore (E,3) targets including external impulses, angular about the new COM.

    Positions and velocities are (E,P,3); mass and valid are (E,P). Boolean
    fixed locks whole particles or individual components (E,P,3). Locked
    velocities still contribute to momentum. Zero mass keeps its velocity;
    invalid padding returns zero. An empty mass distribution has zero center.

    Response is the (linear, angular) 6x6 Gram matrix; inertia is its angular
    block. First minimize the joint Euclidean momentum residual, then the
    mass norm of the velocity change. Deltas and residuals are target minus
    momentum before and after the correction, respectively. A row whose
    positions are not finite (or overflow the Gram matrix) gets rank 0 and no
    correction; the other rows are unaffected.
    """
    dtype = position.dtype
    arrays = (velocity, mass, target_linear, target_angular)
    if dtype not in (np.float32, np.float64) or any(array.dtype != dtype for array in arrays):
        raise TypeError('expected matching float32 or float64 inputs')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) particle vectors')
    nenv, count = position.shape[:2]
    if target_linear.shape != (nenv, 3) or target_angular.shape != (nenv, 3):
        raise ValueError('expected (E,3) momentum targets')
    if mass.shape != (nenv, count) or valid.shape != mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E,P) mass and boolean validity')
    if fixed.dtype != np.bool_ or fixed.shape not in (mass.shape, position.shape):
        raise ValueError('expected boolean (E,P) or (E,P,3) locks')
    if np.any(valid & (~np.isfinite(mass) | (mass < 0))):
        raise ValueError('valid mass must be finite and nonnegative')

    weights = np.where(valid, mass, 0)[..., None]
    active = weights > 0
    total = weights.sum(axis=1)
    origin = np.min(np.where(active, position, np.inf), axis=1, initial=np.inf)
    origin = np.where(total > 0, origin, 0)
    local = np.where(active, position, 0) - origin[:, None]
    mean = (weights * local).sum(axis=1) / np.where(total > 0, total, 1)
    radius = np.where(active, local - mean[:, None], 0)
    speed = np.where(valid[..., None], velocity, 0)

    def deficit(current):
        momentum = weights * np.where(active, current, 0)
        return target_linear - momentum.sum(axis=1), target_angular - np.cross(radius, momentum).sum(axis=1)

    linear, angular = deficit(speed)
    locked = fixed[..., None] if fixed.ndim == 2 else fixed
    free = active & ~locked
    axes = np.eye(3, dtype=dtype)
    torque = np.cross(radius[..., None, :], axes)
    rows = np.concatenate((np.broadcast_to(axes, torque.shape), torque), axis=-1)
    root = np.sqrt(weights)
    weighted = rows * np.where(free, root, 0)[..., None]
    design = weighted.reshape(nenv, 3 * count, 6).swapaxes(1, 2)
    response = design @ design.swapaxes(1, 2)
    # A row whose positions are not finite, or so large that the Gram matrix overflows, is decomposed
    # as an empty fit: rank 0 and no correction, so its velocities stay as given and the other rows
    # are unaffected.
    bad = ~np.isfinite(design).all(axis=(1, 2)) | ~np.isfinite(response).all(axis=(1, 2))
    left, singular, right = np.linalg.svd(np.where(bad[:, None, None], 0, design), full_matrices=False)
    keep = singular > 6 * np.finfo(dtype).eps * singular[:, :1]
    projected = (left.swapaxes(1, 2) @ np.concatenate((linear, angular), axis=1)[..., None])[..., 0]
    coeff = np.divide(projected, singular, out=np.zeros_like(projected), where=keep)
    change = (right.swapaxes(1, 2) @ coeff[..., None]).reshape(position.shape)
    correction = np.divide(change, root, out=np.zeros_like(change), where=free)
    restored = np.where(correction != 0, speed + correction, speed)
    return MomentumRestore(origin + mean, linear, angular, response, response[:, 3:, 3:], keep.sum(axis=1),
                           correction, restored, *deficit(restored))
