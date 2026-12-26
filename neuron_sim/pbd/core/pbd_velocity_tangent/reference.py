"""Sequential velocity projection at fixed, already projected PBD positions."""

from typing import NamedTuple

import numpy as np


class VelocityTangent(NamedTuple):
    velocity: np.ndarray
    impulse: np.ndarray
    valid: np.ndarray
    residual: np.ndarray


def pbd_velocity_tangent(position, velocity, inv_mass, endpoints, valid, constraint_valid,
                         length_rate, side, iterations) -> VelocityTangent:
    """Project (E,P,3) velocities on active (E,C) rows of shared (C,2) edges.

    Particle weights and validity are (E,P). Fixed and invalid speeds are zero.
    constraint_valid selects active rows after position projection. Integer side
    0 requires the prescribed length_rate, +1 limits it above, -1 below.
    Return accumulated impulse along the distance gradient (positive extends),
    solvability, and final signed rate error restricted to violations. Disabled,
    coincident, invalid or fixed-fixed pairs have zero impulse and residual.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(arr.dtype != dtype for arr in (velocity, inv_mass, length_rate)):
        raise TypeError('expected matching float32 or float64 inputs')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E,P) inverse masses and boolean validity')
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(endpoints))
    if any(arr.shape != shape for arr in (constraint_valid, length_rate, side)):
        raise ValueError('expected (E,C) constraint arrays')
    if constraint_valid.dtype != np.bool_ or side.dtype.kind not in 'iu':
        raise ValueError('expected boolean activity and integer sides')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')

    first, second = endpoints.T
    enabled = constraint_valid & valid[:, first] & valid[:, second]
    weight = np.where(valid, inv_mass, 0)
    speed = np.where((weight > 0)[..., None], velocity, 0)
    points = np.where(valid[..., None], position, 0)
    if np.any(weight < 0) or not all(np.isfinite(arr).all() for arr in (weight, speed, points, length_rate[enabled])):
        raise ValueError('expected finite active inputs and nonnegative inverse masses')
    if not np.isin(side[enabled], (-1, 0, 1)).all():
        raise ValueError('expected side -1, 0 or 1')

    edge = points[:, second] - points[:, first]
    length = np.hypot.reduce(edge, axis=-1)
    total = weight[:, first] + weight[:, second]
    usable = enabled & (length > 0) & (total > 0)
    length = np.where(usable, length, 1)
    edge = np.where(usable[..., None], edge, 0)
    direction = edge / length[..., None]
    target = np.where(usable, length_rate, 0)
    divisor = np.where(usable, total, 1)

    def violation(relative, rows):
        error = (relative * edge[:, rows]).sum(axis=-1) / length[:, rows] - target[:, rows]
        kind = side[:, rows]
        leaving = ((kind == 1) & (error < 0)) | ((kind == -1) & (error > 0))
        return np.where(leaving, 0, error)

    impulse = np.zeros_like(length_rate)
    for _ in range(iterations):
        for row, (left, right) in enumerate(endpoints):
            error = violation(speed[:, right] - speed[:, left], row)
            amount = -error / divisor[:, row]
            impulse[:, row] += amount
            pair = amount[:, None] * direction[:, row]
            for index, signed in ((left, -pair), (right, pair)):
                change = weight[:, index, None] * signed
                current = speed[:, index]
                np.add(current, change, out=current, where=change != 0)

    residual = violation(speed[:, second] - speed[:, first], slice(None))
    return VelocityTangent(speed, impulse, usable, residual)
