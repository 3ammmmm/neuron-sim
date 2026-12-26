"""Velocity damping along projected PBD edges."""

from typing import NamedTuple

import numpy as np


class DirectionalDamping(NamedTuple):
    stretch_rate: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    reaction_impulse: np.ndarray
    dissipation: np.ndarray


def pbd_directional_damping(position, velocity, inv_mass, endpoints, valid, constraint_valid,
                            damping, iterations) -> DirectionalDamping:
    """Apply synchronous velocity rounds without changing projected positions.

    Vectors are (E,P,3), inverse masses and validity (E,P), integer pairs
    (C,2), edge validity (E,C). Damping is a scalar or (E,C) fraction.
    Each edge divides its fraction by the larger dynamic endpoint degree
    so the summed projection weights at a moving node never exceed one.

    Return initial extension rates and accumulated signed impulses (E,C)
    along first-to-second on the first end, final velocities and impulses
    transferred to stationary supports (E,P,3), and energy lost (E,).
    Invalid particles and stationary supports have zero velocity.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or inv_mass.dtype != dtype:
        raise TypeError('expected matching float32 or float64 particle arrays')
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (E,P,3) vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected (E,P) inverse mass and boolean validity')
    if np.any(valid & (~np.isfinite(inv_mass) | (inv_mass < 0))):
        raise ValueError('expected finite nonnegative inverse masses')
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(endpoints))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected (E,C) boolean validity')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    first, second = endpoints.T
    enabled = constraint_valid & valid[:, first] & valid[:, second]
    damping = np.asarray(damping)
    if damping.ndim and (damping.shape != shape or damping.dtype != dtype):
        raise ValueError('expected scalar or matching (E,C) damping')
    values = damping[enabled] if damping.ndim else damping
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError('expected damping in [0,1]')

    weight = np.where(valid, inv_mass, 0)
    moving = weight > 0
    speed = np.where(moving[..., None], velocity, 0)
    points = np.where(valid[..., None], position, 0)
    edge = points[:, second] - points[:, first]
    length = np.hypot.reduce(edge, axis=-1)
    total = weight[:, first] + weight[:, second]
    usable = enabled & (length > 0) & (total > 0)
    edge = np.where(usable[..., None], edge, 0)
    length = np.where(usable, length, 1)
    direction = edge / length[..., None]
    fraction = np.where(usable, damping.astype(dtype), 0)
    degree = np.zeros_like(weight)
    for indices in (first, second):
        np.add.at(degree, (slice(None), indices), (fraction > 0) & moving[:, indices])
    divisor = np.maximum(degree[:, first], degree[:, second])
    fraction /= np.maximum(divisor, 1)

    def rates():
        relative = speed[:, second] - speed[:, first]
        return (relative * edge).sum(axis=-1) / length

    initial = rates()
    impulse = np.zeros_like(initial)
    reaction = np.zeros_like(speed)
    loss = np.zeros(len(position), dtype=dtype)
    for step in range(iterations):
        rate = rates() if step else initial
        amount = fraction * rate / np.where(usable, total, 1)
        impulse += amount
        pair = amount[..., None] * direction
        net = np.zeros_like(speed)
        np.add.at(net, (slice(None), first), pair)
        np.add.at(net, (slice(None), second), -pair)
        reaction += np.where(moving[..., None], 0, net)
        change = weight[..., None] * net
        updated = np.where(change != 0, speed + change, speed)
        loss += ((speed - updated) * (speed + updated) / np.where(moving, weight, 1)[..., None]).sum(
            axis=(1, 2)) * 0.5
        speed = updated
    return DirectionalDamping(initial, impulse, speed, reaction, loss)
