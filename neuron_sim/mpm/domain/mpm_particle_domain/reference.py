"""Finite-box MPM transfer on a Cartesian grid, with z-fastest local nodes."""

from math import prod
from typing import NamedTuple

import numpy as np


class Transfer(NamedTuple):
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight: np.ndarray
    weight_gradient: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_force: np.ndarray
    particle_velocity_new: np.ndarray
    velocity_gradient: np.ndarray


def _axis(center, radius, step, count):
    """Integrate both linear pieces per cell in coordinates relative to the center."""
    if center + radius < 0 or center - radius > count - 1:
        return None
    first = max(0, int(np.floor(center - radius)) - 1)
    stop = min(count - 1, int(np.floor(center + radius)) + 1)
    cells = np.arange(first, stop)
    left = cells.astype(center.dtype) - center
    right = (cells + 1).astype(center.dtype) - center
    if radius == 0:
        fraction = ((left <= 0) & (right >= 0)).astype(center.dtype)
        midpoint = 0
    else:
        lower = np.maximum(left, -radius)
        upper = np.minimum(right, radius)
        fraction = np.maximum(upper - lower, 0)
        midpoint = (lower + upper) * 0.5
    length = fraction.sum()
    if length == 0:
        return None
    fraction /= length
    weight = np.zeros(len(cells) + 1, dtype=center.dtype)
    weight[:-1] = fraction * (right - midpoint)
    weight[1:] += fraction * (midpoint - left)
    slope = np.zeros_like(weight)
    slope[:-1] = -fraction
    slope[1:] += fraction
    keep = (weight != 0) | (slope != 0)
    return first + np.flatnonzero(keep), weight[keep], slope[keep] / step


def _stencil(center, radius, spacing, shape):
    axes = [_axis(*values) for values in zip(center, radius, spacing, shape, strict=True)]
    if any(axis is None for axis in axes):
        return None
    nodes, weights, slopes = zip(*axes, strict=True)
    index = np.ravel_multi_index(np.ix_(*nodes), shape).ravel()
    wx, wy, wz = np.ix_(*weights)
    dx, dy, dz = np.ix_(*slopes)
    weight = (wx * wy * wz).ravel()
    gradient = np.stack((dx * wy * wz, wx * dy * wz, wx * wy * dz), axis=-1).reshape(-1, 3)
    keep = (weight != 0) | (gradient != 0).any(axis=1)
    return index[keep], weight[keep], gradient[keep]


def run(position, half_width, mass, velocity, volume, stress, valid, origin, spacing, grid_shape, grid_velocity):
    """Scatter mass, momentum and -volume * Cauchy stress @ grad N; sample a supplied grid.

    Particle fields start with (env, particle); position, physical half_width
    and velocity append xyz, stress appends (3, 3). Grid velocity has shape
    (env, prod(grid_shape), 3). Its gradient is [velocity component, spatial axis].
    All real arrays share precision; active field values must be finite.

    Clip each box to the closed node hull and average N and its spatial
    derivative over the surviving length (not a moving-boundary derivative).
    Positive widths need positive overlap; zero widths use the point limit,
    averaging adjacent slopes at knots, one-sided at endpoints. Widths may
    span the entire grid. Slots include all nonzero weights OR gradients,
    padded to the batch maximum with -1 and zeros. Invalid, nonpositive-mass
    and disjoint particles give zeros in both directions.
    """
    dtype = position.dtype
    fields = (half_width, mass, velocity, volume, stress, grid_velocity)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('real fields must share float32 or float64 precision')
    if valid.ndim != 2 or valid.dtype != np.bool_ or mass.shape != valid.shape or volume.shape != valid.shape:
        raise ValueError('expected mass, volume and boolean valid on (env, particle)')
    if any(field.shape != (*valid.shape, 3) for field in (position, half_width, velocity)):
        raise ValueError('expected xyz particle fields')
    if stress.shape != (*valid.shape, 3, 3):
        raise ValueError('expected 3 by 3 particle stresses')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 2):
        raise ValueError('each axis needs at least two nodes')
    shape = tuple(map(int, shape))
    count = prod(shape)
    if count > np.iinfo(np.int32).max or grid_velocity.shape != (len(valid), count, 3):
        raise ValueError('expected an int32-addressable velocity grid')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected finite positive scalar or xyz spacing')
    spacing = np.broadcast_to(spacing, (3,))
    active = valid & (mass > 0)
    if not np.isfinite(position[active]).all() or not np.isfinite(half_width[active]).all() or np.any(
        half_width[active] < 0
    ):
        raise ValueError('expected finite centers and finite nonnegative half widths')

    stencils = {}
    for key in zip(*np.nonzero(active), strict=True):
        stencil = _stencil((position[key] - origin) / spacing, half_width[key] / spacing, spacing, shape)
        if stencil is not None:
            stencils[key] = stencil
    size = max((len(values[0]) for values in stencils.values()), default=0)
    index = np.full((*valid.shape, size), -1, dtype=np.int32)
    weight = np.zeros(index.shape, dtype=dtype)
    gradient = np.zeros((*index.shape, 3), dtype=dtype)
    for key, values in stencils.items():
        slots = (*key, slice(len(values[0])))
        index[slots], weight[slots], gradient[slots] = values

    inside = index >= 0
    slots = np.nonzero(inside)
    particles = slots[:2]
    nodes = slots[0], index[slots]
    grid_mass = np.zeros((len(valid), count), dtype=dtype)
    momentum = np.zeros_like(grid_velocity)
    force = np.zeros_like(grid_velocity)
    amount = mass[particles] * weight[slots]
    np.add.at(grid_mass, nodes, amount)
    np.add.at(momentum, nodes, amount[:, None] * velocity[particles])
    traction = (stress[particles] @ gradient[slots][..., None])[..., 0]
    np.add.at(force, nodes, -volume[particles][:, None] * traction)

    sampled = np.zeros_like(position)
    jacobian = np.zeros_like(stress)
    speed = grid_velocity[nodes]
    np.add.at(sampled, particles, speed * weight[slots][:, None])
    np.add.at(jacobian, particles, speed[:, :, None] * gradient[slots][:, None, :])
    return Transfer(index, inside, weight, gradient, grid_mass, momentum, force, sampled, jacobian)
