"""Eight-corner quadrature for force-free PIC on a finite quadratic grid."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection
from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import _stencil

_SIGNS = 2 * np.indices((2, 2, 2)).reshape(3, 8).T - 1
_SLOTS = 8 * 27


class Transfer(NamedTuple):
    corners: np.ndarray
    domain_valid: np.ndarray
    node_index: np.ndarray
    neighbor_valid: np.ndarray
    weight_sum: np.ndarray
    weight: np.ndarray
    weight_gradient: np.ndarray
    updated: np.ndarray
    grid_mass: np.ndarray
    grid_momentum: np.ndarray
    grid_velocity: np.ndarray
    particle_velocity_new: np.ndarray
    particle_position: np.ndarray


def _positive_volume(matrix):
    area = np.cross(matrix[..., 1, :], matrix[..., 2, :])
    return (matrix[..., 0, :] * area).sum(axis=-1) > 0


def _integrate(corners, active, origin, spacing, shape):
    index, _, basis, slope = _stencil(corners, active[..., None], origin, spacing, shape)
    slots = (*active.shape, _SLOTS)
    index = index.reshape(slots)
    basis = basis.reshape(slots)
    slope = slope.reshape(*slots, 3)
    order = np.argsort(index, axis=-1, kind='stable')
    sorted_nodes = np.take_along_axis(index, order, axis=-1)
    groups = np.cumsum(np.diff(sorted_nodes, axis=-1, prepend=-1) != 0, axis=-1) - 1
    env, particle, rank = np.nonzero(sorted_nodes >= 0)
    source = env, particle, order[env, particle, rank]
    target = env, particle, groups[env, particle, rank]
    nodes = np.full_like(index, -1)
    nodes[target] = index[source]
    weight = np.zeros_like(basis)
    gradient = np.zeros_like(slope)
    np.add.at(weight, target, basis[source] / 8)
    np.add.at(gradient, target, slope[source] / 8)

    total = weight.sum(axis=-1)
    divisor = np.where(total > 0, total, 1)[..., None]
    weight /= divisor
    gradient -= weight[..., None] * gradient.sum(axis=-2, keepdims=True)
    gradient /= divisor[..., None]
    return nodes, total, weight, gradient


def run(position, mass, velocity, valid, reference_half_axes, deformation_gradient,
        origin, spacing, grid_shape, dt=0) -> Transfer:
    """Use input corners x + F H s, with signs in xyz order (z fastest).

    For each (env, particle), H is three positive reference half-lengths
    (diagonal H) or a right-handed matrix of half-axis columns. Both H and F
    must have positive determinant. Invalid, nonfinite or nonpositive-mass
    slots have zero corners. A valid domain can still have no grid support.

    Average the eight quadratic B-spline stencils with equal weights. Drop
    out-of-grid nodes and normalize once per particle, differentiating the
    quotient with respect to x at fixed F. Up to 216 unique local nodes are
    sorted z-fastest, including zero basis ties, then padded with -1. Only
    positive surviving sums commit PIC velocity and advection; others keep
    both input fields. dt is scalar or per environment. F is not advanced.
    """
    dtype = position.dtype
    fields = (mass, velocity, reference_half_axes, deformation_gradient)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('particle fields must share float32 or float64 precision')
    if valid.dtype != np.bool_ or valid.ndim != 2 or mass.shape != valid.shape:
        raise ValueError('expected mass and boolean validity on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape:
        raise ValueError('expected position and velocity on (env, particle, xyz)')
    if deformation_gradient.shape != (*position.shape, 3) or reference_half_axes.shape not in (
        position.shape, deformation_gradient.shape
    ):
        raise ValueError('expected per-particle half-axes and 3x3 deformation gradients')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative node counts')
    count = prod(map(int, shape))
    if count > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    origin = np.asarray(origin, dtype=dtype)
    spacing = np.asarray(spacing, dtype=dtype)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('expected finite xyz origin')
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('expected positive finite scalar or xyz spacing')

    active = valid & np.isfinite(mass) & (mass > 0)
    active &= np.isfinite(position).all(axis=-1) & np.isfinite(velocity).all(axis=-1)
    active &= np.isfinite(deformation_gradient).all(axis=(-1, -2))
    active &= np.isfinite(reference_half_axes).all(axis=tuple(range(2, reference_half_axes.ndim)))
    if reference_half_axes.ndim == 3:
        active &= (reference_half_axes > 0).all(axis=-1)
        reference = np.where(active[..., None], reference_half_axes, 0)[..., None, :] * np.eye(3, dtype=dtype)
    else:
        reference = np.where(active[..., None, None], reference_half_axes, 0)
        active &= _positive_volume(reference)
    deformation = np.where(active[..., None, None], deformation_gradient, 0)
    active &= _positive_volume(deformation)
    axes = deformation @ reference
    corners = position[..., None, :] + _SIGNS.astype(dtype) @ axes.swapaxes(-1, -2)
    active &= np.isfinite(corners).all(axis=(-1, -2))
    corners = np.where(active[..., None, None], corners, 0)
    nodes, total, weight, gradient = _integrate(corners, active, origin, spacing, shape.astype(np.intp))
    inside = nodes >= 0
    updated = total > 0
    grid_mass = np.zeros((len(position), count), dtype=dtype)
    momentum = np.zeros((*grid_mass.shape, 3), dtype=dtype)
    env, particle, slot = np.nonzero(weight > 0)
    target = env, nodes[env, particle, slot]
    amount = mass[env, particle] * weight[env, particle, slot]
    np.add.at(grid_mass, target, amount)
    np.add.at(momentum, target, amount[:, None] * velocity[env, particle])
    speed = mpm_grid_update(grid_mass, momentum, np.zeros_like(momentum), np.zeros(3, dtype=dtype), 0)
    sampled = mpm_grid_to_particle(speed, nodes, weight, updated, inside)
    recovered = np.where(updated[..., None], sampled, velocity)
    advanced = mpm_particle_advection(position, recovered, dt, updated)
    return Transfer(corners, active, nodes, inside, total, weight, gradient, updated,
                    grid_mass, momentum, speed, recovered, advanced)
