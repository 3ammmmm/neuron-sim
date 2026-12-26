"""Backward Euler with consistent Rayleigh damping on small tetrahedral meshes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_consistent_damping.static import BINDING as BINDING
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.fem.core.fem_consistent_mass.reference import run as consistent_mass
from neuron_sim.fem.material.fem_rayleigh_loss.reference import fem_rayleigh_loss


class FemConsistentDamping(NamedTuple):
    mass: np.ndarray
    damping: np.ndarray
    next_velocity: np.ndarray
    reaction: np.ndarray
    nodal_power: np.ndarray
    power: np.ndarray


def _assemble(reference, tets, velocity, density, lame_lambda, lame_mu, alpha, beta, valid):
    batch, nodes, _ = velocity.shape
    size = 3 * nodes
    mass = np.empty((batch, size, size), dtype=velocity.dtype)
    damping = np.empty_like(mass)
    shape = (batch, len(tets))
    rho = np.broadcast_to(np.asarray(density, dtype=velocity.dtype), shape)
    alpha = np.broadcast_to(np.asarray(alpha, dtype=velocity.dtype), shape)
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean valid mask')
    if np.any(valid & ((alpha < 0) | ~np.isfinite(alpha) | (rho <= 0))):
        raise ValueError('expected positive active density and finite nonnegative alpha')
    weighted = np.where(valid, alpha, 0) * np.where(valid, rho, 0)
    for column, unit in enumerate(np.eye(size, dtype=velocity.dtype)):
        field = np.broadcast_to(unit.reshape(nodes, 3), velocity.shape)
        inertia = consistent_mass(reference, tets, rho, field, field, valid)
        drag = consistent_mass(reference, tets, weighted, field, field, valid)
        elastic = fem_rayleigh_loss(reference, tets, field, rho, lame_lambda, lame_mu, 0, beta, valid)
        mass[:, :, column] = inertia.momentum.reshape(batch, size)
        damping[:, :, column] = (drag.momentum - elastic.stiffness_force).reshape(batch, size)
    return mass, damping


def run(reference, tets, velocity, force, density, lame_lambda, lame_mu, alpha, beta, dt,
        fixed=False, prescribed=0, valid=True) -> FemConsistentDamping:
    """Solve (M + dt C) u = M v + dt force on free rows, with u_fixed prescribed.

    Reference (N,3), tets (T,4); velocity, force, next_velocity and reaction
    (B,N,3), all floating fields in one precision. Prescribed broadcasts to
    velocity, fixed to (B,N), valid and material parameters to (B,T), dt to (B,).
    M and C=sum_e(alpha_e M_e + beta_e K_e) are (B,3N,3N), xyz per node.
    Reaction is the force supplied by supports. Signed nodal_power (B,N)
    sums to power (B,) = u.T C u, including moving nodes, not reaction work.

    Require nonsingular reference tets, positive active density and step,
    nonnegative moduli and damping. Reject nonfinite data, nonpositive free
    pivots (e.g. isolated free nodes) or nonfinite results for the whole batch.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or not len(reference):
        raise ValueError('expected nonempty reference (node, 3)')
    if velocity.ndim != 3 or velocity.shape[1:] != reference.shape or force.shape != velocity.shape:
        raise ValueError('expected matching velocity and force (env, node, 3)')
    dtype = velocity.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or force.dtype != dtype:
        raise TypeError('expected matching float32 or float64 fields')
    batch, nodes, _ = velocity.shape
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (batch,))[:, None]
    fixed = np.broadcast_to(fixed, (batch, nodes))
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    target = np.where(fixed[..., None], np.broadcast_to(np.asarray(prescribed, dtype=dtype), velocity.shape), 0)
    if np.any(step <= 0) or not all(np.isfinite(field).all() for field in (step, velocity, force, target)):
        raise ValueError('expected finite fields and positive finite dt')

    mass, damping = _assemble(reference, tets, velocity, density, lame_lambda, lame_mu, alpha, beta, valid)
    system = mass + step[..., None] * damping
    constrained = np.repeat(fixed, 3, axis=1)
    old = velocity.reshape(batch, 3 * nodes)
    load = force.reshape(old.shape)
    known = target.reshape(old.shape)
    rhs = (mass @ old[..., None])[..., 0] + step * load - (system @ known[..., None])[..., 0]
    free_block = np.where(constrained[:, :, None] | constrained[:, None, :], 0, system)
    axes = np.arange(3 * nodes)
    free_block[:, axes, axes] += constrained
    lower, failed = _chol.factor(free_block)
    if failed.any() or not np.isfinite(lower).all():
        raise ValueError('free system is not positive definite')
    speed = np.where(constrained, known, _chol.solve(lower, np.where(constrained, 0, rhs)))
    drag = (damping @ speed[..., None])[..., 0]
    inertia = (mass @ (speed - old)[..., None])[..., 0] / step
    reaction = np.where(constrained, inertia + drag - load, 0).reshape(velocity.shape)
    nodal_power = (speed * drag).reshape(velocity.shape).sum(axis=-1)
    result = FemConsistentDamping(mass, damping, speed.reshape(velocity.shape), reaction,
                                  nodal_power, nodal_power.sum(axis=1))
    if not all(np.isfinite(field).all() for field in result):
        raise ValueError('nonfinite damping response')
    return result
