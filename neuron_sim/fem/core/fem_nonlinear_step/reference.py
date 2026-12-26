"""Fixed-count backward Euler for tetrahedral StVK elasticity."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.material.fem_tangent_action.reference import fem_tangent_action
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemNonlinearStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray
    residual: np.ndarray


def _correction(reference, tets, current, lame_lambda, lame_mu, valid, fixed, mass, step, residual):
    count, nodes = current.shape[:2]
    size = 3 * nodes
    matrix = np.zeros((count, size, size), dtype=current.dtype)
    direction = np.zeros(current.shape, dtype=current.dtype)
    for column in np.flatnonzero((~fixed).any(axis=0)):
        axis = direction.reshape(count, size)[:, column]
        axis[:] = 1
        tangent = fem_tangent_action(reference, tets, current, direction, lame_lambda, lame_mu, valid, fixed)
        matrix[:, :, column] = -(step**2 * tangent.action).reshape(count, size)
        axis[:] = 0
    diagonal = np.arange(size)
    matrix[:, diagonal, diagonal] += np.repeat(mass, 3, axis=1)
    delta = np.zeros((count, size), dtype=current.dtype)
    for env, system in enumerate(matrix):
        active = ~fixed[env].ravel() & np.any(system != 0, axis=0)
        if active.any():
            block = system[np.ix_(active, active)]
            rhs = -residual[env].ravel()[active]
            cutoff = len(block) * np.finfo(block.dtype).eps
            delta[env, active] = np.linalg.lstsq(block, rhs, rcond=cutoff)[0]
    return delta.reshape(current.shape)


def fem_nonlinear_step(
    reference, tets, position, velocity, lame_lambda, lame_mu, mass, external_force, valid, fixed, dt, iterations,
) -> FemNonlinearStep:
    """Predict x = x_old + dt*v and Newton-correct v on free components.

    States and loads are (env, node, 3); mass and fixed broadcast to
    (env, node), or fixed can have a component axis. dt is scalar or
    (env,). Valid broadcasts to (env, tet); even masked reference tets
    must be nonsingular. Current collapse and inversion are admissible.

    Residual (env, iterations+1, node, 3) stores free momentum imbalance
    M(v-v_old) - dt*(internal+external) at prediction and after each solve.
    Singular systems use minimum-norm corrections, leaving unresponsive
    directions at prediction. Supports keep both input states and balance
    the final applied load, not the load at the last linearization.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or not (position.shape == velocity.shape == external_force.shape):
        raise ValueError('expected matching position, velocity and external force (env, node, 3)')
    if velocity.dtype != position.dtype or external_force.dtype != position.dtype:
        raise TypeError('velocity and external force must match position dtype')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    mass = np.broadcast_to(np.asarray(mass, dtype=position.dtype), position.shape[:2])
    step = np.broadcast_to(np.asarray(dt, dtype=position.dtype), (len(position),))[:, None, None]
    if not np.isfinite(mass).all() or np.any(mass < 0) or not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('mass and dt must be finite and nonnegative')
    fixed = np.asarray(fixed)
    if fixed.dtype != np.bool_:
        raise TypeError('expected a boolean fixed mask')
    fixed = np.broadcast_to(fixed if fixed.ndim == 3 else fixed[..., None], position.shape)
    history = np.empty((len(position), int(iterations) + 1, *position.shape[1:]), dtype=position.dtype)
    speed = velocity.copy()
    for iteration in range(int(iterations) + 1):
        current = np.where(fixed | (step == 0), position, position + step * speed)
        gradient, _, _ = tet_gradients(reference, tets, current)
        strain = fem_green_strain(gradient, valid)
        second = fem_stvk_stress(strain, lame_lambda, lame_mu, valid)
        first = fem_first_piola(gradient, second, valid)
        local = fem_element_force(reference, tets, first, valid)
        load = external_force.copy()
        np.add.at(load, (slice(None), tets), local)
        residual = np.where(fixed, 0, mass[..., None] * (speed - velocity) - step * load)
        history[:, iteration] = residual
        if iteration == iterations:
            break
        delta = _correction(reference, tets, current, lame_lambda, lame_mu, valid, fixed, mass, step, residual)
        np.add(speed, delta, out=speed, where=delta != 0)
    return FemNonlinearStep(current, speed, np.where(fixed, -load, 0), history)
