"""Matrix-free backward Euler for small-strain tetrahedral elasticity."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemLinearImplicit(NamedTuple):
    rhs: np.ndarray
    iterates: np.ndarray
    delta_velocity: np.ndarray
    residual: np.ndarray
    velocity: np.ndarray
    position: np.ndarray


def _stiffness(reference, tets, direction, lame_lambda, lame_mu, valid):
    gradient, _, _ = tet_gradients(reference, tets, direction)
    strain = (gradient + gradient.swapaxes(-1, -2)) * 0.5
    stress = fem_stvk_stress(strain, lame_lambda, lame_mu, valid)
    local = fem_element_force(reference, tets, stress, valid)
    result = np.zeros_like(direction)
    np.add.at(result, (slice(None), tets), -local)
    return result


def _weights(state, mass, dt):
    mass = np.broadcast_to(np.asarray(mass, dtype=state.dtype), state.shape[:2])
    step = np.broadcast_to(np.asarray(dt, dtype=state.dtype), (len(state),))
    if np.any(~np.isfinite(mass) | (mass < 0)) or np.any(~np.isfinite(step) | (step <= 0)):
        raise ValueError('expected finite nonnegative mass and finite positive dt')
    return mass[..., None], step[:, None, None]


def fem_linear_action(reference, tets, direction, lame_lambda, lame_mu, mass, dt, valid=True):
    """Apply the unprojected M + dt² K to (env, node, 3) directions."""
    weights, step = _weights(direction, mass, dt)
    stiffness = _stiffness(reference, tets, direction, lame_lambda, lame_mu, valid)
    return weights * direction + step * step * stiffness


def _dot(left, right):
    return np.sum(left * right, axis=(1, 2), keepdims=True)


def fem_linear_implicit(
    reference, tets, position, velocity, external_force, lame_lambda, lame_mu, mass, dt, iterations,
    valid=True, fixed=False, prescribed_velocity=0,
) -> FemLinearImplicit:
    """Solve the free velocity increment by a fixed number of CG rounds.

    States, fixed and prescribed velocities use (env, node, 3); masks and
    targets broadcast. Mass broadcasts to (env, node), dt to (env,), valid
    to (env, tet). Zero-mass nodes retain both states unless prescribed.
    With constrained velocities inserted into v_base, the free RHS is
    dt * (external_force - K @ (position - reference + dt * v_base)).
    Iterates (env, round, node, 3) include prescribed increments. Residual
    is rhs minus the reduced operator on the final free increment.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or not (position.shape == velocity.shape == external_force.shape):
        raise ValueError('expected matching states and forces (env, node, 3)')
    if velocity.dtype != position.dtype or external_force.dtype != position.dtype:
        raise TypeError('states and forces must share dtype')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    fixed = np.broadcast_to(fixed, position.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    weights, step = _weights(position, mass, dt)
    free = ~fixed & (weights > 0)
    target = np.broadcast_to(np.asarray(prescribed_velocity, dtype=position.dtype), position.shape)
    base = np.where(fixed, target, np.where(free, velocity, 0))
    predicted = position - reference + step * base
    elastic = _stiffness(reference, tets, predicted, lame_lambda, lame_mu, valid)
    rhs = np.where(free, step * (external_force - elastic), 0)

    def apply(direction):
        action = fem_linear_action(reference, tets, direction, lame_lambda, lame_mu, mass, dt, valid)
        return np.where(free, action, 0)

    delta = np.zeros_like(position)
    residual = direction = rhs
    squared = _dot(residual, residual)
    prescribed = np.where(fixed, target - velocity, 0)
    history = np.empty((len(position), iterations, *position.shape[1:]), dtype=position.dtype)
    for index in range(iterations):
        action = apply(direction)
        curvature = _dot(direction, action)
        active = (squared > 0) & (curvature > 0)
        alpha = np.divide(squared, curvature, out=np.zeros_like(squared), where=active)
        delta = delta + alpha * direction
        history[:, index] = np.where(fixed, prescribed, delta)
        residual = residual - alpha * action
        updated = _dot(residual, residual)
        beta = np.divide(updated, squared, out=np.zeros_like(squared), where=active)
        direction = residual + beta * direction
        squared = updated

    actual = rhs - apply(delta)
    next_velocity = np.where(fixed, target, np.where(free, velocity + delta, velocity))
    next_position = np.where(free | fixed, position + step * next_velocity, position)
    return FemLinearImplicit(rhs, history, np.where(fixed, prescribed, delta), actual, next_velocity, next_position)
