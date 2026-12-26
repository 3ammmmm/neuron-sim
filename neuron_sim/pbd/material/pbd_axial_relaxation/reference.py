"""Generalized Maxwell edges with sequential compliant projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class AxialRelaxationStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    history: np.ndarray
    branch_force: np.ndarray
    tension: np.ndarray
    stored_energy: np.ndarray
    dissipation: np.ndarray


def pbd_axial_relaxation(timestep, position, velocity, acceleration, inv_mass, rest_length,
                         equilibrium_stiffness, branch_stiffness, relaxation_time, history,
                         endpoints, valid, constraint_valid, iterations) -> AxialRelaxationStep:
    """Advance one physical step, with an instantaneous extension change then a hold.

    Particle vectors are (E,P,3), masks and inverse masses (E,P), pairs (C,2).
    Edge scalars are (E,C); branch arrays (E,C,B) keep stable slot order.
    History is dashpot extension (initially zero), not a solver multiplier.
    For trial extension x each branch pulls with k exp(-dt/tau) (x - history).
    Only the final x advances history, even with zero sweeps or fixed supports.
    Coincident points have no projection direction. Disabled or invalid edges
    freeze history and report zero response. Energy and hold loss are per edge.
    """
    dtype = position.dtype
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    unit_mass = np.where(inv_mass > 0, 1, inv_mass)
    prediction = pbd_predict(step, position, velocity, unit_mass, acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(endpoints))
    if any(array.shape != shape for array in (rest_length, equilibrium_stiffness, constraint_valid)):
        raise ValueError('expected (E,C) edge arrays')
    if (history.ndim != 3 or history.shape[:2] != shape
            or not history.shape == branch_stiffness.shape == relaxation_time.shape):
        raise ValueError('expected matching (E,C,B) branch arrays')
    material = (rest_length, equilibrium_stiffness, branch_stiffness, relaxation_time, history)
    if constraint_valid.dtype != bool or any(array.dtype != dtype for array in material):
        raise TypeError('expected boolean validity and matching particle and material precision')
    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    if (any(not np.isfinite(array[active]).all() for array in material)
            or any(np.any(array[active] < 0) for array in material[:3]) or np.any(relaxation_time[active] <= 0)):
        raise ValueError('expected finite history, nonnegative lengths and stiffnesses, positive relaxation times')

    ratio = step / relaxation_time[active]
    decay = np.exp(-ratio)
    effective = np.zeros_like(branch_stiffness)
    effective[active] = branch_stiffness[active] * decay
    tangent = equilibrium_stiffness + effective.sum(axis=-1)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(rest_length)
    step_sq = step * step
    for _ in range(iterations):
        for edge, (left, right) in enumerate(endpoints):
            env = np.flatnonzero(active[:, edge])
            delta = projected[env, left] - projected[env, right]
            length = np.hypot.reduce(delta, axis=-1)
            weight = inv_mass[env, left] + inv_mass[env, right]
            solve = (length > 0) & (weight > 0) & (tangent[env, edge] > 0)
            env = env[solve]
            slot = (env, edge)
            extension = length[solve] - rest_length[slot]
            force = equilibrium_stiffness[slot] * extension
            force += (effective[slot] * (extension[:, None] - history[slot])).sum(axis=-1)
            change = -(step_sq * force + multiplier[slot]) / (1 + step_sq * tangent[slot] * weight[solve])
            multiplier[slot] += change
            correction = change[:, None] * (delta[solve] / length[solve, None])
            for node, sign in ((left, 1), (right, -1)):
                moving = inv_mass[env, node] > 0
                rows = env[moving]
                projected[rows, node] += sign * inv_mass[rows, node, None] * correction[moving]

    velocity = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
    left, right = endpoints.T
    length = np.hypot.reduce(projected[:, left] - projected[:, right], axis=-1)
    extension = length[active] - rest_length[active]
    trial = extension[:, None] - history[active]
    updated = history.copy()
    updated[active] -= np.expm1(-ratio) * trial
    branch_force = np.zeros_like(history)
    branch_force[active] = effective[active] * trial
    tension = np.zeros_like(rest_length)
    tension[active] = equilibrium_stiffness[active] * extension + branch_force[active].sum(axis=-1)
    energy = np.zeros_like(rest_length)
    loss = np.zeros_like(rest_length)
    initial = 0.5 * branch_stiffness[active] * trial**2
    energy[active] = 0.5 * equilibrium_stiffness[active] * extension**2 + (initial * decay**2).sum(axis=-1)
    loss[active] = (initial * -np.expm1(-2 * ratio)).sum(axis=-1)
    return AxialRelaxationStep(prediction.predicted_position, projected, velocity, multiplier, updated,
                               branch_force, tension, energy, loss)
