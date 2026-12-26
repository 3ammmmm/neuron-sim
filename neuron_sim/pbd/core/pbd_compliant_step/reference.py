"""Sequential compliant distance projection for batched particles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class CompliantStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def pbd_compliant_step(timestep, position, velocity, acceleration, inv_mass, rest_length,
                       compliance, endpoints, valid, constraint_valid, iterations, substeps) -> CompliantStep:
    """Advance (E, P, 3) particles under constant, already mass-scaled acceleration.

    Each substep starts with zero (E, C) multipliers for distance minus rest
    length. Each round visits shared (C, 2) edges in order, updating both
    endpoints immediately. Disabled, invalid, coincident and fixed-fixed
    pairs skip the update. Return the last substep's prediction, committed
    positions and velocities, and accumulated multipliers.
    """
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < minimum:
            raise ValueError('expected nonnegative integer iterations and positive integer substeps')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    step = dt / dtype.type(substeps)
    if position.ndim != 3 or position.shape[-1] != 3 or valid.shape != position.shape[:2]:
        raise ValueError('expected (E, P, 3) positions and (E, P) validity')
    if endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if np.any(endpoints < 0) or np.any(endpoints >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(endpoints))
    if any(array.shape != shape for array in (rest_length, compliance, constraint_valid)):
        raise ValueError('expected (E, C) constraint arrays')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean validity masks')
    if rest_length.dtype != dtype or compliance.dtype != dtype:
        raise TypeError('rest lengths and compliance must match particle precision')
    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    for values in (rest_length[active], compliance[active]):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('active rest lengths and compliance must be finite and nonnegative')

    alpha = np.zeros_like(compliance)
    alpha[active] = compliance[active] / (step * step)
    unit_mass = np.where(inv_mass > 0, 1, inv_mass)
    for _ in range(substeps):
        prediction = pbd_predict(step, position, velocity, unit_mass, acceleration, (0, 0, 0), valid)
        projected = prediction.predicted_position.copy()
        multiplier = np.zeros_like(compliance)
        for _ in range(iterations):
            for edge, (left, right) in enumerate(endpoints):
                env = np.flatnonzero(active[:, edge])
                delta = projected[env, left] - projected[env, right]
                length = np.hypot.reduce(delta, axis=-1)
                weight = inv_mass[env, left] + inv_mass[env, right]
                solve = (length > 0) & (weight > 0)
                env = env[solve]
                scaled = alpha[env, edge]
                residual = length[solve] - rest_length[env, edge] + scaled * multiplier[env, edge]
                change = -residual / (weight[solve] + scaled)
                multiplier[env, edge] += change
                correction = change[:, None] * (delta[solve] / length[solve, None])
                projected[env, left] += inv_mass[env, left, None] * correction
                projected[env, right] -= inv_mass[env, right, None] * correction
        velocity = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
        position = projected
    return CompliantStep(prediction.predicted_position, position, velocity, multiplier)
