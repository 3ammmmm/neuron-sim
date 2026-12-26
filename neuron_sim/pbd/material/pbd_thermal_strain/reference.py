"""Reversible thermal offsets for sequential XPBD distance constraints."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ThermalStep(NamedTuple):
    rest_length: np.ndarray
    effective_length: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray


def pbd_thermal_strain(timestep, position, predicted_position, inv_mass, temperature, original_length,
                       rest_length, reference_temperature, expansion, compliance, endpoints, valid,
                       constraint_valid, iterations) -> ThermalStep:
    """Project one predicted substep, starting with zero multipliers.

    Positions are (E,P,3); temperature, inverse mass and valid are (E,P).
    Shared endpoints (C,2) index particles; other arrays are (E,C). Active
    edges add original_length * expansion * (mean endpoint temperature -
    reference_temperature) to the permanent rest_length from distance plasticity.
    Only rest_length is carried forward, unchanged even on cooling or disable.
    Inactive targets equal rest_length. Nonpositive or nonfinite active original,
    permanent or effective lengths reject the call, including at zero rounds.

    Reaction is the support force on each fixed node, opposing the sum of
    constraint impulses divided by timestep. A compliant fixed pair develops
    force without motion. Rigid fixed pairs and coincident points have no
    resolvable multiplier and contribute zero.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    if position.ndim != 3 or position.shape[2] != 3 or predicted_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    if any(field.shape != position.shape[:2] for field in (temperature, inv_mass, valid)):
        raise ValueError('expected (E,P) particle fields')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
        raise ValueError('expected in-range integer endpoint pairs')
    materials = (original_length, rest_length, reference_temperature, expansion, compliance)
    if any(field.shape != (len(position), len(endpoints)) for field in (*materials, constraint_valid)):
        raise ValueError('expected (E,C) edge fields')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (predicted_position, temperature, inv_mass, *materials)):
        raise TypeError('expected uniform float32 or float64')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    dynamic = valid & (inv_mass > 0)
    if (not np.isfinite(position[valid]).all() or not np.isfinite(predicted_position[dynamic]).all()
            or not np.isfinite(inv_mass[valid]).all() or np.any(inv_mass[valid] < 0)):
        raise ValueError('invalid particle state')
    points = np.where(dynamic[..., None], predicted_position, np.where(valid[..., None], position, 0))
    active = constraint_valid & valid[:, endpoints].all(axis=2)
    effective = rest_length.copy()
    env, edge = np.nonzero(active)
    left, right = endpoints[edge].T
    with np.errstate(over='ignore', invalid='ignore'):
        mean = temperature[env, left] * .5 + temperature[env, right] * .5
        strain = expansion[active] * (mean - reference_temperature[active])
        effective[active] += original_length[active] * strain
    for length in (original_length, rest_length, effective):
        if not np.all(np.isfinite(length[active]) & (length[active] > 0)):
            raise ValueError('active lengths must be finite and positive')
    if not np.all(np.isfinite(compliance[active]) & (compliance[active] >= 0)):
        raise ValueError('expected finite nonnegative active compliance')

    multiplier = np.zeros_like(rest_length)
    reaction = np.zeros_like(position)
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        dt_squared = dt * dt
        scaled = np.zeros_like(compliance)
        scaled[active] = compliance[active] / dt_squared
        for _ in range(iterations):
            for edge, (left, right) in enumerate(endpoints):
                env = np.flatnonzero(active[:, edge])
                delta = points[env, left] - points[env, right]
                distance = np.hypot.reduce(delta, axis=1)
                alpha = scaled[env, edge]
                denominator = inv_mass[env, left] + inv_mass[env, right] + alpha
                solve = (distance > 0) & (denominator > 0)
                env = env[solve]
                residual = distance[solve] - effective[env, edge] + alpha[solve] * multiplier[env, edge]
                change = -residual / denominator[solve]
                multiplier[env, edge] += change
                correction = change[:, None] * (delta[solve] / distance[solve, None])
                for node, update in ((left, correction), (right, -correction)):
                    moving = dynamic[env, node]
                    free = env[moving]
                    points[free, node] += inv_mass[free, node, None] * update[moving]
                    reaction[env[~moving], node] -= update[~moving] / dt_squared
        velocity = pbd_velocity_recovery(dt, position, points, inv_mass, valid)
    return ThermalStep(rest_length.copy(), effective, points, velocity, multiplier, reaction)
