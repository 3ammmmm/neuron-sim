"""One continuous total-turn constraint on an ordered strip per environment."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_dihedral.reference import _dihedral_gradients
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class CreaseStripStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    angle: np.ndarray
    target_angle: np.ndarray
    total_angle: np.ndarray
    gradient: np.ndarray
    active: np.ndarray


def pbd_crease_strip(timestep, position, velocity, acceleration, inv_mass, width, target_turn, compliance,
                     hinges, valid, constraint_valid, iterations, *, previous_angle=None) -> CreaseStripStep:
    """Predict, project a strip's integrated turn, and recover particle velocities.

    Shared (H,4) rows A,B,C,D traverse ABC to BAD about A->B. To reverse
    traversal with axes held fixed, reverse rows, swap C,D and negate turns.
    Widths, masks and optional prior continuous radians are (E,H); target
    turn and compliance are (E,). Particle vectors are (E,P,3), masses
    are inverse and acceleration is already mass-scaled.

    Zero width or invalid geometry removes a hinge for the rest of the step.
    Start on the branch nearest its allocated target unless history is given.
    Each sweep constrains the sum of edge errors, not each edge separately.
    Fixed faces still contribute turn. Diagnostics refer to final positions.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinge quadruples')
    if np.any(hinges < 0) or np.any(hinges >= position.shape[1]):
        raise ValueError('particle index out of range')
    shape = (len(position), len(hinges))
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean edge mask (E,H)')
    enabled = constraint_valid & valid[:, hinges].all(axis=-1)
    for field in (target_turn, compliance):
        if field.shape != shape[:1] or field.dtype != position.dtype or not np.isfinite(field).all():
            raise ValueError('expected finite strip parameters (E,) in particle precision')
    for field in (width, previous_angle):
        if field is not None and (field.shape != shape or field.dtype != position.dtype
                                  or not np.isfinite(field[enabled]).all()):
            raise ValueError('expected finite enabled edge parameters (E,H) in particle precision')
    if np.any(width[enabled] < 0) or np.any(compliance < 0):
        raise ValueError('negative width or compliance')

    projected = prediction.predicted_position.copy()
    weights = np.where(prediction.dynamic, inv_mass, 0)
    alpha = compliance / (dt * dt)
    multiplier = np.zeros_like(target_turn)
    previous = previous_angle
    active = enabled & (width > 0)
    for sweep in range(iterations + 1):
        principal, local, usable = _dihedral_gradients(projected[:, hinges])
        active &= usable
        material = np.where(active, width, 0)
        span = material.sum(axis=1, keepdims=True)
        target = target_turn[:, None] * (material / np.where(span > 0, span, 1))
        anchor = target if previous is None else np.where(active, previous, 0)
        offset = principal - anchor
        turns = np.trunc(offset / (2 * np.pi))
        remainder = offset - turns * (2 * np.pi)
        turns += (remainder >= np.pi).astype(position.dtype) - (remainder < -np.pi).astype(position.dtype)
        angle = np.where(active, principal - turns * (2 * np.pi), 0)
        total = angle.sum(axis=1)
        gradient = np.zeros_like(projected)
        np.add.at(gradient, (slice(None), hinges), np.where(active[..., None, None], local, 0))
        if sweep == iterations:
            break
        response = np.sum(weights * np.sum(gradient**2, axis=-1), axis=1)
        residual = (angle - target).sum(axis=1) + alpha * multiplier
        delta = np.zeros_like(multiplier)
        np.divide(-residual, response + alpha, out=delta, where=response > 0)
        multiplier += delta
        correction = (weights * delta[:, None])[..., None] * gradient
        np.add(projected, correction, out=projected, where=correction != 0)
        previous = angle
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return CreaseStripStep(prediction.predicted_position, projected, recovered, multiplier,
                           angle, target, total, gradient, active)
