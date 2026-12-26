"""One torque-limited differential row on three maximal-coordinate shafts."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class DifferentialResult(NamedTuple):
    speed: np.ndarray
    velocity_error: np.ndarray
    response: np.ndarray
    budget: np.ndarray
    impulse: np.ndarray
    delta: np.ndarray
    axis_impulse: np.ndarray
    omega: np.ndarray
    residual: np.ndarray
    no_response: np.ndarray


def run(xquat, omega, inv_inertia, body_id, local_axis, ratio, max_torque, dt, valid,
        impulse=0) -> DifferentialResult:
    """Project ratio @ speed toward zero, with one scalar impulse budget.

    omega (env, body, 3) and inverse inertia are world-space; xquat is unit
    wxyz. Each of three static body_id pairs measures end 1 minus end 0
    along a unit axis local to end 0. Axes and signed ratios broadcast to
    (env, 3, 3) and (env, 3); scalar parameters broadcast to (env,).

    speed and velocity_error precede the update; residual uses returned
    omega. Pass the accumulated row impulse already reflected in omega
    (zero at step start). Only delta is applied: axis_impulse = ratio *
    delta on end 1, opposite on end 0. Disabled and unresponsive rows
    clear the accumulator without changing prescribed speeds.
    """
    dtype = omega.dtype
    if dtype not in (np.float32, np.float64) or xquat.dtype != dtype or inv_inertia.dtype != dtype:
        raise ValueError('expected matching float32 or float64 body arrays')
    bodies = omega.shape[:2]
    if (omega.ndim != 3 or omega.shape[2] != 3 or xquat.shape != bodies + (4,)
            or inv_inertia.shape != bodies + (3, 3)):
        raise ValueError('expected batched body orientations, angular velocities and inverse inertias')
    body_id = np.asarray(body_id)
    if body_id.shape != (3, 2) or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected three pairs of integer body indices')
    base, tip = body_id.T
    if np.any((body_id < 0) | (body_id >= bodies[1])) or np.any(base == tip):
        raise ValueError('expected distinct in-range bodies per shaft')

    batch = (len(omega),)
    valid = np.broadcast_to(valid, batch)
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')
    max_torque, dt, impulse = (np.broadcast_to(np.asarray(value, dtype=dtype), batch)
                               for value in (max_torque, dt, impulse))
    if np.any(valid & ((dt <= 0) | (max_torque < 0))):
        raise ValueError('expected positive dt and nonnegative max_torque')
    ratio = np.broadcast_to(np.asarray(ratio, dtype=dtype), batch + (3,))
    local_axis = np.broadcast_to(np.asarray(local_axis, dtype=dtype), batch + (3, 3))
    axis = _math.rotate(local_axis, xquat[:, base])
    speed = np.sum(axis * (omega[:, tip] - omega[:, base]), axis=-1)
    velocity_error = np.sum(ratio * speed, axis=1)

    row = np.zeros_like(omega)
    for shaft, (first, second) in enumerate(body_id):
        torque = ratio[:, shaft, None] * axis[:, shaft]
        row[:, first] -= torque
        row[:, second] += torque
    spin = np.einsum('ebij,ebj->ebi', inv_inertia, row)
    response = np.sum(row * spin, axis=(1, 2))
    solve = valid & (response > 0)
    budget = np.where(valid, max_torque * dt, 0)
    previous = np.where(solve, impulse, 0)
    change = np.divide(-velocity_error, response, out=np.zeros_like(response), where=solve)
    total = np.clip(previous + change, -budget, budget)
    delta = total - previous
    turn = spin * delta[:, None, None]
    updated = np.where(turn == 0, omega, omega + turn)
    final_speed = np.sum(axis * (updated[:, tip] - updated[:, base]), axis=-1)
    residual = np.sum(ratio * final_speed, axis=1)
    return DifferentialResult(speed, velocity_error, response, budget, total, delta,
                              ratio * delta[:, None], updated, residual, ~solve)
