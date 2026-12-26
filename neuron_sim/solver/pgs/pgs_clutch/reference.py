"""Torque-limited clutch rows on shared shaft velocities."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.pgs.pgs_joint_rows.reference import pgs_joint_rows


class ClutchResult(NamedTuple):
    qvel: np.ndarray
    impulse: np.ndarray
    connected: np.ndarray
    slip: np.ndarray
    slip_power: np.ndarray
    round_impulse: np.ndarray
    round_delta: np.ndarray


def pgs_clutch(qvel, inv_inertia, shaft_id, ratio, torque_limit, engagement, dt,
               initial_impulse, initial_valid, order, iterations):
    """Advance free shaft speeds (env, shaft) without modifying the inputs.

    shaft_id (row, 2) lists distinct shafts a,b. Each row drives a - ratio*b
    to zero, applying impulses (lambda, -ratio*lambda). Supply nonnegative
    inverse inertias, scalar positive dt and (env, row) parameters/history
    in the speed precision, except for boolean initial_valid. Engagement is
    clamped to [0, 1]; torque_limit is nonnegative and measured at a.

    Pass impulse and connected back as the next seed and validity mask for
    unchanged row identities. Opening or losing all response clears history.
    Zero rounds apply only the projected seed. Histories (env, round, row)
    exclude warm start from deltas. Slip is measured after the last sweep,
    even when open; slip_power is the magnitude of exit relative power,
    not integrated heat. Synchronism requires zero slip, not a latched lock.
    """
    if dt <= 0 or np.any(inv_inertia < 0) or np.any(torque_limit < 0):
        raise ValueError('expected positive dt and nonnegative response and torque limits')
    shaft_id = np.asarray(shaft_id)
    if (shaft_id.shape != (ratio.shape[1], 2) or shaft_id.dtype.kind not in 'iu'
            or np.any(shaft_id < 0) or np.any(shaft_id >= qvel.shape[1])
            or np.any(shaft_id[:, 0] == shaft_id[:, 1])):
        raise ValueError('each clutch requires two distinct shaft indices')

    first, second = shaft_id.T
    rows = np.arange(len(first))
    jac = np.zeros((*ratio.shape, qvel.shape[1]), dtype=qvel.dtype)
    jac[:, rows, first] = 1
    jac[:, rows, second] = -ratio
    response = jac * inv_inertia[:, None, :]
    budget = torque_limit * np.clip(engagement, 0, 1) * qvel.dtype.type(dt)
    connected = (budget > 0) & (np.sum(jac * response, axis=-1) > 0)
    result = pgs_joint_rows(
        qvel[..., None], jac[..., None], response[..., None], np.zeros_like(ratio),
        -budget, budget, connected, initial_impulse, initial_valid, order, iterations,
    )
    velocity = result.cvel[..., 0]
    slip = velocity[:, first] - ratio * velocity[:, second]
    power = np.abs(result.impulse * slip) / qvel.dtype.type(dt)
    return ClutchResult(velocity, result.impulse, connected, slip, power,
                        result.round_impulse, result.round_delta)
