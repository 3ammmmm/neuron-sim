"""Fixed-sweep dry friction on a shared generalized velocity."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class FrictionResult(NamedTuple):
    qvel: np.ndarray
    impulse: np.ndarray
    efc_vel: np.ndarray
    active: np.ndarray
    sticking: np.ndarray
    history: np.ndarray


def run(qvel, efc_J, response, efc_frictionloss, dt, valid, impulse=0, iterations=1) -> FrictionResult:
    """Scan rows in order, with the warm impulse already present in qvel.

    qvel is (env, dof); efc_J and response (M^-1 J^T stored by row) are
    (env, row, dof). Loss, valid and seed are (env, row); dt is scalar or
    (env,). Zero sweeps retain valid positive-response seeds unprojected.
    A zero budget releases such a seed on the first visit. Invalid or
    unresponsive rows discard seeds without recoil.

    Active rows have positive response and budget. Sticking means the last
    visit could stop the row within budget (including equality); unvisited
    rows are not marked sticking. Later rows can change the final efc_vel,
    reported for all valid rows. History is (env, sweep, row) at sweep exits.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, nrow = valid.shape
    step = np.broadcast_to(np.asarray(dt, dtype=qvel.dtype), (nenv,))
    loss = np.where(valid, efc_frictionloss, 0)
    if np.any(step < 0) or np.any(loss < 0):
        raise ValueError('dt and friction loss must be nonnegative')
    limit = step[:, None] * loss
    jac = np.where(valid[..., None], efc_J, 0)
    response = np.where(valid[..., None], response, 0)
    diagonal = _math._dot(jac, response)
    live = diagonal > 0
    active = live & (limit > 0)
    sticking = np.zeros_like(active)
    velocity = qvel.copy()
    total = np.where(live, np.asarray(impulse, dtype=qvel.dtype), 0)
    history = np.empty((nenv, iterations, nrow), dtype=qvel.dtype)

    for sweep in range(iterations):
        for row in range(nrow):
            speed = _math._dot(jac[:, row], velocity)
            correction = np.divide(speed, diagonal[:, row], out=np.zeros_like(speed), where=active[:, row])
            old = total[:, row]
            trial = old - correction
            bound = limit[:, row]
            projected = np.clip(trial, -bound, bound)
            sticking[:, row] = active[:, row] & (np.abs(trial) <= bound)
            velocity += response[:, row] * (projected - old)[:, None]
            total[:, row] = projected
        history[:, sweep] = total

    return FrictionResult(velocity, total, _math._dot(jac, velocity[:, None]), active, sticking, history)
