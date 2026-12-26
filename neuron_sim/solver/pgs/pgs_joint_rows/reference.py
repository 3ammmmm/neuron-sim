"""Fixed-round joint impulses on shared rigid-body velocities."""

from typing import NamedTuple

import numpy as np


class JointRows(NamedTuple):
    impulse: np.ndarray
    cvel: np.ndarray
    residual: np.ndarray
    round_impulse: np.ndarray
    round_delta: np.ndarray


def pgs_joint_rows(cvel, efc_J, response, target, lower, upper, efc_active,
                   initial_impulse, initial_valid, order, iterations):
    """Scan rows in a common permutation, starting from free cvel (env, body, 6).

    efc_J and response (M^-1 J.T stored by row) are (env, row, body, 6),
    angular then linear in world axes. Other arrays are (env, row), with
    boolean active/valid masks and a common floating precision. For one
    joint axis use impulse bounds (-inf, inf), [0, inf) and (-inf, 0] for
    equality, lower and upper respectively; negate J, response and target
    for an upper limit assembled in opening direction with [0, inf).

    Only valid finite seeds are projected and applied, even at zero rounds.
    Inactive and nonpositive-response rows have zero impulse and residual.
    Residual is raw J cvel - target at exit. Histories (env, round, row)
    store accumulated impulses and applied changes excluding warm start.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, nrow = target.shape
    order = np.asarray(order)
    if order.size and order.dtype.kind not in 'iu':
        raise ValueError('order must contain integer indices')
    if order.shape != (nrow,) or not np.array_equal(np.sort(order), np.arange(nrow)):
        raise ValueError('order must be a permutation of row indices')

    jac = np.where(efc_active[..., None, None], efc_J, 0)
    response = np.where(efc_active[..., None, None], response, 0)
    diagonal = np.einsum('erbi,erbi->er', jac, response)
    live = diagonal > 0
    diagonal = np.where(live, diagonal, 1)
    target = np.where(live, target, 0)
    valid = live & initial_valid & np.isfinite(initial_impulse)
    impulse = np.where(valid, np.clip(initial_impulse, lower, upper), 0)
    velocity = cvel + np.einsum('er,erbi->ebi', impulse, response)
    round_impulse = np.empty((nenv, iterations, nrow), dtype=cvel.dtype)
    round_delta = np.empty_like(round_impulse)

    for step in range(iterations):
        for row in order:
            speed = np.einsum('ebi,ebi->e', jac[:, row], velocity)
            old = impulse[:, row]
            trial = old + (target[:, row] - speed) / diagonal[:, row]
            projected = np.clip(trial, lower[:, row], upper[:, row])
            new = np.where(live[:, row], projected, 0)
            delta = new - old
            velocity += delta[:, None, None] * response[:, row]
            impulse[:, row] = new
            round_delta[:, step, row] = delta
        round_impulse[:, step] = impulse

    residual = np.einsum('erbi,ebi->er', jac, velocity) - target
    return JointRows(impulse, velocity, np.where(live, residual, 0), round_impulse, round_delta)
