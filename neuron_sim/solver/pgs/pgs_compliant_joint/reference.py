"""Implicit spring-damper joint rows on shared rigid-body velocities."""

from typing import NamedTuple

import numpy as np


class CompliantJoint(NamedTuple):
    impulse: np.ndarray
    round_delta: np.ndarray
    cvel: np.ndarray


def pgs_compliant_joint(cvel, efc_J, response, efc_pos, stiffness, damping, efc_active, timestep, iterations):
    """Scan bilateral rows in index order, starting at zero impulse.

    Free cvel (env, body, 6) is angular then linear at the COM. efc_J and
    response (M^-1 J.T by row) are (env, row, body, 6), including anchor
    lever arms. Signed position error grows at J cvel. Error, nonnegative
    spring and damping coefficients and active mask are (env, row); positive
    timestep is scalar or (env,). Use one common floating precision.

    With h = timestep and Z = damping + h stiffness, the implicit row is
    J v + stiffness * efc_pos / Z + impulse / (h Z) = 0. Disabled, zero-Z
    and nonresponding rows stay at zero. Return final impulse (env, row),
    applied differences (env, round, row), and exit cvel.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, nrow = efc_pos.shape
    step = np.broadcast_to(np.asarray(timestep, dtype=cvel.dtype), (nenv,))[:, None]
    if not np.all(step > 0):
        raise ValueError('timestep must be positive')

    jac = np.where(efc_active[..., None, None], efc_J, 0)
    response = np.where(efc_active[..., None, None], response, 0)
    diagonal = np.einsum('erbi,erbi->er', jac, response)
    impedance = damping + step * stiffness
    live = efc_active & (diagonal > 0) & (impedance > 0)
    impedance = np.where(live, impedance, 1)
    bias = np.where(live, stiffness * efc_pos, 0) / impedance
    regularizer = 1 / (step * impedance)
    denominator = np.where(live, diagonal + regularizer, 1)

    velocity = cvel.copy()
    impulse = np.zeros_like(efc_pos)
    round_delta = np.empty((nenv, iterations, nrow), dtype=cvel.dtype)
    for sweep in range(iterations):
        for row in range(nrow):
            speed = np.einsum('ebi,ebi->e', jac[:, row], velocity)
            old = impulse[:, row]
            residual = speed + bias[:, row] + regularizer[:, row] * old
            new = np.where(live[:, row], old - residual / denominator[:, row], 0)
            delta = new - old
            velocity += delta[:, None, None] * response[:, row]
            impulse[:, row] = new
            round_delta[:, sweep, row] = delta
    return CompliantJoint(impulse, round_delta, velocity)
