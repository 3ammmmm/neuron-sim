"""Fixed-round bilateral PGS for scalar polynomial joint relations."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import _dot


class PolynomialJointResult(NamedTuple):
    efc_pos: np.ndarray
    derivative: np.ndarray
    efc_J: np.ndarray
    efc_vel: np.ndarray
    target: np.ndarray
    diagonal: np.ndarray
    responding: np.ndarray
    impulse: np.ndarray
    qvel: np.ndarray
    residual: np.ndarray


def run(qpos, qvel, inv_mass, joint_id, polycoef, efc_active, warmstart, beta, dt, iterations):
    """Solve qpos[first] = P(qpos[second]) at the supplied configuration.

    qpos (relative to joint references), free qvel and nonnegative inverse
    masses are (env, joint). Zero mass inverse preserves prescribed speed.
    Static joint_id (row, 2) uses -1 for a fixed zero coordinate on either
    end. Ascending coefficients broadcast to (env, row, 5). The boolean
    mask and signed impulse seeds are (env, row); beta and dt are scalars.

    efc_vel precedes warm start. Even zero rounds apply responding seeds
    once. Disabled rows are zero; immobile rows retain diagnostics but no
    impulse. Residual is final J qvel minus the target -beta * error / dt.
    """
    if iterations < 0 or dt <= 0 or beta < 0:
        raise ValueError('expected nonnegative iterations and beta, positive dt')
    dtype = qpos.dtype
    joint_id = np.asarray(joint_id)
    nenv, njoint = qpos.shape
    nrow = efc_active.shape[1]
    if joint_id.shape != (nrow, 2) or not np.issubdtype(joint_id.dtype, np.integer):
        raise ValueError('expected two integer joint indices per row')
    if np.any((joint_id < -1) | (joint_id >= njoint)):
        raise ValueError('joint index out of range')

    first, second = joint_id.T
    coordinates = np.pad(qpos, ((0, 0), (0, 1)))
    argument = coordinates[:, second]
    coef = np.broadcast_to(np.asarray(polycoef, dtype=dtype), (nenv, nrow, 5))
    value = coef[..., 4]
    derivative = np.zeros_like(value)
    for degree in range(3, -1, -1):
        derivative = derivative * argument + value
        value = value * argument + coef[..., degree]
    error = np.where(efc_active, coordinates[:, first] - value, 0)
    derivative = np.where(efc_active, derivative, 0)
    dof = np.arange(njoint)
    jac = (first[:, None] == dof) & efc_active[..., None]
    jac = jac - derivative[..., None] * (second[:, None] == dof)
    speed = _dot(jac, qvel[:, None])
    target = -dtype.type(beta) * error / dtype.type(dt)
    response = jac * inv_mass[:, None]
    diagonal = _dot(jac, response)
    responding = diagonal > 0
    divisor = np.where(responding, diagonal, 1)
    impulse = np.where(responding, warmstart, 0)
    velocity = qvel + np.sum(response * impulse[..., None], axis=1)
    for _ in range(iterations):
        for row in range(nrow):
            mismatch = target[:, row] - _dot(jac[:, row], velocity)
            old = impulse[:, row]
            new = np.where(responding[:, row], old + mismatch / divisor[:, row], 0)
            velocity += (new - old)[:, None] * response[:, row]
            impulse[:, row] = new

    residual = _dot(jac, velocity[:, None]) - target
    return PolynomialJointResult(error, derivative, jac, speed, target, diagonal, responding,
                                 impulse, velocity, residual)
