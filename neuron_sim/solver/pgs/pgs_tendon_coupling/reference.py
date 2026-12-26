"""Fixed-budget velocity PGS for polynomial tendon equalities."""

import numpy as np


def solve(ten_length, ten_J, qvel, inv_mass, tendon_length0, eq_obj1id, eq_obj2id,
          eq_data, eq_active, iterations, *, efc_R=0.0, gain=1.0):
    """Return active, efc_pos, efc_J, impulse, updated qvel, efc_vel and residual.

    Batch lengths (nt,), moment arms (nt, nv), velocities (nv,), symmetric
    PSD inverse masses (nv, nv) and active flags (neq,) over environments.
    Reference lengths, row IDs and ascending polynomial coefficients are
    unbatched. A second ID of -1 selects a constant offset from length0.
    Use one floating dtype; gain and nonnegative efc_R broadcast over rows.

    Start at zero impulse and sweep in row order. The exit residual is
    J v + gain * pos + R * impulse. Disabled rows and rows without mechanical
    response have zero row outputs even when compliance is positive.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')

    offset = ten_length - tendon_length0
    paired = eq_obj2id >= 0
    second = np.where(paired, eq_obj2id, eq_obj1id)
    delta = np.where(paired, offset[:, second], 0)
    constant, linear, quadratic, cubic, quartic = eq_data[:, :5].T
    pos = (offset[:, eq_obj1id] - constant
           - delta * (linear + delta * (quadratic + delta * (cubic + delta * quartic))))
    slope = linear + delta * (2 * quadratic + delta * (3 * cubic + delta * 4 * quartic))
    jac = ten_J[:, eq_obj1id] - np.where(paired, slope, 0)[..., None] * ten_J[:, second]
    response = jac @ inv_mass.swapaxes(-1, -2)
    diagonal = np.sum(jac * response, axis=-1)
    active = eq_active & (diagonal > 0)
    pos = np.where(active, pos, 0)
    jac = np.where(active[..., None], jac, 0)
    response = np.where(active[..., None], response, 0)
    regularizer = np.where(active, np.asarray(efc_R, dtype=qvel.dtype), 0)
    denominator = np.where(active, diagonal + regularizer, 1)
    bias = gain * pos
    impulse = np.zeros_like(pos)
    velocity = qvel.copy()

    for _ in range(iterations):
        for row in range(pos.shape[1]):
            speed = np.sum(jac[:, row] * velocity, axis=-1)
            residual = speed + bias[:, row] + regularizer[:, row] * impulse[:, row]
            change = -residual / denominator[:, row]
            impulse[:, row] += change
            velocity += change[:, None] * response[:, row]

    efc_vel = np.sum(jac * velocity[:, None, :], axis=-1)
    return active, pos, jac, impulse, velocity, efc_vel, efc_vel + bias + regularizer * impulse
