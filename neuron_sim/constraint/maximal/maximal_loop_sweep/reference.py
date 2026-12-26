"""Sequential equality impulses on a maximal-coordinate body graph."""

import numpy as np


def maximal_loop_sweep(inv_mass, inv_inertia, velocity, body_id, jacobian, bias, compliance, active, iterations):
    """Return accumulated impulse, updated spatial velocity and J v + bias + compliance * impulse.

    Static body_id (rows, 2) gives distinct endpoints per scalar row, in
    sweep order. With the environment axis omitted, inv_mass is (bodies,),
    inv_inertia (bodies, 3, 3), velocity (bodies, 6), signed jacobian
    (rows, 2, 6), and bias, nonnegative compliance and boolean active (rows,).
    Spatial vectors are world-frame COM linear then angular, in one common
    float32 or float64 dtype. Zero inverse mass and inertia prescribe motion.

    Start at zero impulse. Disabled rows return zero impulse and residual;
    zero-response active rows retain their unsatisfied residual.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    body_id = np.asarray(body_id)
    if body_id.shape != (bias.shape[1], 2) or not np.issubdtype(body_id.dtype, np.integer):
        raise ValueError('expected two integer body indices per row')
    if np.any((body_id < 0) | (body_id >= velocity.shape[1])) or np.any(body_id[:, 0] == body_id[:, 1]):
        raise ValueError('expected distinct in-range bodies per row')

    jac = np.where(active[..., None, None], jacobian, 0)
    bias = np.where(active, bias, 0)
    compliance = np.where(active, compliance, 0)
    response = np.empty_like(jac)
    response[..., :3] = inv_mass[:, body_id, None] * jac[..., :3]
    response[..., 3:] = np.einsum('erbij,erbj->erbi', inv_inertia[:, body_id], jac[..., 3:])
    diagonal = np.sum(jac * response, axis=(2, 3)) + compliance

    impulse = np.zeros_like(bias)
    updated = velocity.copy()
    for _ in range(iterations):
        for row, ends in enumerate(body_id):
            speed = np.sum(jac[:, row] * updated[:, ends], axis=(1, 2))
            error = speed + bias[:, row] + compliance[:, row] * impulse[:, row]
            denom = diagonal[:, row]
            delta = np.divide(-error, denom, out=np.zeros_like(error), where=denom > 0)
            impulse[:, row] += delta
            updated[:, ends] += delta[:, None, None] * response[:, row]

    residual = np.sum(jac * updated[:, body_id], axis=(2, 3)) + bias + compliance * impulse
    return impulse, updated, residual
