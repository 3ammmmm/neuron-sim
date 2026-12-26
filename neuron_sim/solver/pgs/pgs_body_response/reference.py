"""World-space rigid-body contact rows for fixed-budget PGS."""

import numpy as np


def pgs_body_response(body_id, frame, arm, active, cvel, inv_mass, inv_inertia):
    """Return efc_J, free efc_vel and J M^-1 J.T, with environment first.

    Each active slot (E, C) has two body indices (E, C, 2), world arms
    from each COM (E, C, 2, 3) and frame rows (E, C, 3, 3) ordered normal,
    tangent 1, tangent 2. Relative velocity is second point minus first.
    cvel (E, B, 6) stores world angular then linear velocity at each COM.
    Fixed bodies have zero inv_mass (E, B) and world inv_inertia (E, B, 3, 3).

    For R = 3*C, outputs have shapes (E, R, 6*B), (E, R), (E, R, R).
    Column j of the response is the change in all row velocities from
    a unit impulse on row j. Prescribed motion contributes to free velocity
    even when the corresponding body has zero impulse response.
    Inactive slots contribute zero rows and columns; their data is ignored.
    """
    nenv, ncon = active.shape
    nbody = cvel.shape[1]
    nrow = 3 * ncon
    jac = np.zeros((nenv, ncon, 3, nbody, 6), dtype=cvel.dtype)
    env, slot = np.nonzero(active)
    for side, sign in enumerate((-1, 1)):
        body = body_id[env, slot, side]
        linear = sign * frame[env, slot]
        angular = np.cross(arm[env, slot, side, None, :], linear)
        jac[env, slot, :, body, :3] += angular
        jac[env, slot, :, body, 3:] += linear

    jac = jac.reshape(nenv, nrow, nbody, 6)
    efc_vel = np.einsum('erbi,ebi->er', jac, cvel)
    delta = np.empty_like(jac)
    delta[..., :3] = np.einsum('ebij,erbj->erbi', inv_inertia, jac[..., :3])
    delta[..., 3:] = inv_mass[:, None, :, None] * jac[..., 3:]
    matrix = np.einsum('erbi,esbi->ers', jac, delta)
    return jac.reshape(nenv, nrow, 6 * nbody), efc_vel, matrix
