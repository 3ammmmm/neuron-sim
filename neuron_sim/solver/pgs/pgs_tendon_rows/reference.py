"""Fixed-budget velocity PGS for coupled tendon lengths and unilateral stops."""

import numpy as np


def solve(ten_length, ten_J, qvel, inv_mass, coupling, target, tendon_range, iterations,
          *, margin=0.0, gain=1.0):
    """Return (active, impulse, updated qvel, row velocity, raw exit residual).

    Per environment supply lengths (nt,), current moment arms (nt, nv),
    velocity (nv,) and symmetric PSD inverse mass (nv, nv), batch axis first.
    The (neq, nt) coupling matrix defines coupling @ length = target. Bounds
    (nt, 2) and broadcastable margins are lower/upper pairs; infinite bounds
    disable a side. Use a common float32 or float64 precision.

    Equalities precede interleaved lower/upper rows in tendon order. With
    signed gap g (distance minus margin for stops), residual is J v + gain*g,
    where gain converts length error to speed. Stops require g < 0 and project
    accumulated impulse onto [0, inf). Start from zero impulse. Inactive and
    nonresponding rows have zero outputs, including velocity and residual.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')

    nenv, ntendon, nv = ten_J.shape
    neq = coupling.shape[0]
    sign = np.array([1, -1], dtype=qvel.dtype)
    distance = (ten_length[..., None] - tendon_range) * sign - margin
    gap = np.concatenate((ten_length @ coupling.T - target, distance.reshape(nenv, 2 * ntendon)), axis=1)
    sides = ten_J[:, :, None, :] * sign[:, None]
    jac = np.concatenate((coupling @ ten_J, sides.reshape(nenv, 2 * ntendon, nv)), axis=1)
    response = jac @ inv_mass.swapaxes(-1, -2)
    diagonal = np.sum(jac * response, axis=-1)
    active = diagonal > 0
    active[:, neq:] &= gap[:, neq:] < 0
    diagonal = np.where(active, diagonal, 1)
    bias = gain * np.where(active, gap, 0)
    impulse = np.zeros_like(gap)
    velocity = qvel.copy()

    for _ in range(iterations):
        for row in range(jac.shape[1]):
            speed = np.sum(jac[:, row] * velocity, axis=-1)
            old = impulse[:, row]
            candidate = old - (speed + bias[:, row]) / diagonal[:, row]
            if row >= neq:
                candidate = np.maximum(candidate, 0)
            new = np.where(active[:, row], candidate, 0)
            velocity += (new - old)[:, None] * response[:, row]
            impulse[:, row] = new

    efc_vel = np.where(active, np.sum(jac * velocity[:, None, :], axis=-1), 0)
    return active, impulse, velocity, efc_vel, efc_vel + bias
