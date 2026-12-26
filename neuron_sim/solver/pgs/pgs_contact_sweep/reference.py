"""Fixed-budget contact PGS with a joint tangential disk projection."""

import numpy as np

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


def pgs_contact_sweep(matrix, bias, friction, impulse, valid, iterations):
    """Return impulse, raw velocity A impulse + bias, participation and round exits.

    For E environments and C contacts, matrix is (E, 3*C, 3*C) in contact
    order (normal, tangent 1, tangent 2). Bias and seed impulse are (E, C, 3);
    nonnegative friction and boolean valid are (E, C). Floats share precision.
    Only valid blocks with three positive diagonal responses participate.

    Scan in ascending order. Both diagonal tangent steps see the new normal
    and the same old tangent pair. Commit the projected pair before moving on.
    Exits (E, iterations, C, 3) store impulses after each complete sweep.
    Zero sweeps retain participating seeds. Excluded outputs are zero.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nenv, ncontact = valid.shape
    diagonal = matrix.diagonal(axis1=1, axis2=2).reshape(impulse.shape)
    live = valid & np.all(diagonal > 0, axis=-1)
    diagonal = np.where(live[..., None], diagonal, 1)
    force = np.where(live[..., None], impulse, 0)
    bias = np.where(live[..., None], bias, 0)
    friction = np.where(live, friction, 0)
    rows = np.repeat(live, 3, axis=1)
    coupling = np.where(rows[:, :, None] & rows[:, None, :], matrix, 0)
    indices = np.arange(3 * ncontact)
    coupling[:, indices, indices] = 0
    coupling = coupling.reshape(nenv, ncontact, 3, 3 * ncontact)
    exits = np.empty((nenv, iterations, ncontact, 3), dtype=force.dtype)

    def other_velocity(response):
        return np.einsum('e...r,er->e...', response, force.reshape(nenv, 3 * ncontact))

    for sweep in range(iterations):
        for block in range(ncontact):
            normal = bias[:, block, 0] + other_velocity(coupling[:, block, 0])
            force[:, block, 0] = np.maximum(-normal / diagonal[:, block, 0], 0)
            tangent = bias[:, block, 1:] + other_velocity(coupling[:, block, 1:])
            trial = -tangent / diagonal[:, block, 1:]
            force[:, block, 1:] = friction_disk_projection(
                force[:, block, 0], friction[:, block], trial, live[:, block],
            )
        exits[:, sweep] = force

    velocity = diagonal * force + (bias + other_velocity(coupling))
    return force, velocity, live, exits
