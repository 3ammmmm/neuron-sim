"""Fixed-round joint and contact PGS."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


class Family(NamedTuple):
    impulse: np.ndarray
    response: np.ndarray
    valid: np.ndarray


class JointContact(NamedTuple):
    equality: Family
    limit: Family
    contact: Family
    cvel: np.ndarray


def pgs_joint_contact(cvel, inv_mass, inv_inertia, efc_J, bias, eq_active, limit_active,
                      contact_active, friction, iterations, impulse=None):
    """Scan equalities, unilateral limits, then friction blocks in slot order.

    Free world cvel (E,B,6) is angular then COM linear. Inverse mass (E,B)
    and world inverse inertia (E,B,3,3) are both zero on prescribed bodies.
    Boolean masks (E,Q), (E,L), (E,C) define R = Q + L + 3*C rows of
    efc_J (E,R,6*B), additive velocity bias and optional seed (both E,R).
    Contacts use normal then two tangents and nonnegative friction (E,C).
    Floats share precision. Supply feasible seeds; even zero rounds apply
    them once. Each update commits only the change in accumulated impulse.

    Each family returns impulse and exit J cvel + bias in mask shape (with
    a trailing triple for contacts), and a block participation bit. Disabled
    blocks or blocks lacking positive response on any axis return zeros.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    nbody = cvel.shape[1]
    neq = eq_active.shape[1]
    start = neq + limit_active.shape[1]
    active = np.concatenate((eq_active, limit_active, contact_active.repeat(3, axis=1)), axis=1)
    jac = np.where(active[..., None], efc_J, 0).reshape(*active.shape, nbody, 6)
    delta = np.empty_like(jac)
    delta[..., :3] = np.einsum('ebij,erbj->erbi', inv_inertia, jac[..., :3])
    delta[..., 3:] = inv_mass[:, None, :, None] * jac[..., 3:]
    diagonal = np.einsum('erbi,erbi->er', jac, delta)
    live = active & (diagonal > 0)
    shape = (*contact_active.shape, 3)
    contacts = live[:, start:].reshape(shape).all(axis=2)
    live[:, start:] = contacts.repeat(3, axis=1)
    diagonal = np.where(live, diagonal, 1)
    bias = np.where(live, bias, 0)
    jac[~live] = 0
    delta[~live] = 0
    force = np.zeros_like(bias) if impulse is None else np.where(live, impulse, 0)
    velocity = cvel + np.einsum('erbi,er->ebi', delta, force)

    def response(rows):
        return np.einsum('erbi,ebi->er', jac[:, rows], velocity) + bias[:, rows]

    def trial(rows):
        return force[:, rows] - response(rows) / diagonal[:, rows]

    def commit(rows, updated):
        velocity[:] += np.einsum('erbi,er->ebi', delta[:, rows], updated - force[:, rows])
        force[:, rows] = updated

    for _ in range(iterations):
        for row in range(start):
            slot = slice(row, row + 1)
            candidate = trial(slot)
            commit(slot, candidate if row < neq else np.maximum(candidate, 0))
        for block in range(contact_active.shape[1]):
            row = start + 3 * block
            normal = slice(row, row + 1)
            tangent = slice(row + 1, row + 3)
            commit(normal, np.maximum(trial(normal), 0))
            commit(tangent, friction_disk_projection(
                force[:, row], friction[:, block], trial(tangent), contacts[:, block],
            ))

    fixed = (inv_mass == 0) & ~inv_inertia.any(axis=(-2, -1))
    velocity[fixed] = cvel[fixed]
    residual = response(slice(None))
    return JointContact(
        Family(force[:, :neq], residual[:, :neq], live[:, :neq]),
        Family(force[:, neq:start], residual[:, neq:start], live[:, neq:start]),
        Family(force[:, start:].reshape(shape), residual[:, start:].reshape(shape), contacts),
        velocity,
    )
