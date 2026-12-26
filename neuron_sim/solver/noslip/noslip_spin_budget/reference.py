"""Fixed-load friction correction for two tangents and normal spin."""

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


def noslip_spin_budget(cvel, inv_mass, inv_inertia, body_id, frame, arm, normal_impulse,
                       friction, main_impulse, valid, iterations):
    """Return additional impulse, updated cvel and final relative slip.

    World COM cvel (E,B,6), angular first, already includes the main solve.
    Fixed ends have zero inv_mass (E,B) and world inv_inertia (E,B,3,3).
    Each valid (E,C) slot has two distinct body_id, two world COM arms,
    and frame rows (normal, tangent 1, tangent 2). Side 1 receives +impulse.

    friction, main_impulse and both contact outputs are (E,C,3), ordered
    tangent 1, tangent 2, spin. The correction starts at zero and shares
    max(normal_impulse - ||main_impulse / friction||, 0) in scaled units.
    Zero coefficients disable axes (their main impulse must be zero).
    Normal impulse is fixed. Valid slots report slip even without response.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')

    env = np.arange(len(cvel))
    pairs = np.where(valid[..., None], body_id, 0)
    axes = np.where(valid[..., None, None], frame, 0)
    arms = np.where(valid[..., None, None], arm, 0)
    jac = np.zeros((*valid.shape, 2, 3, 6), dtype=cvel.dtype)
    jac[..., :2, 3:] = axes[:, :, None, 1:]
    jac[..., :2, :3] = np.cross(arms[..., None, :], jac[..., :2, 3:])
    jac[..., 2, :3] = axes[:, :, None, 0]
    bodies = (env[:, None, None], pairs)
    response = np.empty_like(jac)
    response[..., :3] = jac[..., :3] @ inv_inertia[bodies]
    response[..., 3:] = jac[..., 3:] * inv_mass[bodies][..., None, None]
    block = np.einsum('ecsik,ecsjk->ecij', jac, response)

    coeff = np.where(valid[..., None], friction, 0)
    scaled = np.divide(main_impulse, coeff, out=np.zeros_like(coeff), where=coeff > 0)
    remaining = np.maximum(np.where(valid, normal_impulse, 0) - np.linalg.norm(scaled, axis=-1), 0)
    enabled = (coeff > 0) & (block.diagonal(axis1=-2, axis2=-1) > 0) & (remaining[..., None] > 0)
    identity = np.eye(3, dtype=cvel.dtype)
    block = np.where(enabled[..., :, None] & enabled[..., None, :], block, identity)
    lower, failed = _chol.factor(block.reshape(-1, 3, 3))
    lower = np.where(failed[:, None, None], identity, lower).reshape(block.shape)
    enabled &= ~failed.reshape(valid.shape)[..., None]

    velocity = cvel.copy()
    impulse = np.zeros_like(coeff)
    for _ in range(iterations):
        for slot in range(valid.shape[1]):
            first, second = pairs[:, slot].T
            slip = np.einsum('eij,ej->ei', jac[:, slot, 1], velocity[env, second])
            slip -= np.einsum('eij,ej->ei', jac[:, slot, 0], velocity[env, first])
            trial = impulse[:, slot] - _chol.solve(lower[:, slot], np.where(enabled[:, slot], slip, 0))
            scaled = np.divide(trial, coeff[:, slot], out=np.zeros_like(trial), where=enabled[:, slot])
            size = np.linalg.norm(scaled, axis=-1)
            radius = remaining[:, slot]
            scale = np.divide(radius, size, out=np.ones_like(size), where=size > radius)
            projected = trial * scale[:, None]
            change = projected - impulse[:, slot]
            delta = np.einsum('esij,ei->esj', response[:, slot], change)
            velocity[env, first] -= delta[:, 0]
            velocity[env, second] += delta[:, 1]
            impulse[:, slot] = projected

    speeds = np.einsum('ecsij,ecsj->ecsi', jac, velocity[bodies])
    return impulse, velocity, speeds[:, :, 1] - speeds[:, :, 0]
