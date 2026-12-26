"""Whole-patch PGS history transfer."""

import numpy as np


def _rows(pair, center, body_id, valid, pos, frame):
    forward = (body_id == pair[:, None]).all(axis=-1)
    reverse = (body_id == pair[:, None, ::-1]).all(axis=-1)
    live = valid & (forward | reverse)
    arm = np.where(live[..., None], pos, center[:, None]) - center[:, None]
    axes = np.where(live[..., None, None], frame, 0)
    axes = np.where(reverse[..., None, None], -axes, axes)
    return live, arm, np.concatenate((axes, np.cross(arm[..., None, :], axes)), axis=-1)


def _project(trial, mu):
    normal = trial[:, 0]
    tangent = trial[:, 1:]
    length = np.hypot(tangent[:, 0], tangent[:, 1])
    boundary = np.maximum(normal + mu * length, 0) / (1 + mu * mu)
    scale = mu * boundary / np.where(length > 0, length, 1)
    projected = np.column_stack((boundary, tangent * scale[:, None]))
    inside = (normal >= 0) & (length <= mu * normal)
    return np.where(inside[:, None], trial, projected)


def pgs_patch_transfer(pair, center, old_body_id, old_valid, old_pos, old_frame, old_impulse,
                       new_body_id, new_valid, new_pos, new_frame, friction,
                       xipos, cvel, inv_mass, inv_inertia, iterations):
    """Return new local impulses, achieved wrench, target minus achieved, exit cvel.

    One patch per environment: pair (E,2) selects two distinct body indices.
    Wrenches (E,6) are world impulse on pair[:,1] then moment about center
    (E,3). Each frame has its own slot count: valid (E,S), body_id (E,S,2),
    world pos and local impulse (E,S,3), orthonormal frame rows (E,S,3,3)
    giving normal and tangents acting on the record's second endpoint.
    Reverse records change sign; unrelated or invalid records are ignored.

    From zero, minimize half the squared wrench error by cyclic projected
    block steps in new slot order. The block Lipschitz constant is 1+|arm|².
    Project jointly onto n>=0, |t|<=friction*n (nonnegative mu per slot).
    Finite rounds need not reach the optimum; earlier slots take precedence
    for coincident exact fits. Commit only the achieved wrench to free cvel
    (E,B,6), angular first. xipos (E,B,3) are world COMs, inv_mass (E,B)
    and world inv_inertia (E,B,3,3) vanish for fixed bodies. Floats share dtype.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    old_live, _, old_rows = _rows(pair, center, old_body_id, old_valid, old_pos, old_frame)
    target = np.einsum('esi,esij->ej', np.where(old_live[..., None], old_impulse, 0), old_rows)
    live, arm, rows = _rows(pair, center, new_body_id, new_valid, new_pos, new_frame)
    mu = np.where(live, friction, 0)
    denom = 1 + np.sum(arm * arm, axis=-1)
    impulse = np.zeros_like(rows[..., 0])
    residual = target.copy()
    for _ in range(iterations):
        for slot in range(new_valid.shape[1]):
            block = rows[:, slot]
            step = np.einsum('eij,ej->ei', block, residual) / denom[:, slot, None]
            updated = _project(impulse[:, slot] + step, mu[:, slot])
            residual -= np.einsum('ei,eij->ej', updated - impulse[:, slot], block)
            impulse[:, slot] = updated

    achieved = np.einsum('esi,esij->ej', impulse, rows)
    force, moment = np.split(achieved, 2, axis=-1)
    velocity = cvel.copy()
    env = np.arange(len(pair))
    for side, sign in enumerate((-1, 1)):
        body = pair[:, side]
        torque = moment + np.cross(center - xipos[env, body], force)
        velocity[env, body, :3] += sign * np.einsum('eij,ej->ei', inv_inertia[env, body], torque)
        velocity[env, body, 3:] += sign * inv_mass[env, body, None] * force
    return impulse, achieved, target - achieved, velocity
