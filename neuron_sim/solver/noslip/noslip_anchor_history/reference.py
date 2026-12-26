"""Post-solve no-slip correction with persistent body-local anchors."""

from typing import NamedTuple

import numpy as np


class AnchorHistory(NamedTuple):
    contact_id: np.ndarray
    body_id: np.ndarray
    valid: np.ndarray
    anchor: np.ndarray


class AnchorStep(NamedTuple):
    source: np.ndarray
    drift: np.ndarray
    target: np.ndarray
    impulse: np.ndarray
    cvel: np.ndarray
    history: AnchorHistory


def _claim(contact_id, body_id, valid, history):
    source = np.full(valid.shape, -1, dtype=np.intp)
    owner = valid.copy()
    for slot in range(valid.shape[1]):
        key = contact_id[:, slot, None]
        pair = body_id[:, slot, None]
        duplicate = (contact_id[:, :slot] == key) & (body_id[:, :slot] == pair).all(axis=-1)
        owner[:, slot] &= ~(valid[:, :slot] & duplicate).any(axis=1)
        if history is not None and history.valid.shape[1]:
            match = history.valid & (history.contact_id == key) & (history.body_id == pair).all(axis=-1)
            source[:, slot] = np.where(owner[:, slot] & match.any(axis=1), match.argmax(axis=1), -1)
    return owner, source


def noslip_anchor_history(contact_id, body_id, valid, pos, frame, xipos, xmat, cvel, inv_mass, inv_inertia,
                          normal_impulse, friction, tangent_impulse, timestep, iterations, history=None) -> AnchorStep:
    """Correct post-solve world velocities and replace history once per frame.

    Per (env, slot): integer ID, ordered distinct body indices (2,), valid
    mask, world contact point (3,), orthonormal frame rows (normal, t1, t2),
    nonnegative normal impulse and friction, and applied tangent impulse (2,).
    Per (env, body): COM (3,), local-to-world rotation (3,3), angular then
    COM linear velocity (6,), inverse mass and world inverse inertia (3,3).
    Real arrays share precision. Fixed bodies have both inverse terms zero.

    First valid slot per (ID, pair) owns the first matching previous record.
    New anchors coincide at pos. Drift is point 1 minus point 0 in current
    tangents; target cancels it in one timestep. Each sweep limits cumulative
    extra impulse to mu*normal - |applied|. Only the last uncut trial (including
    equality) retains anchors. Zero sweeps refresh geometry without impulse;
    missing, singular or exhausted contacts leave no history.
    """
    duration = np.asarray(timestep, dtype=cvel.dtype)
    if duration.ndim or not np.isfinite(duration) or duration <= 0 or iterations < 0:
        raise ValueError('expected finite positive timestep and nonnegative iterations')

    owner, source = _claim(contact_id, body_id, valid, history)
    env, slot = np.nonzero(owner)
    pair = body_id[env, slot]
    bodies = (env[:, None], pair)
    center, rotation = xipos[bodies], xmat[bodies]
    arm = pos[env, slot, None] - center
    local = np.einsum('nsji,nsj->nsi', rotation, arm)
    old = source[env, slot]
    hit = old >= 0
    if history is not None:
        local[hit] = history.anchor[env[hit], old[hit]]
        arm[hit] = np.einsum('nsij,nsj->nsi', rotation[hit], local[hit])

    tangent = frame[env, slot, 1:]
    drift = np.zeros_like(tangent_impulse)
    gap = (center[:, 1] - center[:, 0]) + (arm[:, 1] - arm[:, 0])
    drift[env[hit], slot[hit]] = np.einsum('nij,nj->ni', tangent[hit], gap[hit])
    target = -drift / duration
    linear = np.stack((-tangent, tangent), axis=1)
    angular = np.cross(arm[:, :, None], linear)
    rows = np.concatenate((angular, linear), axis=-1)
    response = np.concatenate((angular @ inv_inertia[bodies], linear * inv_mass[bodies][..., None, None]), axis=-1)
    block = np.einsum('nsik,nsjk->nij', rows, response)
    first, cross, second = block[:, 0, 0], block[:, 0, 1], block[:, 1, 1]
    determinant = first * second - cross * cross
    used = tangent_impulse[env, slot]
    radius = friction[env, slot] * normal_impulse[env, slot] - np.hypot(used[:, 0], used[:, 1])
    live = (first > 0) & (determinant > 0) & (radius > 0)
    inverse = np.stack((second, -cross, -cross, first), axis=1).reshape(block.shape)
    inverse[live] /= determinant[live, None, None]

    velocity = cvel.copy()
    impulse = np.zeros_like(tangent_impulse)
    keep = live.copy()
    groups = [np.flatnonzero(live & (slot == index)) for index in range(valid.shape[1])]
    for _ in range(iterations):
        for group in groups:
            if not group.size:
                continue
            contacts = (env[group], slot[group])
            ends = (env[group, None], pair[group])
            speed = np.einsum('nsij,nsj->ni', rows[group], velocity[ends])
            trial = impulse[contacts] + np.einsum('nij,nj->ni', inverse[group], target[contacts] - speed)
            length = np.hypot(trial[:, 0], trial[:, 1])
            keep[group] = length <= radius[group]
            scale = radius[group] / np.maximum(radius[group], length)
            projected = trial * scale[:, None]
            delta = projected - impulse[contacts]
            velocity[ends] += np.einsum('nsiq,ni->nsq', response[group], delta)
            impulse[contacts] = projected

    retained = np.zeros_like(valid)
    retained[env, slot] = keep
    anchor = np.zeros((*valid.shape, 2, 3), dtype=cvel.dtype)
    anchor[env[keep], slot[keep]] = local[keep]
    cache = AnchorHistory(np.where(retained, contact_id, 0), np.where(retained[..., None], body_id, 0),
                          retained, anchor)
    return AnchorStep(source, drift, target, impulse, velocity, cache)
