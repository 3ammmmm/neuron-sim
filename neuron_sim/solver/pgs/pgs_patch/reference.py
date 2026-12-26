"""Fixed-round block PGS for shared friction patches."""

import numpy as np


def _patch_norm(values, env, nenv):
    squared = np.zeros(nenv, dtype=values.dtype)
    np.add.at(squared, env, np.sum(values ** 2, axis=-1))
    return np.sqrt(squared)


def pgs_patch(cvel, jac, response, valid, patch_id, normal_impulse, friction, iterations):
    """Return tangent impulses (E,C,2), used radii (E,P) and exit cvel (E,B,6).

    Input cvel already includes normal impulses but no friction from this
    solve. For each tangent, jac and response (E,C,2,B,6) hold the velocity
    row J and the body velocity change M^-1 J.T per unit impulse, angular
    before linear. All floats share precision. valid, patch_id and normal_impulse
    are (E,C); friction (E,P) is the nonnegative coefficient per patch.

    Invalid slots, out-of-range IDs and contacts lacking either positive
    diagonal response have zero impulse and contribute no load. Each patch
    has radius mu * sum(max(normal_impulse, 0)). Starting at zero, visit
    patches in ascending ID each round. Take simultaneous diagonal steps
    from the current velocity, project the stacked pairs onto one L2 ball,
    then commit their combined change before visiting the next patch.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    npatch = friction.shape[1]
    eligible = valid & (patch_id >= 0) & (patch_id < npatch)
    jac = np.where(eligible[..., None, None, None], jac, 0)
    response = np.where(eligible[..., None, None, None], response, 0)
    diagonal = np.einsum('ectbi,ectbi->ect', jac, response)
    live = eligible & (diagonal > 0).all(axis=-1)
    load = np.where(live, np.maximum(normal_impulse, 0), 0)
    impulse = np.zeros_like(diagonal)
    used = np.zeros_like(friction)
    velocity = cvel.copy()
    patches = []
    for patch in range(npatch):
        members = live & (patch_id == patch)
        radius = friction[:, patch] * np.sum(load, axis=1, where=members)
        patches.append((np.nonzero(members), radius))

    for _ in range(iterations):
        for (env, slot), radius in patches:
            slip = np.einsum('ntbi,nbi->nt', jac[env, slot], velocity[env])
            trial = impulse[env, slot] - slip / diagonal[env, slot]
            length = _patch_norm(trial, env, len(velocity))
            scale = np.divide(radius, length, out=np.ones_like(radius), where=length > radius)
            projected = trial * scale[env, None]
            delta = projected - impulse[env, slot]
            impulse[env, slot] = projected
            np.add.at(velocity, env, np.einsum('ntbi,nt->nbi', response[env, slot], delta))
    for patch, ((env, slot), _) in enumerate(patches):
        used[:, patch] = _patch_norm(impulse[env, slot], env, len(velocity))
    return impulse, used, velocity
