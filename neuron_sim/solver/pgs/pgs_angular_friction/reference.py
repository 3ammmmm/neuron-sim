"""Fixed-sweep PGS for pure torque impulses at rigid contacts."""

import numpy as np


def pgs_angular_friction(cvel, inv_inertia, body_id, frame, normal_impulse, friction,
                         old_impulse, valid, iterations=1):
    """Return accumulated angular impulses, net changes and updated world cvel.

    Per environment, cvel has shape (nbody, 6), angular first, and already
    includes the history. World inverse inertias (nbody, 3, 3) vanish for
    fixed bodies. Each valid slot names two distinct bodies; positive torque
    acts on side 1. Frame rows are normal, tangent 1 and tangent 2. Friction
    and history have three entries per slot in that order, with independent
    symmetric bounds friction * normal_impulse (nonnegative inputs).

    Visit contacts in slot order and axes in frame order. Invalid slots and
    zero-response axes have no history or change. Zero sweeps do not project.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')

    env = np.arange(len(cvel))
    velocity = cvel.copy()
    angular = velocity[..., :3]
    pairs = np.where(valid[..., None], body_id, 0)
    axes = np.where(valid[..., None, None], frame, 0)
    inertia = inv_inertia[env[:, None, None], pairs]
    response = np.einsum('ecsij,ecaj->ecsai', inertia, axes)
    diagonal = np.einsum('ecai,ecai->eca', axes, response.sum(axis=2))
    active = diagonal > 0
    initial = np.where(active, old_impulse, 0)
    impulse = initial.copy()
    limit = np.zeros_like(impulse)
    np.multiply(normal_impulse[..., None], friction, out=limit, where=active)

    for _ in range(iterations):
        for slot in range(valid.shape[1]):
            first, second = pairs[:, slot].T
            for axis in range(3):
                relative = angular[env, second] - angular[env, first]
                speed = np.einsum('ei,ei->e', relative, axes[:, slot, axis])
                correction = np.divide(speed, diagonal[:, slot, axis], out=np.zeros_like(speed),
                                       where=active[:, slot, axis])
                previous = impulse[:, slot, axis]
                bound = limit[:, slot, axis]
                projected = np.clip(previous - correction, -bound, bound)
                change = (projected - previous)[:, None]
                impulse[:, slot, axis] = projected
                angular[env, first] -= response[:, slot, 0, axis] * change
                angular[env, second] += response[:, slot, 1, axis] * change

    return impulse, impulse - initial, velocity
