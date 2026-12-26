"""Directed world-frame loads from solved contact slots."""

import numpy as np


def contact_wrench_view(local_force, contact_frame, contact_pos, contact_geom, geom_bodyid,
                        valid, body_pairs, reference, dt, *, geom_pairs=None):
    """Sum loads exerted by the first body on the second, about reference.

    local_force (E,C,6) is force then torque on geom 2 (the load geom 1
    exerts on geom 2, as contact_force gives it), in the row axes of
    contact_frame (E,C,3,3). contact_pos (E,C,3) is in world space.
    valid (E,C) selects solved slots; negative geom ids denote padding.
    contact_geom (E,C,2) indexes the model's geom_bodyid (G,).

    body_pairs (E,Q,2) and world reference (E,Q,3) are per query. Optional
    geom_pairs (E,Q,2) restricts either directed endpoint (-1 = any geom).
    Self pairs are empty. dt is scalar or (E,). Returns four (E,Q,3)
    vectors and an int32 (E,Q) count including valid zero-load points.
    """
    nenv, nquery, _ = body_pairs.shape
    dtype = local_force.dtype
    duration = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))[:, None, None]
    force = np.zeros((nenv, nquery, 3), dtype=dtype)
    torque = np.zeros_like(force)
    count = np.zeros((nenv, nquery), dtype=np.int32)

    env, slot = np.nonzero(valid & (contact_geom >= 0).all(axis=-1))
    geom = contact_geom[env, slot]
    body = geom_bodyid[geom]
    local = local_force[env, slot].reshape(-1, 2, 3)
    world = np.einsum('nki,nij->nkj', local, contact_frame[env, slot])
    for query in range(nquery):
        pair = body_pairs[env, query]
        forward = (body == pair).all(axis=-1)
        reverse = (body == pair[:, ::-1]).all(axis=-1)
        match = forward ^ reverse
        if geom_pairs is not None:
            requested = geom_pairs[env, query]
            directed = np.where(forward[:, None], geom, geom[:, ::-1])
            match &= ((requested == -1) | (directed == requested)).all(axis=-1)

        target = env[match]
        directed_load = world[match]
        directed_load[reverse[match]] *= -1
        lever = contact_pos[target, slot[match]] - reference[target, query]
        moment = directed_load[:, 1] + np.cross(lever, directed_load[:, 0])
        np.add.at(force[:, query], target, directed_load[:, 0])
        np.add.at(torque[:, query], target, moment)
        np.add.at(count[:, query], target, 1)

    return dict(force=force, torque=torque, linear_impulse=force * duration,
                angular_impulse=torque * duration, count=count)
