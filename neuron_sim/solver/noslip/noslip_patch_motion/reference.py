"""One load-weighted rigid-slip correction per supplied contact patch."""

import numpy as np


def _fit_rows(pos, frame, load):
    """Dual rows for translation and, when observable, normal spin."""
    weight = load / load.sum()
    offset = pos - pos[0]
    turn = np.cross(frame[0], offset - weight @ offset)
    moment = weight @ np.sum(turn * turn, axis=1)
    rows = weight[:, None, None] * frame[None, 1:]
    if moment > 0:
        spin = weight[:, None] * turn / moment
        rows = np.concatenate((rows, spin[:, None]), axis=1)
    return rows


def noslip_patch_motion(cvel, xipos, inv_mass, inv_inertia, body_id, pos, frame, valid,
                        patch_id, normal_impulse, friction, used):
    """Return fitted motion (E,C,4), world impulse on side 1 (E,C,3), exit cvel.

    cvel (E,B,6) is post-solve world angular then COM linear velocity, xipos
    (E,B,3) the COM, inv_mass (E,B) and inv_inertia (E,B,3,3) world inverses
    (positive for mobile bodies, zero for fixed). All reals share precision.
    Per slot (E,C), body_id has two indices, pos is a world point and frame
    has orthonormal rows (normal from side 0 to 1, two tangents). A patch
    shares a plane, friction coefficient and already spent L2 radius used,
    repeated on its slots. valid is boolean; negative patch_id is padding.

    Visit (lower body, higher body, patch_id) in sorted order. Fit higher
    minus lower point velocities by positive normal load. Repeat the world
    tangent velocity at the load centroid and signed spin about the lower
    to higher normal on contributing slots. Coincident points fit translation
    only. Invalid and nonpositive-load slots return zeros. The correction
    uses at most max(mu * total load - used, 0) across all point impulses.
    """
    velocity = cvel.copy()
    motion = np.zeros((*valid.shape, 4), dtype=cvel.dtype)
    impulse = np.zeros_like(pos)
    for env in range(len(cvel)):
        groups = {}
        for slot in np.flatnonzero(valid[env] & (patch_id[env] >= 0) & (normal_impulse[env] > 0)):
            first, second = sorted(body_id[env, slot])
            if first != second:
                groups.setdefault((first, second, patch_id[env, slot]), []).append(slot)

        for (first, second, _), slots in sorted(groups.items()):
            head = slots[0]
            axes = frame[env, head].copy()
            reverse = body_id[env, slots, 0] != first
            if reverse[0]:
                axes[0] *= -1
            points = pos[env, slots]
            load = normal_impulse[env, slots]
            rows = _fit_rows(points, axes, load)
            linear = rows.sum(axis=0)
            arms = points[:, None] - xipos[env, [first, second]]
            angular = np.cross(arms[:, :, None], rows[:, None]).sum(axis=0)
            delta = velocity[env, second] - velocity[env, first]
            slip = linear @ delta[3:] + angular[1] @ velocity[env, second, :3] - angular[0] @ velocity[env, first, :3]
            motion[env, slots, :3] = slip[:2] @ axes[1:]
            if len(slip) == 3:
                motion[env, slots, 3] = slip[2]

            radius = friction[env, head] * load.sum() - used[env, head]
            mass = inv_mass[env, [first, second]]
            if radius <= 0 or mass.sum() == 0:
                continue
            response = angular @ inv_inertia[env, [first, second]]
            block = mass.sum() * (linear @ linear.T) + response[0] @ angular[0].T + response[1] @ angular[1].T
            change = np.linalg.solve(block, -slip) @ rows
            length = np.linalg.norm(change)
            if length > radius:
                change *= radius / length
            impulse[env, slots] = np.where(reverse[:, None], -change, change)
            torque = np.cross(arms, change[:, None]).sum(axis=0)
            total = change.sum(axis=0)
            for side, body in enumerate((first, second)):
                if mass[side] > 0:
                    sign = 2 * side - 1
                    velocity[env, body, :3] += sign * (inv_inertia[env, body] @ torque[side])
                    velocity[env, body, 3:] += sign * mass[side] * total
    return motion, impulse, velocity
