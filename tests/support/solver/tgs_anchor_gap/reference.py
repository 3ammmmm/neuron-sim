"""Fixed-anchor contact geometry for a single TGS substep."""

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


def tgs_anchor_gap(anchor, xpos0, xquat0, xpos, xquat, normal, gap0, valid):
    """Return current world anchors and signed gap, zeroing invalid slots.

    Each (environment, contact) has two body-local anchors and world poses
    ordered by side (0, 1): vectors end in (2, 3), unit wxyz quaternions in
    (2, 4). The fixed world unit normal (..., 3) points from side 0 to 1.
    gap0 and valid are scalars per slot. Positive gap means separation.

    Use the same initial poses and gap0 at every substep. gap0 already
    accounts for the initial anchor offset, so only relative motion enters.
    """
    world0 = xpos0 + _math.rotate(anchor, xquat0)
    world = xpos + _math.rotate(anchor, xquat)
    motion = world - world0
    relative = motion[..., 1, :] - motion[..., 0, :]
    gap = gap0 + np.sum(normal * relative, axis=-1)
    return np.where(valid[..., None, None], world, 0), np.where(valid, gap, 0)
