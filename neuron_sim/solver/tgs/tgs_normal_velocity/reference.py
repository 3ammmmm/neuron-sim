"""World-space contact normal velocity for one TGS substep."""

import numpy as np


def tgs_normal_velocity(linear, angular, arm, normal, valid):
    """Return (environment, contact) speeds, positive separating, negative closing.

    Each slot has (2, 3) world-frame COM velocities, angular velocities and
    arms from each COM to the same point. The unit normal points from side 0
    to side 1. Invalid slots ignore all input padding and return zero.
    """
    active = valid[..., None, None]
    spin = np.cross(np.where(active, angular, 0), np.where(active, arm, 0))
    point = np.where(active, linear, 0) + spin
    relative = point[..., 1, :] - point[..., 0, :]
    return np.sum(relative * np.where(valid[..., None], normal, 0), axis=-1)
