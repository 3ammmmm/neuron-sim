"""Unilateral normal impulse update for one TGS substep."""

import numpy as np


def tgs_normal_impulse(normal_velocity, target_velocity, effective_mass, old_impulse, valid):
    """Return accumulated impulse and applied change per (environment, contact).

    Both velocities are positive for separation (side 1 relative to side 0).
    The caller supplies the full target. Zero effective mass preserves the
    nonnegative old impulse with no change; invalid slots return two zeros.
    """
    active = valid & (effective_mass > 0)
    trial = np.zeros_like(normal_velocity)
    np.subtract(target_velocity, normal_velocity, out=trial, where=active)
    np.multiply(effective_mass, trial, out=trial, where=active)
    previous = np.where(valid, old_impulse, 0)
    accumulated = np.maximum(previous + trial, 0)
    return accumulated, accumulated - previous
