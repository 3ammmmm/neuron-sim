"""MPM particle advection after grid-to-particle velocity recovery."""

import numpy as np


def mpm_particle_advection(position, velocity_new, dt, particle_valid):
    """Return fresh positions (m), retaining inactive slots without reading their velocity.

    Position and this frame's recovered velocity (m/s) share shape
    (env, particle, 3) and precision. dt (s) is scalar or (env,), and
    particle_valid is a boolean mask of shape (env, particle).
    """
    step = np.broadcast_to(np.asarray(dt, dtype=position.dtype), (len(position),))
    env, particle = np.nonzero(particle_valid)
    result = position.copy()
    result[env, particle] += step[env, None] * velocity_new[env, particle]
    return result
