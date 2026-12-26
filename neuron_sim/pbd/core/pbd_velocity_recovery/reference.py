"""Recover PBD particle velocities after constraint projection."""

import numpy as np


def pbd_velocity_recovery(timestep, original_position, projected_position, inv_mass, valid) -> np.ndarray:
    """Return new (nenv, nparticle, 3) velocities, zero for fixed points and padding.

    Both positions include the environment axis. Inverse mass and boolean
    validity have shape (nenv, nparticle). A timestep that is not a finite
    positive scalar in the particle dtype raises ValueError.
    """
    shape = original_position.shape
    if len(shape) != 3 or shape[-1] != 3 or projected_position.shape != shape:
        raise ValueError('expected matching (nenv, nparticle, 3) positions')
    if inv_mass.shape != shape[:2] or valid.shape != shape[:2] or valid.dtype != np.bool_:
        raise ValueError('expected per-particle inverse mass and boolean validity')
    dtype = original_position.dtype
    if dtype not in (np.float32, np.float64) or projected_position.dtype != dtype or inv_mass.dtype != dtype:
        raise TypeError('expected matching float32 or float64 particle arrays')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if np.any(valid & ~(inv_mass >= 0)):
        raise ValueError('valid particles require nonnegative inverse mass')

    dynamic = valid & (inv_mass > 0)
    velocity = np.zeros_like(original_position)
    velocity[dynamic] = (projected_position[dynamic] - original_position[dynamic]) / dt
    return velocity
