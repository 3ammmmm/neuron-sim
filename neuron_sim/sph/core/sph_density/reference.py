"""Three-dimensional SPH neighborhoods and mass density, rebuilt each frame."""

import numpy as np


def run(pos, mass, valid, smoothing_length):
    """Use (env, particle, xyz) positions, (env, particle) masses and flags, and scalar h.

    Return (neighbor_id, neighbor_valid, density). Slot (env, i, j) holds local
    index j if both particles are valid and r² < h², else -1 and False.
    Density (env, i) sums m_j W(r_ij), including self once, zero for invalid i.
    Poly6: W = 315/(64 π h³) (1 - r²/h²)³ inside support, zero elsewhere.
    Add contributions in ascending order for reproducibility under relabeling.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nparticle, 3)')
    mass = np.asarray(mass, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('mass and valid must match the environment and particle axes')
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('h must be a positive finite scalar')

    pos = np.where(valid[..., None], pos, 0)
    mass = np.where(valid, mass, 0)
    delta = pos[:, :, None, :] - pos[:, None, :, :]
    distance2 = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    active = valid[:, :, None] & valid[:, None, :] & (distance2 < radius2)
    neighbor_id = np.where(active, np.arange(pos.shape[1], dtype=np.int32), -1)

    scale = pos.dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    factor = np.where(active, 1 - distance2 / radius2, 0)
    weights = scale * (factor * factor * factor)
    terms = np.sort(weights * mass[:, None, :], axis=-1)
    density = np.zeros_like(mass)
    for slot in range(pos.shape[1]):
        density += terms[..., slot]
    return neighbor_id, active, density
