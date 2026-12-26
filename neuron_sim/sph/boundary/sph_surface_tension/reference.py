"""Continuum surface force on a supplied directed SPH neighborhood."""

import numpy as np

from neuron_sim.sph.core.sph_particle_step import sph_particle_step


def sph_surface_tension(pos, vel, mass, density, neighbor_id, neighbor_valid, smoothing_length,
                        surface_tension, dt, valid, *, gradient_threshold=0):
    """Return gradient, surface, curvature, force and advanced pos/vel in pos precision.

    States are (E,N,3), particle scalars (E,N), local neighbor IDs and flags
    (E,N,K). Each enabled slot counts once. Invalid particles or nonpositive
    or nonfinite mass/density are excluded and retain their states.

    Inside r<h use Poly6 W=315/(64*pi*h^3)*(1-r^2/h^2)^3, zero outside.
    With V=m/rho, g_i=sum V_j grad_i W points inward. Only |g| strictly above
    the scalar threshold has a unit normal n=g/|g|. On these surface particles
    kappa_i=sum V_j (n_i-n_j) dot grad_i W over surface neighbors only, so
    a convex drop has positive curvature. Apply F_i=sigma V_i kappa_i g_i
    with semi-implicit Euler (scalar or per-environment dt).
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    vel = np.asarray(vel, dtype=pos.dtype)
    mass = np.asarray(mass, dtype=pos.dtype)
    density = np.asarray(density, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('vel must match pos; particle fields must match its first two axes')
    ids = np.asarray(neighbor_id)
    flags = np.asarray(neighbor_valid, dtype=bool)
    if ids.ndim != 3 or ids.shape[:2] != mass.shape or flags.shape != ids.shape or ids.dtype.kind not in 'iu':
        raise ValueError('expected integer neighbor_id and matching neighbor_valid (env, particle, slot)')
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    sigma = np.asarray(surface_tension, dtype=pos.dtype)
    threshold = np.asarray(gradient_threshold, dtype=pos.dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('smoothing_length must be a positive finite scalar')
    for value in (sigma, threshold):
        if value.ndim or not np.isfinite(value) or value < 0:
            raise ValueError('surface_tension and gradient_threshold must be nonnegative finite scalars')

    active = valid & (mass > 0) & np.isfinite(mass) & (density > 0) & np.isfinite(density)
    active &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    env, center, slot = np.nonzero(flags)
    other = ids[env, center, slot]
    if np.any(other < 0) or np.any(other >= pos.shape[1]):
        raise ValueError('active neighbor IDs must be in range')
    keep = active[env, center] & active[env, other]
    env, center, other = env[keep], center[keep], other[keep]
    delta = pos[env, other] - pos[env, center]
    radius2 = radius * radius
    distance2 = np.sum(delta * delta, axis=-1)
    inside = distance2 < radius2
    left = env[inside], center[inside]
    right = env[inside], other[inside]
    radial = 1 - distance2[inside] / radius2
    scale = pos.dtype.type(945 / (32 * np.pi)) / (radius2 * radius2 * radius)
    weight = volume[right] * scale * radial * radial
    terms = weight[:, None] * delta[inside]
    gradient = np.zeros_like(pos)
    np.add.at(gradient, left, terms)

    length = np.linalg.norm(gradient, axis=-1)
    surface = length > threshold
    normal = np.zeros_like(pos)
    normal[surface] = gradient[surface] / length[surface, None]
    curvature = np.zeros_like(mass)
    bend = np.sum((normal[left] - normal[right]) * terms, axis=-1)
    np.add.at(curvature, left, np.where(surface[left] & surface[right], bend, 0))
    force = (sigma * volume * curvature)[..., None] * gradient
    new_pos, new_vel, _ = sph_particle_step(pos, vel, mass, force, 0, dt, active)
    return dict(gradient=gradient, surface=surface, curvature=curvature, force=force, pos=new_pos, vel=new_vel)
