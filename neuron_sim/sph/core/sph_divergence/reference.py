"""Velocity-level SPH projection on a supplied, frozen neighbor graph."""

import numpy as np


def sph_divergence(vel, mass, density, valid, fixed, pair, pair_valid, grad_i, iterations):
    """Apply half-relaxed Jacobi pressure impulses only to compressive flow.

    vel (E,N,3) sets precision. Particle fields are (E,N). Each undirected
    pair (E,P,2) occurs once, with mask (E,P) and first-end gradient (E,P,3).
    Fixed samples supply volume and velocity but have no pressure or mobility.
    Invalid samples and nonpositive/nonfinite masses or densities are omitted.

    (B v)_i = sum_j (m_j/rho_j) grad_i W_ij dot (v_j-v_i).
    With inverse mobile mass W, response is diag(B W B.T) on mobile rows.
    pressure_delta = max(-B v, 0)/(2 response); velocity_delta = W B.T pressure_delta.
    Divergence (E,R+1,N) includes the exit check, even for R=0. Increments
    (E,R,N) and (E,R,N,3) are per round. No density or position is advanced.
    """
    velocity = np.array(vel, copy=True)
    dtype = velocity.dtype
    if velocity.ndim != 3 or velocity.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 vel (env, particle, 3)')
    nenv, count = velocity.shape[:2]
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    fixed = np.asarray(fixed, dtype=bool)
    if not mass.shape == density.shape == valid.shape == fixed.shape == (nenv, count):
        raise ValueError('particle fields must match vel')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    gradient = np.asarray(grad_i, dtype=dtype)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if gradient.shape != (*enabled.shape, 3):
        raise ValueError('expected grad_i (env, slot, 3)')
    env, slot = np.nonzero(enabled)
    left, right = pair[env, slot].T
    if np.any((left == right) | (left < 0) | (right < 0) | (left >= count) | (right >= count)):
        raise ValueError('enabled pairs require distinct local particle IDs')

    active = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    mobile = active & ~fixed
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    inverse = np.divide(1, mass, out=np.zeros_like(mass), where=mobile)
    keep = active[env, left] & active[env, right]
    ends = pair[env[keep], slot[keep]]
    grad = gradient[env[keep], slot[keep]]
    row = (env[keep, None], ends)
    neighbor = (row[0], ends[:, ::-1])
    blocks = volume[neighbor][..., None] * np.stack((grad, -grad), axis=1)
    center = np.zeros_like(velocity)
    np.add.at(center, row, -blocks)
    response = inverse * np.sum(center * center, axis=-1)
    np.add.at(response, row, inverse[neighbor] * np.sum(blocks * blocks, axis=-1))
    response[~mobile] = 0
    solve = (response > 0) & np.isfinite(response)

    divergence = np.zeros((nenv, iterations + 1, count), dtype)
    pressure = np.zeros((nenv, iterations, count), dtype)
    change = np.zeros((*pressure.shape, 3), dtype)
    for step in range(iterations + 1):
        current = divergence[:, step]
        relative = velocity[neighbor] - velocity[row]
        np.add.at(current, row, np.sum(blocks * relative, axis=-1))
        if step == iterations:
            break
        delta = pressure[:, step]
        np.divide(0.5 * np.maximum(-current, 0), response, out=delta, where=solve)
        impulse = center * delta[..., None]
        np.add.at(impulse, neighbor, blocks * delta[row][..., None])
        change[:, step] = inverse[..., None] * impulse
        velocity[solve] += change[:, step][solve]

    return dict(divergence=divergence, response=response, no_response=~solve,
                pressure_delta=pressure, velocity_delta=change, vel=velocity)
