"""Fixed-round SPH density projection on a frozen neighbor graph."""

import numpy as np


def sph_density_projection(pos, predicted_vel, mass, density, reference_density, valid, fixed,
                           pair, pair_valid, grad_i, dt, iterations, *, min_neighbors=1):
    """Project compression using half-relaxed Jacobi steps in pos precision.

    pos and predicted_vel are (E,N,3); particle fields are (E,N), with
    reference_density broadcastable to that shape. dt is scalar or (E,).
    Supply each undirected neighbor once in pair (E,P,2), with pair_valid
    (E,P) and first-endpoint kernel gradient (E,P,3). Ignore padding.
    Fixed neighbors contribute mass and prescribed velocity but never move.

    For g_ij = grad_i W_ij, use rho_dot_i = sum m_j (v_i-v_j).g_ij.
    The diagonal response to normalized pressure p_i/rho_i² is
    D_i = dt² (|sum m_j g_ij|² + m_i sum_mobile m_j |g_ij|²).
    Only mobile rows with enough neighbors and D_i > 0 generate increments;
    all mobile endpoints receive pair responses. Histories are environment
    first: rate, prediction and positive excess (E,iterations+1,N) include
    the final check; pressure_delta (E,iterations,N) contains increments only.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    dtype = pos.dtype
    nenv, nparticle = pos.shape[:2]
    vel = np.array(predicted_vel, dtype=dtype, copy=True)
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    fixed = np.asarray(fixed, dtype=bool)
    if vel.shape != pos.shape or not mass.shape == density.shape == valid.shape == fixed.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    rest = np.broadcast_to(np.asarray(reference_density, dtype=dtype), mass.shape)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))[:, None]
    if np.any(~np.isfinite(step) | (step < 0)):
        raise ValueError('expected finite nonnegative dt')
    for count in (iterations, min_neighbors):
        if not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError('iterations and min_neighbors must be nonnegative integers')

    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    gradient = np.asarray(grad_i, dtype=dtype)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if gradient.shape != (*enabled.shape, 3):
        raise ValueError('expected grad_i (env, slot, 3)')
    env, slot = np.nonzero(enabled)
    first, second = pair[env, slot].T
    if np.any((first == second) | (first < 0) | (second < 0) | (first >= nparticle) | (second >= nparticle)):
        raise ValueError('enabled pairs require distinct local particle IDs')
    active = valid & np.isfinite(mass) & (mass > 0)
    mobile = active & ~fixed
    keep = active[env, first] & active[env, second]
    env, first, second = env[keep], first[keep], second[keep]
    grad = gradient[env, slot[keep]]
    rows = (env[:, None], np.stack((first, second), axis=1))
    other = (env[:, None], rows[1][:, ::-1])
    weights = mass[other]
    count = np.zeros(mass.shape, np.int32)
    np.add.at(count, rows, 1)
    summed = np.zeros_like(pos)
    np.add.at(summed, rows, weights[..., None] * np.stack((grad, -grad), axis=1))
    diagonal = np.zeros_like(mass)
    np.add.at(diagonal, rows, np.where(mobile[other], weights, 0) * np.sum(grad * grad, axis=1)[:, None])
    denominator = step * step * (np.sum(summed * summed, axis=2) + np.where(active, mass, 0) * diagonal)
    solve = mobile & (count >= min_neighbors) & (denominator > 0)

    rate = np.zeros((nenv, iterations + 1, nparticle), dtype)
    prediction = np.zeros_like(rate)
    excess = np.zeros_like(rate)
    pressure_delta = np.zeros((nenv, iterations, nparticle), dtype)
    for iteration in range(iterations + 1):
        relative = vel[env, first] - vel[env, second]
        np.add.at(rate[:, iteration], rows, weights * np.sum(relative * grad, axis=1)[:, None])
        predicted = np.where(active, density, 0) + step * rate[:, iteration]
        prediction[:, iteration] = predicted
        excess[:, iteration] = np.maximum(predicted - np.where(active, rest, 0), 0)
        if iteration == iterations:
            break
        delta = pressure_delta[:, iteration]
        np.divide(0.5 * excess[:, iteration], denominator, out=delta, where=solve)
        scale = step[env, 0] * (delta[env, first] + delta[env, second])
        response = scale[:, None] * grad
        change = np.zeros_like(vel)
        np.add.at(change, rows, weights[..., None] * np.stack((-response, response), axis=1))
        vel[mobile] += change[mobile]

    new_pos = pos.copy()
    moved = mobile & (step != 0)
    new_pos[moved] += step[np.nonzero(moved)[0]] * vel[moved]
    return dict(density_rate=rate, predicted_density=prediction, constraint=excess,
                denominator=denominator, pressure_delta=pressure_delta, vel=vel, pos=new_pos)
