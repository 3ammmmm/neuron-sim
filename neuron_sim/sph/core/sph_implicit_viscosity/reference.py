"""Fixed-round implicit viscosity on a frozen, undirected SPH graph."""

import numpy as np


def sph_implicit_viscosity(vel, mass, valid, pair, pair_valid, weight, wall_id, nwall, dt, iterations):
    """Solve backward Euler using mass-scaled Richardson with a common step per environment.

    vel (E,N,3) holds incoming fluid velocities u and prescribed end-step wall
    sample velocities. wall_id (E,N) is -1 for fluid, otherwise in [0,nwall).
    Only valid (E,N) fluid nodes need positive mass (kg). Each active slot of
    pair (E,P,2) supplies one symmetric weight (E,P) in kg/s, e.g. mu Vi Vj L
    frozen at the start of the step. Repeats add; padding and wall-wall edges
    do not contribute. dt (seconds) is scalar or (E,).

    For fluid rows, M(v-u) = dt F(v), F_i = sum w_ij (v_j-v_i). Starting
    at u, relax edge impulses toward dt F_edge(v_old) simultaneously, then
    rebuild v_new from u and the accumulated impulses. This is equivalent to
    v_new = v_old + alpha M^-1 residual, but balances both ends even before
    convergence. 1/alpha bounds the mass-scaled spectral radius by row sums.

    residual (E,iterations,N,3) is dt F - M(v-u) after each round, zero on
    walls. pair_impulse (E,P,3) acts on endpoint zero; impulse (E,N,3) is
    fluid-only (N s). wall_force (E,nwall,3) is the opposite exchange over
    dt (N), zero for dt=0. All outputs use vel precision.
    """
    initial = np.asarray(vel)
    dtype = initial.dtype
    if initial.ndim != 3 or initial.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 vel (env, particle, 3)')
    nenv, count = initial.shape[:2]
    for size in (iterations, nwall):
        if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 0:
            raise ValueError('iterations and nwall must be nonnegative integers')
    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    wall_id = np.asarray(wall_id)
    if not mass.shape == valid.shape == wall_id.shape == (nenv, count) or wall_id.dtype.kind != 'i':
        raise ValueError('expected matching mass, valid and signed integer wall_id')
    if np.any(valid & ((wall_id < -1) | (wall_id >= nwall))):
        raise ValueError('invalid wall ID')
    fluid = valid & (wall_id == -1)
    if np.any(fluid & (~np.isfinite(mass) | (mass <= 0))) or not np.isfinite(initial[valid]).all():
        raise ValueError('expected finite velocities and positive finite fluid masses')
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    if np.any(~np.isfinite(step) | (step < 0)):
        raise ValueError('expected finite nonnegative dt')

    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    weight = np.asarray(weight, dtype=dtype)
    if enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2) or pair.dtype.kind not in 'iu':
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if weight.shape != enabled.shape or np.any(enabled & (~np.isfinite(weight) | (weight < 0))):
        raise ValueError('expected finite nonnegative enabled weights')
    env, slot = np.nonzero(enabled)
    first, second = pair[env, slot].T
    if np.any((first == second) | (first < 0) | (second < 0) | (first >= count) | (second >= count)):
        raise ValueError('enabled pairs require distinct local particle IDs')
    keep = valid[env, first] & valid[env, second] & (fluid[env, first] | fluid[env, second])
    env, slot = env[keep], slot[keep]
    left, right = (env, first[keep]), (env, second[keep])
    coupling = step[env] * weight[env, slot]
    degree = np.zeros_like(mass)
    np.add.at(degree, left, coupling)
    np.add.at(degree, right, coupling)
    degree[fluid] /= mass[fluid]
    degree[~fluid] = 0
    alpha = 1 / (1 + 2 * degree.max(axis=1, initial=0))

    velocity = initial.copy()
    exchange = np.zeros((*enabled.shape, 3), dtype)
    impulse = np.zeros_like(initial)
    residual = np.zeros((nenv, iterations, count, 3), dtype)
    target = coupling[:, None] * (velocity[right] - velocity[left])
    for iteration in range(iterations):
        previous = exchange[env, slot]
        current = previous + alpha[env, None] * (target - previous)
        exchange[env, slot] = current
        impulse.fill(0)
        np.add.at(impulse, left, current)
        np.add.at(impulse, right, -current)
        velocity[fluid] = initial[fluid] + impulse[fluid] / mass[fluid, None]
        target = coupling[:, None] * (velocity[right] - velocity[left])
        rows = residual[:, iteration]
        np.add.at(rows, left, target)
        np.add.at(rows, right, -target)
        rows[fluid] -= mass[fluid, None] * (velocity[fluid] - initial[fluid])
        rows[~fluid] = 0

    wall_force = np.zeros((nenv, nwall, 3), dtype)
    walls = valid & ~fluid
    np.add.at(wall_force, (np.nonzero(walls)[0], wall_id[walls]), impulse[walls])
    np.divide(wall_force, step[:, None, None], out=wall_force, where=step[:, None, None] > 0)
    impulse[walls] = 0
    return dict(vel=velocity, residual=residual, impulse=impulse, pair_impulse=exchange, wall_force=wall_force)
