"""Conservative transport of passive mass fractions on supplied SPH pairs."""

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm


def _scale(index, demand, capacity, fixed):
    total = np.zeros_like(capacity)
    np.add.at(total, index, demand)
    scale = np.ones_like(total)
    np.divide(capacity, total, out=scale, where=(total > capacity) & ~fixed[..., None])
    return scale[index]


def run(pos, mass, density, concentration, smoothing_length, diffusivity, dt, valid, pair, pair_valid,
        fixed=None, cumulative_exchange=None):
    """Advance independent [0,1] channels (E,N,C) in pos (E,N,3) precision.

    mass, density, valid and optional fixed are (E,N). For each enabled slot
    (E,P,2), transfer dt D m_i m_j mean(1/rho) L |c_j-c_i| from high to low,
    L = 45 max(h-r,0)/(pi h^6). D is scalar or (C,), dt scalar or (E,).
    Repeated slots count separately. Fixed particles are unlimited reservoirs
    at their input concentrations; two fixed particles do not interact.

    pair_exchange (E,P,2,C) is signed mass received. exchange (E,N,C) sums
    these amounts, including reservoir entries. Pass cumulative_exchange
    (same shape, initially zero) back each step. boundary_exchange (E,C) is
    this step's net supply to free particles, positive for injection.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    fixed = np.zeros_like(valid) if fixed is None else np.asarray(fixed, dtype=bool)
    if not mass.shape == density.shape == valid.shape == fixed.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    field = np.asarray(concentration, dtype=dtype)
    if field.ndim != 3 or field.shape[:2] != mass.shape or not field.shape[2]:
        raise ValueError('expected concentration (env, particle, channel)')
    history = np.zeros_like(field) if cumulative_exchange is None else np.asarray(cumulative_exchange, dtype=dtype)
    if history.shape != field.shape:
        raise ValueError('cumulative_exchange must match concentration')
    radius = np.asarray(smoothing_length, dtype=dtype)
    coefficient = np.broadcast_to(np.asarray(diffusivity, dtype=dtype), (field.shape[2],))
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if not all(np.all(np.isfinite(values) & (values >= 0)) for values in (coefficient, step)):
        raise ValueError('expected finite nonnegative diffusivity and dt')

    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    if (enabled.ndim != 2 or len(enabled) != len(pos) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    env, slot = np.nonzero(enabled)
    ends = pair[env, slot]
    if np.any(ends < 0) or np.any(ends >= mass.shape[1]) or np.any(ends[:, 0] == ends[:, 1]):
        raise ValueError('enabled pairs require distinct local particle IDs')
    active = valid & np.isfinite(pos).all(axis=-1)
    active &= np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    if not np.all((field[active] >= 0) & (field[active] <= 1)):
        raise ValueError('active concentrations must be in [0,1]')
    indices = (env[:, None], ends)
    keep = active[indices].all(axis=1) & ~fixed[indices].all(axis=1)
    env, slot, ends = env[keep], slot[keep], ends[keep]
    left, right = (env, ends[:, 0]), (env, ends[:, 1])
    distance = norm(pos[left] - pos[right])
    kernel = (dtype.type(45 / np.pi) / radius**6) * np.maximum(radius - distance, 0)
    weight = (mass[left] * mass[right]) * (0.5 * (1 / density[left] + 1 / density[right]))
    raw = (step[env] * weight * kernel)[:, None] * coefficient * (field[right] - field[left])

    indices = (env[:, None], ends)
    requests = np.stack((raw, -raw), axis=1)
    available = np.where(active, mass, 0)[..., None]
    fraction = np.where(active[..., None], field, 0)
    give = _scale(indices, np.maximum(-requests, 0), available * fraction, fixed)
    take = _scale(indices, np.maximum(requests, 0), available * (1 - fraction), fixed)
    limit = np.where(requests > 0, take, give).min(axis=1)
    transfers = requests * limit[:, None, :]
    pairs = np.zeros((*pair.shape, field.shape[2]), dtype=dtype)
    pairs[env, slot] = transfers
    exchange = np.zeros_like(field)
    np.add.at(exchange, indices, transfers)
    updated = field.copy()
    moving = np.nonzero(~fixed[..., None] & (exchange != 0))
    change = exchange[moving] / mass[moving[:2]]
    updated[moving] = np.clip(field[moving] + change, 0, 1)
    cumulative = history.copy()
    np.add(history, exchange, out=cumulative, where=exchange != 0)
    boundary = -np.where(fixed[..., None], exchange, 0).sum(axis=1)
    return dict(concentration=updated, pair_exchange=pairs, exchange=exchange,
                cumulative_exchange=cumulative, boundary_exchange=boundary)
