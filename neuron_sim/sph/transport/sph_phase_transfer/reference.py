"""Conservative partition-driven transfer across SPH material interfaces."""

import numpy as np

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors


def _budget(index, request, available):
    total = np.zeros_like(available)
    np.add.at(total, index, request)
    scale = np.ones_like(total)
    np.divide(available, total, out=scale, where=(total > 0) & (total > available))
    return scale[index]


def run(pos, material, mass, component_mass, saturation, component, partition, smoothing_length, rate, dt, valid):
    """Advance one channel of (E,N,C) masses without changing carrier mass.

    pos (E,N,3) sets precision. material, mass, valid and saturation (maximum
    selected mass) are (E,N). For materials a < b, partition[a,b] = c_b/c_a
    at equilibrium; only the strict upper triangle is used. Relax toward
    isolated pair equilibrium by min(1, dt*rate*(1-r²/h²)³), then jointly
    limit outgoing and incoming requests against separate start-of-step budgets.
    rate (1/s) and h are scalars, dt is scalar or (E,).

    pair (E,P,2) lists local IDs in increasing order, padded with -1 up to
    the batch maximum. pair_exchange is mass received at each end; exchange
    (E,N) is its net sum. Concentrations are mass ratios (zero for undefined
    carrier mass). Return component_mass in original slot order for the next step.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    material = np.asarray(material)
    valid = np.asarray(valid, dtype=bool)
    mass = np.asarray(mass, dtype=dtype)
    capacity = np.asarray(saturation, dtype=dtype)
    if not material.shape == valid.shape == mass.shape == capacity.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    updated = np.array(component_mass, dtype=dtype, copy=True)
    if updated.ndim != 3 or updated.shape[:2] != mass.shape:
        raise ValueError('expected component_mass (env, particle, channel)')
    if (not isinstance(component, (int, np.integer)) or isinstance(component, bool)
            or not 0 <= component < updated.shape[2]):
        raise ValueError('invalid component index')
    stock = updated[..., component]
    usable = np.isfinite(mass) & (mass > 0)
    active = valid & usable & np.isfinite(pos).all(axis=-1)
    if not np.all((stock[active] >= 0) & (stock[active] <= capacity[active]) & np.isfinite(capacity[active])):
        raise ValueError('active selected masses must be within finite saturation limits')
    table = np.asarray(partition, dtype=dtype)
    if table.ndim != 2 or table.shape[0] != table.shape[1]:
        raise ValueError('expected square partition matrix')
    ratios = table[np.triu_indices(len(table), 1)]
    if not np.all(np.isfinite(ratios) & (ratios > 0)):
        raise ValueError('partition ratios must be finite and positive')
    if material.dtype.kind not in 'iu' or np.any((material[active] < 0) | (material[active] >= len(table))):
        raise ValueError('expected integer material IDs in partition matrix')
    radius = np.asarray(smoothing_length, dtype=dtype)
    rate = np.asarray(rate, dtype=dtype)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    if rate.ndim or not np.isfinite(rate) or rate < 0 or not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected finite nonnegative rate and dt')

    particles = mass.shape[1]
    neighbors = sph_cell_neighbors(pos, active, (0, 0, 0), radius, radius, particles)
    if neighbors.overflow.any():
        neighbors = sph_cell_neighbors(pos, active, (0, 0, 0), radius, radius, neighbors.count.max())
    env, slot = np.nonzero(neighbors.pair_valid)
    first, second = neighbors.pair[env, slot].T
    cross = material[env, first] != material[env, second]
    env, first, second = env[cross], first[cross], second[cross]
    count = np.bincount(env, minlength=len(pos))
    slot = np.arange(len(env)) - (count.cumsum() - count)[env]
    pair = np.full((len(pos), count.max(initial=0), 2), -1, np.int32)
    pair[env, slot] = np.stack((first, second), axis=1)

    forward = material[env, first] < material[env, second]
    low = env, np.where(forward, first, second)
    high = env, np.where(forward, second, first)
    ratio = table[material[low], material[high]]
    distance2 = np.sum((pos[low] - pos[high]) ** 2, axis=1)
    radial = 1 - distance2 / (radius * radius)
    fraction = np.minimum(1, step[env] * rate * radial * radial * radial)
    drive = ratio * (stock[low] / mass[low]) - stock[high] / mass[high]
    request = fraction * drive / (ratio / mass[low] + 1 / mass[high])
    signed = np.where(forward, request, -request)
    donor = env, np.where(signed > 0, first, second)
    receiver = env, np.where(signed > 0, second, first)
    give = _budget(donor, abs(signed), stock)
    room = np.subtract(capacity, stock, out=np.zeros_like(stock), where=active)
    take = _budget(receiver, abs(signed), room)
    amount = signed * np.minimum(give, take)
    transfers = np.zeros(pair.shape, dtype=dtype)
    transfers[env, slot] = np.stack((-amount, amount), axis=1)
    exchange = np.zeros_like(mass)
    np.add.at(exchange, (env[:, None], pair[env, slot]), transfers[env, slot])
    moving = exchange != 0
    stock[moving] = np.clip(stock[moving] + exchange[moving], 0, capacity[moving])
    concentration = np.divide(updated, mass[..., None], out=np.zeros_like(updated), where=usable[..., None])
    return dict(pair=pair, pair_valid=pair[..., 0] >= 0, pair_exchange=transfers, exchange=exchange,
                component_mass=updated, concentration=concentration)
