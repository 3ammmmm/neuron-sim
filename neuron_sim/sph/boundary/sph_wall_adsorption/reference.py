"""Reversible exchange of one SPH mass fraction with finite wall reservoirs."""

import numpy as np


def _limit(index, change, stock, room):
    scale = np.ones_like(change)
    for demand, budget in ((-change, stock), (change, room)):
        total = np.zeros_like(budget)
        np.add.at(total, index, np.maximum(demand, 0))
        limited = (demand > 0) & (total[index] > budget[index])
        np.divide(budget[index], total[index], out=scale, where=limited)
    return scale


def run(pos, mass, concentration, valid, boundary_pos, boundary_valid, wall_id,
        inventory, capacity, smoothing_length, adsorption_rate, desorption_rate, dt):
    """Advance (E,N) concentrations and (E,W) inventories in pos precision.

    Each valid (E,B) sample belongs to one wall. For r < h its signed
    request into that wall is dt*(1-r²/h²)³*(ka*c*(capacity-stock)
    - kd*(1-c)*stock). Rates and h are scalars; dt is scalar or (E,).
    Both endpoints ration incoming and outgoing mass separately before commit.

    pair lists local (particle, sample) IDs padded with -1. pair_exchange
    gives mass received at each end, exchange and wall_exchange are net
    masses per step, wall_flux is mass per time (zero for a zero step).
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    mass = np.asarray(mass, dtype=dtype)
    concentration = np.asarray(concentration, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if not mass.shape == concentration.shape == valid.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    active = valid & np.isfinite(pos).all(axis=-1) & np.isfinite(mass) & (mass > 0)
    if not np.all((concentration[active] >= 0) & (concentration[active] <= 1)):
        raise ValueError('active mass fractions must lie in [0,1]')
    inventory = np.asarray(inventory, dtype=dtype)
    capacity = np.asarray(capacity, dtype=dtype)
    if inventory.ndim != 2 or len(inventory) != len(pos) or capacity.shape != inventory.shape:
        raise ValueError('expected inventory and capacity (E,W)')
    if not np.all((inventory >= 0) & (inventory <= capacity) & np.isfinite(capacity)):
        raise ValueError('inventory must lie within finite capacity')
    boundary_pos = np.asarray(boundary_pos, dtype=dtype)
    boundary_valid = np.asarray(boundary_valid, dtype=bool)
    wall_id = np.asarray(wall_id)
    if (wall_id.ndim != 2 or len(wall_id) != len(pos) or boundary_valid.shape != wall_id.shape
            or boundary_pos.shape != (*wall_id.shape, 3) or wall_id.dtype.kind not in 'iu'):
        raise ValueError('expected boundary samples with integer wall_id (E,B)')
    enabled = boundary_valid & np.isfinite(boundary_pos).all(axis=-1)
    if np.any((wall_id[enabled] < 0) | (wall_id[enabled] >= inventory.shape[1])):
        raise ValueError('invalid wall index')
    radius, attach, release = np.asarray([smoothing_length, adsorption_rate, desorption_rate], dtype=dtype)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    if (radius.ndim or not np.isfinite([radius, attach, release]).all() or radius <= 0 or attach < 0
            or release < 0 or not np.all(np.isfinite(step) & (step >= 0))):
        raise ValueError('expected positive h and nonnegative rates and dt, all finite')

    rows = []
    for env in range(len(pos)):
        particles = np.flatnonzero(active[env])
        samples = np.flatnonzero(enabled[env])
        delta = pos[env, particles, None] - boundary_pos[env, samples]
        distance2 = np.sum(delta * delta, axis=-1)
        first, second = np.nonzero(distance2 < radius * radius)
        rows.append((particles[first], samples[second], distance2[first, second]))

    width = max((len(row[0]) for row in rows), default=0)
    pair = np.full((len(pos), width, 2), -1, np.int32)
    transfers = np.zeros(pair.shape, dtype=dtype)
    exchange = np.zeros_like(mass)
    wall_exchange = np.zeros_like(inventory)
    for env, (particle, sample, distance2) in enumerate(rows):
        wall = wall_id[env, sample]
        stock = inventory[env]
        room = capacity[env] - stock
        fraction = concentration[env, particle]
        radial = 1 - distance2 / (radius * radius)
        drive = attach * fraction * room[wall] - release * (1 - fraction) * stock[wall]
        request = step[env] * radial**3 * drive
        carrier = np.where(active[env], mass[env], 0)
        field = np.where(active[env], concentration[env], 0)
        particle_scale = _limit(particle, -request, carrier * field, carrier * (1 - field))
        wall_scale = _limit(wall, request, stock, room)
        amount = request * np.minimum(particle_scale, wall_scale)
        pair[env, :len(amount)] = np.column_stack((particle, sample))
        transfers[env, :len(amount)] = np.column_stack((-amount, amount))
        np.add.at(exchange[env], particle, -amount)
        np.add.at(wall_exchange[env], wall, amount)

    updated = concentration.copy()
    moving = exchange != 0
    updated[moving] = np.clip(updated[moving] + exchange[moving] / mass[moving], 0, 1)
    flux = np.divide(wall_exchange, step[:, None], out=np.zeros_like(inventory), where=step[:, None] > 0)
    return dict(pair=pair, pair_valid=pair[..., 0] >= 0, pair_exchange=transfers, exchange=exchange,
                wall_exchange=wall_exchange, wall_flux=flux, concentration=updated,
                inventory=np.clip(inventory + wall_exchange, 0, capacity))
