"""Closed-box SPH heat and mass-fraction transport on minimum images."""

import numpy as np

from neuron_sim.sph.boundary.sph_periodic_step.reference import _wrap


def _budget(index, requests, capacity):
    total = np.zeros_like(capacity)
    np.add.at(total, index, requests)
    scale = np.ones_like(total)
    np.divide(capacity, total, out=scale, where=total > capacity)
    return scale[index]


def sph_periodic_transport(pos, mass, density, temperature, conductivity, heat_capacity, concentration,
                           valid, origin, box_size, periodic, smoothing_length, diffusivity, dt,
                           cumulative_exchange=None):
    """Rebuild all i<j slots and advance both fields from the same old state.

    pos (E,N,3) sets precision. Box vectors are shared; dt is scalar or (E,).
    Particle fields are (E,N), except concentration and cumulative_exchange
    (E,N,C) for independent mass fractions with scalar or (C,) diffusivity.
    displacement is wrapped i minus j, retaining the sign at half a box.
    Only active pairs strictly inside the radius contribute, once per pair.

    Scale each conductance by the smaller endpoint factor so dt sum(G)
    cannot exceed total heat capacity (J/K). Limit each component by both
    donor inventory and receiver space. Pair outputs are inward watts and
    inward component mass per step. Feed temperature, concentration and
    cumulative_exchange back with current positions for the next step.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    fields = [np.asarray(value, dtype=dtype) for value in
              (mass, density, temperature, conductivity, heat_capacity)]
    mass, density, temperature, conductivity, heat_capacity = fields
    valid = np.asarray(valid, dtype=bool)
    if any(value.shape != pos.shape[:2] for value in (*fields, valid)):
        raise ValueError('particle fields must match pos')
    fraction = np.asarray(concentration, dtype=dtype)
    if fraction.ndim != 3 or fraction.shape[:2] != mass.shape or not fraction.shape[2]:
        raise ValueError('expected concentration (env, particle, channel)')
    history = (np.zeros_like(fraction) if cumulative_exchange is None
               else np.asarray(cumulative_exchange, dtype=dtype))
    if history.shape != fraction.shape:
        raise ValueError('cumulative_exchange must match concentration')
    origin = np.asarray(origin, dtype=dtype)
    length = np.asarray(box_size, dtype=dtype)
    periodic = np.asarray(periodic, dtype=bool)
    if not origin.shape == length.shape == periodic.shape == (3,):
        raise ValueError('expected xyz box vectors')
    if not np.isfinite(origin).all() or not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite origin and positive finite box_size')
    radius = np.asarray(smoothing_length, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    diffusion = np.broadcast_to(np.asarray(diffusivity, dtype=dtype), (fraction.shape[2],))
    if not all(np.all(np.isfinite(value) & (value >= 0)) for value in (step, diffusion)):
        raise ValueError('expected nonnegative finite dt and diffusivity')

    active = valid & np.isfinite(pos).all(axis=-1)
    for value in fields:
        active &= np.isfinite(value)
    active &= (mass > 0) & (density > 0) & (heat_capacity > 0) & (conductivity >= 0)
    if not np.all((fraction[active] >= 0) & (fraction[active] <= 1)):
        raise ValueError('active concentrations must be in [0,1]')
    wrapped = _wrap(pos, active, origin, length, periodic, np.zeros(pos.shape, np.int64))
    first, second = np.triu_indices(mass.shape[1], 1)
    ids = np.stack((first, second), axis=-1).astype(np.int32)
    pair = np.broadcast_to(ids, (len(pos), *ids.shape))
    enabled = active[:, first] & active[:, second]
    delta = np.zeros((*enabled.shape, 3), dtype=dtype)
    np.subtract(wrapped[:, first], wrapped[:, second], out=delta, where=enabled[..., None])
    shift = periodic & (np.abs(delta) > length / 2)
    delta -= np.where(shift, np.copysign(length, delta), 0)
    squared = np.sum(delta * delta, axis=-1)
    enabled &= squared < radius * radius
    env, slot = np.nonzero(enabled)
    index = (env[:, None], ids[slot])
    left, right = (env, first[slot]), (env, second[slot])
    count = np.zeros(mass.shape, np.int32)
    np.add.at(count, index, 1)
    kernel = (dtype.type(45 / np.pi) / radius**6) * np.maximum(radius - np.sqrt(squared[env, slot]), 0)

    total = conductivity[left] + conductivity[right]
    mean = np.divide(2 * conductivity[left] * conductivity[right], total, out=np.zeros_like(total), where=total > 0)
    conductance = mean * ((mass[left] / density[left]) * (mass[right] / density[right])) * kernel
    scale = _budget(index, (step[env] * conductance)[:, None], np.where(active, heat_capacity, 0))
    rate = conductance * scale.min(axis=1) * (temperature[right] - temperature[left])
    pair_heat_rate = np.zeros(pair.shape, dtype=dtype)
    pair_heat_rate[env, slot] = np.stack((rate, -rate), axis=1)
    heat_rate = np.zeros_like(temperature)
    np.add.at(heat_rate, index, pair_heat_rate[env, slot])
    energy = step[:, None] * heat_rate
    updated = temperature.copy()
    moving = energy != 0
    updated[moving] += energy[moving] / heat_capacity[moving]

    weight = (mass[left] * mass[right]) * (0.5 * (1 / density[left] + 1 / density[right]))
    raw = (step[env] * weight * kernel)[:, None] * diffusion * (fraction[right] - fraction[left])
    requests = np.stack((raw, -raw), axis=1)
    available = np.where(active, mass, 0)[..., None]
    content = np.where(active[..., None], fraction, 0)
    give = _budget(index, np.maximum(-requests, 0), available * content)
    take = _budget(index, np.maximum(requests, 0), available * (1 - content))
    limit = np.where(requests > 0, take, give).min(axis=1)
    pair_exchange = np.zeros((*pair.shape, fraction.shape[2]), dtype=dtype)
    pair_exchange[env, slot] = requests * limit[:, None, :]
    exchange = np.zeros_like(fraction)
    np.add.at(exchange, index, pair_exchange[env, slot])
    result = fraction.copy()
    moving = np.nonzero(exchange != 0)
    result[moving] = np.clip(fraction[moving] + exchange[moving] / mass[moving[:2]], 0, 1)
    cumulative = history.copy()
    np.add(history, exchange, out=cumulative, where=exchange != 0)
    return dict(wrapped_pos=wrapped, pair=pair, pair_valid=enabled, displacement=delta, count=count,
                pair_heat_rate=pair_heat_rate, heat_rate=heat_rate, temperature=updated,
                pair_exchange=pair_exchange, exchange=exchange, concentration=result, cumulative_exchange=cumulative)
