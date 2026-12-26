"""Conservative SPH transfer between independent clouds."""

import numpy as np


def _divide(amount, total):
    return np.divide(amount, total, out=np.zeros_like(amount), where=total > 0)


def sph_cloud_remap(pos, vel, mass, temperature, heat_capacity, concentration, valid,
                    target_pos, target_valid, smoothing_length):
    """Remap (E,S) sources to (E,T) targets with a shared poly6 support radius.

    Positions and velocities have three components; concentration holds C
    independent mass fractions. heat_capacity is total J/K per source.
    Both weight arrays are (E,S,T): source_weight sums over targets to one,
    target_weight over sources to one, with zeros for empty neighborhoods.
    Only source_weight transports extensive quantities. Unallocated totals
    are per environment. Invalid and uncovered targets receive zero fields.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    valid = np.asarray(valid, bool)
    target_valid = np.asarray(target_valid, bool)
    if dtype not in (np.float32, np.float64) or valid.ndim != 2 or pos.shape != (*valid.shape, 3):
        raise ValueError('expected float32 or float64 pos (E,S,3) and valid (E,S)')
    if target_valid.ndim != 2 or len(target_valid) != len(valid):
        raise ValueError('expected target_valid (E,T)')

    def field(values, mask, name, components=()):
        values = np.asarray(values, dtype)
        if values.shape != (*mask.shape, *components) or not np.isfinite(values[mask]).all():
            raise ValueError(f'invalid shape or nonfinite active {name}')
        return np.where(mask[..., None] if components else mask, values, 0)

    pos = field(pos, valid, 'pos', (3,))
    target_pos = field(target_pos, target_valid, 'target_pos', (3,))
    vel = field(vel, valid, 'vel', (3,))
    mass = field(mass, valid, 'mass')
    temperature = field(temperature, valid, 'temperature')
    capacity = field(heat_capacity, valid, 'heat_capacity')
    if np.any(mass[valid] <= 0) or np.any(capacity[valid] <= 0):
        raise ValueError('active mass and heat_capacity must be positive')
    concentration = np.asarray(concentration, dtype)
    if concentration.ndim != 3 or not concentration.shape[-1]:
        raise ValueError('expected concentration (E,S,C) with C > 0')
    fractions = field(concentration, valid, 'concentration', concentration.shape[2:])
    if np.any((fractions < 0) | (fractions > 1)):
        raise ValueError('expected concentration in [0,1]')
    radius = np.asarray(smoothing_length, dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite scalar smoothing_length')

    delta = pos[:, :, None] - target_pos[:, None, :]
    distance2 = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    base = np.maximum(radius2 - distance2, 0) / radius2
    kernel = np.where(valid[:, :, None] & target_valid[:, None, :], base * base * base, 0)
    outgoing = kernel.sum(axis=2)
    incoming = kernel.sum(axis=1)
    weights = _divide(kernel, outgoing[..., None])
    missing = valid & (outgoing == 0)
    result = dict(source_weight=weights, target_weight=_divide(kernel, incoming[:, None, :]),
                  source_covered=outgoing > 0, target_covered=incoming > 0, unallocated=missing)

    def transfer(name, values):
        vector = values.ndim == 3
        columns = values if vector else values[..., None]
        received = weights.swapaxes(1, 2) @ columns
        remainder = np.where(missing[..., None], columns, 0).sum(axis=1)
        result[name] = received if vector else received[..., 0]
        result['unallocated_' + name] = remainder if vector else remainder[..., 0]

    transfer('mass', mass)
    transfer('momentum', mass[..., None] * vel)
    transfer('heat_capacity', capacity)
    transfer('heat', capacity * temperature)
    transfer('species_mass', mass[..., None] * fractions)
    result['vel'] = _divide(result['momentum'], result['mass'][..., None])
    result['temperature'] = _divide(result['heat'], result['heat_capacity'])
    result['concentration'] = _divide(result['species_mass'], result['mass'][..., None])
    return result
