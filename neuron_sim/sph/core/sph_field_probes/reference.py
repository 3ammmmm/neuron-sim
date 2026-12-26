"""Read moving SPH probes from a particle snapshot using the 3D Poly6 kernel."""

import numpy as np


def run(pos, mass, density, valid, probe_pos, radius, *, vel=None, temperature=None, concentration=None):
    """Sample (E,P,3) points with scalar, (P,) or (E,P) support radii.

    pos (E,N,3) sets precision. mass, density and valid are (E,N). Each
    neighbor contributes (mass/density) W to support. Positive support
    enables the normalized density and sets valid; empty rows return zeros.
    Nonfinite probe positions or nonpositive/nonfinite radii disable a row.

    Supplied fields also return <name>_support and <name>_valid. A missing
    velocity component excludes the whole vector (E,N,3); temperature (E,N)
    and concentration (E,N) or (E,N,C) exclude nonfinite samples per scalar.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('mass, density and valid must match pos')
    probe_pos = np.asarray(probe_pos, dtype=dtype)
    if probe_pos.ndim != 3 or len(probe_pos) != len(pos) or probe_pos.shape[-1] != 3:
        raise ValueError('expected probe_pos (E,P,3)')
    shape = probe_pos.shape[:2]
    radius = np.broadcast_to(np.asarray(radius, dtype=dtype), shape)
    enabled = np.isfinite(probe_pos).all(axis=-1) & np.isfinite(radius) & (radius > 0)
    active = valid & np.isfinite(pos).all(axis=-1)
    active &= np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    volume = np.zeros_like(mass)
    np.divide(mass, density, out=volume, where=active)

    result = dict(support=np.zeros(shape, dtype=dtype), density=np.zeros(shape, dtype=dtype))
    fields = {}
    for name, values in (('vel', vel), ('temperature', temperature), ('concentration', concentration)):
        if values is None:
            continue
        values = np.asarray(values, dtype=dtype)
        expected = pos.shape if name == 'vel' else mass.shape
        if name == 'concentration' and values.ndim == 3:
            expected = (*mass.shape, values.shape[2])
        if values.shape != expected:
            raise ValueError(f'invalid {name} shape')
        fields[name] = values
        result[name] = np.zeros(shape + values.shape[2:], dtype=dtype)
        support_shape = shape if name == 'vel' else result[name].shape
        result[name + '_support'] = np.zeros(support_shape, dtype=dtype)

    for env, probe in zip(*np.nonzero(enabled), strict=True):
        indices = np.flatnonzero(active[env])
        delta = pos[env, indices] - probe_pos[env, probe]
        distance2 = np.sum(delta * delta, axis=1)
        length = radius[env, probe]
        radius2 = length * length
        inside = distance2 < radius2
        neighbors = indices[inside]
        if not neighbors.size:
            continue
        factor = 1 - distance2[inside] / radius2
        scale = dtype.type(315 / (64 * np.pi)) / (radius2 * length)
        weight = volume[env, neighbors] * (scale * (factor * factor * factor))
        support = weight.sum()
        if support <= 0:
            continue
        row = (env, probe)
        result['support'][row] = support
        result['density'][row] = (weight * density[env, neighbors]).sum() / support
        for name, field in fields.items():
            samples = field[env, neighbors]
            present = np.isfinite(samples)
            if name == 'vel':
                present = present.all(axis=1, keepdims=True)
            weights = np.where(present, weight[:, None] if samples.ndim == 2 else weight, 0)
            total = weights.sum(axis=0)
            numerator = (weights * np.where(present, samples, 0)).sum(axis=0)
            result[name + '_support'][row] = total[0] if name == 'vel' else total
            result[name][row] = numerator / np.where(total > 0, total, 1)

    result['valid'] = result['support'] > 0
    for name in fields:
        result[name + '_valid'] = result[name + '_support'] > 0
    return result
