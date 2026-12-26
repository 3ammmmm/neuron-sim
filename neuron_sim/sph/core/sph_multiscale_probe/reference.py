"""Volume-weighted Poly6 interpolation at moving points."""

import numpy as np

from neuron_sim.sph.core.sph_multiscale_probe.static import BINDING as BINDING


def run(pos, mass, density, valid, smoothing_length, field, probe_pos, radius):
    """Sample field (E,N,C) at probe_pos (E,P,3), in pos (E,N,3) precision.

    mass, density and valid are (E,N); smoothing_length and radius broadcast
    to (E,N) and (E,P). Both lengths must be positive, as must mass and
    density. Nonfinite rows (including any field channel) are excluded.
    Use one kernel per pair inside either support: h=max(length,radius),
    w=(mass/density)*W. The open boundary contributes neither value nor slope.

    value (E,P,C) uses w/sum(w); gradient (E,P,C,3) differentiates it in
    probe coordinates with particle data and both lengths held fixed.
    support and probe_valid (E,P) give sum(w) and its positivity. Disabled
    or empty probes have zero numeric outputs. No neighborhood is cached.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    field = np.asarray(field, dtype=dtype)
    probe_pos = np.asarray(probe_pos, dtype=dtype)
    if not mass.shape == density.shape == valid.shape == pos.shape[:2]:
        raise ValueError('mass, density and valid must match pos (E,N)')
    if field.ndim != 3 or field.shape[:2] != mass.shape:
        raise ValueError('expected field (E,N,C)')
    if probe_pos.ndim != 3 or probe_pos.shape[0] != pos.shape[0] or probe_pos.shape[-1] != 3:
        raise ValueError('expected probe_pos (E,P,3)')

    shape = probe_pos.shape[:2]
    length = np.broadcast_to(np.asarray(smoothing_length, dtype=dtype), mass.shape)
    radius = np.broadcast_to(np.asarray(radius, dtype=dtype), shape)
    active = valid & np.isfinite(pos).all(axis=-1) & np.isfinite(field).all(axis=-1)
    for quantity in (mass, density, length):
        active &= np.isfinite(quantity) & (quantity > 0)
    enabled = np.isfinite(probe_pos).all(axis=-1) & np.isfinite(radius) & (radius > 0)
    support = np.zeros(shape, dtype=dtype)
    value = np.zeros((*shape, field.shape[-1]), dtype=dtype)
    gradient = np.zeros((*value.shape, 3), dtype=dtype)
    poly6 = dtype.type(315 / (64 * np.pi))
    for env, probe in zip(*np.nonzero(enabled), strict=True):
        ids = np.flatnonzero(active[env])
        delta = probe_pos[env, probe] - pos[env, ids]
        pair_length = np.maximum(length[env, ids], radius[env, probe])
        distance2 = np.sum(delta * delta, axis=1)
        inside = distance2 < pair_length * pair_length
        if not inside.any():
            continue
        ids = ids[inside]
        scale = pair_length[inside]
        square = scale * scale
        factor = 1 - distance2[inside] / square
        volume = mass[env, ids] / density[env, ids]
        base = volume * (poly6 / (square * scale)) * factor * factor
        weight = base * factor
        total = weight.sum()
        if total <= 0:
            continue
        slope = (-6 * base / square)[:, None] * delta[inside]
        samples = field[env, ids]
        anchor = samples[weight.argmax()]
        offsets = samples - anchor
        mean = (weight @ offsets) / total
        support[env, probe] = total
        value[env, probe] = anchor + mean
        gradient[env, probe] = (offsets - mean).T @ slope / total

    return dict(value=value, gradient=gradient, support=support, probe_valid=support > 0)
