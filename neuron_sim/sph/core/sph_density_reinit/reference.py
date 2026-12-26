"""Snapshot Shepard density correction for fluid and wall samples."""

import numpy as np

from neuron_sim.sph.core.sph_pressure.reference import sph_pressure


def sph_density_reinit(mass, density, kernel_weight, valid, boundary, update_mask,
                       reference_density, pressure_coefficient, *, min_neighbors=1, eos='linear'):
    """Normalize sum(m W) by sum((m / old_density) W) on each fluid row.

    Particle fields are (E,N), with float32 or float64 density. Directed
    kernel_weight (E,N,N) includes any self weight on the diagonal. Only
    positive finite weights and valid positive finite samples participate.
    Self contributes to both sums but not to the required neighbor count.
    Walls supply their own mass and density and are never updated. The
    broadcastable update_mask gates writes, not sampling. Pressure uses
    committed density for all active fluid, and is zero elsewhere.
    """
    density = np.asarray(density)
    dtype = density.dtype
    if density.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 density (env, particle)')
    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    boundary = np.asarray(boundary, dtype=bool)
    weight = np.asarray(kernel_weight, dtype=dtype)
    if not mass.shape == valid.shape == boundary.shape == density.shape:
        raise ValueError('particle fields must match density')
    if weight.shape != (*density.shape, density.shape[1]):
        raise ValueError('expected kernel_weight (env, particle, particle)')
    if not isinstance(min_neighbors, (int, np.integer)) or min_neighbors < 1:
        raise ValueError('min_neighbors must be a positive integer')
    update = np.broadcast_to(np.asarray(update_mask, dtype=bool), density.shape)
    active = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    fluid = active & ~boundary
    sample = fluid[:, :, None] & active[:, None, :] & np.isfinite(weight) & (weight > 0)
    count = sample.sum(axis=-1, dtype=np.int32)
    count -= sample.diagonal(axis1=1, axis2=2)

    volume = np.zeros_like(density)
    np.divide(mass, density, out=volume, where=active)
    weight = np.where(sample, weight, 0)
    numerator = np.sum(weight * np.where(active, mass, 0)[:, None, :], axis=-1)
    denominator = np.sum(weight * volume[:, None, :], axis=-1)
    updated = fluid & update & (count >= min_neighbors) & (denominator > 0)
    result = density.copy()
    np.divide(numerator, denominator, out=result, where=updated)
    pressure = sph_pressure(result, np.asarray(reference_density, dtype=dtype),
                            np.asarray(pressure_coefficient, dtype=dtype), fluid, eos=eos)
    return dict(numerator=numerator, denominator=denominator, neighbor_count=count,
                updated=updated, density=result, pressure=pressure)
