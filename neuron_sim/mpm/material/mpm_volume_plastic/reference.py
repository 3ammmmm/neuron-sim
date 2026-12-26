"""Perfect plasticity of the volume ratio only, with no deviatoric response."""

from typing import NamedTuple

import numpy as np


class VolumePlasticResult(NamedTuple):
    trial: np.ndarray
    elastic: np.ndarray
    plastic: np.ndarray
    pressure: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def mpm_volume_plastic(volume_ratio, plastic_ratio, reference_volume, bulk_modulus,
                       compression_limit, expansion_limit, node_index, weight_gradient,
                       particle_valid, neighbor_valid, nnode) -> VolumePlasticResult:
    """Project J / Jp_old onto [compression_limit, expansion_limit] to get Je.

    J is this step's total det(F), not an increment. J = Je Jp; only yielding
    changes Jp. Cauchy stress is -p I with p = K (1 - Je) in Pa. Each slot
    applies V0 J p grad_x N in N, with V0 in m³ and spatial gradients in 1/m.

    J, Jp_old and particle_valid have shape (env, particle). V0, K and the
    limits broadcast to that shape. Indices and neighbor masks append a slot
    axis; gradients and slot forces append xyz as well. Grid force has shape
    (env, nnode, 3). Real outputs use J's precision. Disabled or invalid
    particles retain Jp_old and emit zeros elsewhere. Missing neighbors do
    not suppress projection. Only active nonzero gradients need valid nodes.
    """
    dtype = volume_ratio.dtype

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), volume_ratio.shape)

    history = field(plastic_ratio)
    initial = field(reference_volume)
    bulk = field(bulk_modulus)
    lower = field(compression_limit)
    upper = field(expansion_limit)
    valid = (particle_valid & np.isfinite(volume_ratio) & (volume_ratio > 0)
             & np.isfinite(history) & (history > 0) & np.isfinite(initial) & (initial > 0)
             & np.isfinite(bulk) & (bulk >= 0) & (lower > 0) & (lower <= 1)
             & np.isfinite(upper) & (upper >= 1))
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        trial = np.zeros_like(volume_ratio)
        np.divide(volume_ratio, history, out=trial, where=valid)
        elastic = np.clip(trial, lower, upper)
        plastic = history.copy()
        np.divide(volume_ratio, elastic, out=plastic, where=valid & (trial != elastic))
        pressure = bulk * (1 - elastic)
        volume = initial * volume_ratio
        scale = volume * pressure
    valid &= (np.isfinite(trial) & (trial > 0) & np.isfinite(plastic) & (plastic > 0)
              & np.isfinite(volume) & (volume > 0) & np.isfinite(scale))
    trial[~valid] = elastic[~valid] = pressure[~valid] = 0
    plastic[~valid] = history[~valid]

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros(weight_gradient.shape, dtype=dtype)
    force[active] = scale[env, particle, None] * weight_gradient[active]
    grid = np.zeros((len(valid), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), force[active])
    return VolumePlasticResult(trial, elastic, plastic, pressure, force, grid, valid)
