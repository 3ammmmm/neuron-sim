"""Axial damping on individual directed cable edges."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class AxialDamping(NamedTuple):
    force_start: np.ndarray
    force_end: np.ndarray
    extension_rate: np.ndarray
    edge_valid: np.ndarray


def run(start, end, velocity_start, velocity_end, damping, valid) -> AxialDamping:
    """Return endpoint forces and signed length rates without node accumulation.

    Positions and velocities have shape (nenv, ..., 3). Damping and the
    boolean mask broadcast to the leading axes. Disabled or coincident pairs
    have zero rate and force. Zero damping leaves the rate unchanged.
    """
    vectors = (end, velocity_start, velocity_end)
    if start.ndim < 2 or start.shape[-1] != 3 or any(vector.shape != start.shape for vector in vectors):
        raise ValueError('expected matching position and velocity shapes (nenv, ..., 3)')
    if start.dtype not in (np.float32, np.float64) or any(vector.dtype != start.dtype for vector in vectors):
        raise ValueError('expected matching float32 or float64 positions and velocities')
    shape = start.shape[:-1]
    damping = np.broadcast_to(np.asarray(damping, dtype=start.dtype), shape)
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')
    if not np.all(np.isfinite(damping) & (damping >= 0)):
        raise ValueError('damping must be finite and nonnegative')

    delta = np.subtract(end, start, out=np.zeros_like(start), where=valid[..., None])
    length, tangent = _normalize(delta)
    edge_valid = valid & (length > 0)
    relative = np.subtract(velocity_end, velocity_start, out=np.zeros_like(start), where=edge_valid[..., None])
    extension_rate = np.sum(relative * tangent, axis=-1)
    force_start = (damping * extension_rate)[..., None] * tangent
    return AxialDamping(force_start, -force_start, extension_rate, edge_valid)
