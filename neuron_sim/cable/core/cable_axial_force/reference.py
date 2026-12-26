"""Axial spring forces on individual directed cable edges."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class AxialForce(NamedTuple):
    force_start: np.ndarray
    force_end: np.ndarray
    extension: np.ndarray
    edge_valid: np.ndarray


def run(start: np.ndarray, end: np.ndarray, rest_length, stiffness, valid) -> AxialForce:
    """Return the negative energy gradient at each endpoint, without node accumulation.

    Endpoints have shape (nenv, ..., 3). Parameters and the boolean mask
    broadcast to the leading axes. Masked edges have zero extension and force.
    A coincident pair retains extension -rest_length but has no valid tangent
    and therefore no force. Zero stiffness does not invalidate geometry.
    """
    if start.ndim < 2 or start.shape[-1] != 3 or start.shape != end.shape:
        raise ValueError('expected matching endpoint shapes (nenv, ..., 3)')
    if start.dtype not in (np.float32, np.float64) or end.dtype != start.dtype:
        raise ValueError('expected matching float32 or float64 endpoints')
    shape = start.shape[:-1]
    rest_length = np.broadcast_to(np.asarray(rest_length, dtype=start.dtype), shape)
    stiffness = np.broadcast_to(np.asarray(stiffness, dtype=start.dtype), shape)
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')
    if not np.all(np.isfinite(rest_length) & (rest_length > 0)):
        raise ValueError('rest_length must be finite and positive')
    if not np.all(np.isfinite(stiffness) & (stiffness >= 0)):
        raise ValueError('stiffness must be finite and nonnegative')

    delta = np.subtract(end, start, out=np.zeros_like(start), where=valid[..., None])
    length, tangent = _normalize(delta)
    edge_valid = valid & (length > 0)
    extension = np.where(valid, length - rest_length, 0)
    magnitude = np.multiply(stiffness, extension, out=np.zeros_like(length), where=edge_valid)
    force_start = magnitude[..., None] * tangent
    return AxialForce(force_start, -force_start, extension, edge_valid)
