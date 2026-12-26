"""Discrete bending geometry of independent directed polylines."""

from typing import NamedTuple

import numpy as np


class CableGeometry(NamedTuple):
    edge_length: np.ndarray
    edge_valid: np.ndarray
    tangent: np.ndarray
    angle: np.ndarray
    direction: np.ndarray
    direction_valid: np.ndarray


def _normalize(vector):
    length = np.hypot.reduce(vector, axis=-1)
    unit = np.divide(vector, length[..., None], out=np.zeros_like(vector), where=length[..., None] > 0)
    return length, unit


def run(position: np.ndarray, edges: np.ndarray) -> CableGeometry:
    """Map (nenv, nnode, 3) positions and static (nedge, 2) start/end IDs to geometry.

    Length, validity and tangent follow edge order; remaining fields follow node
    order, all with environments first. Zero-length edges have zero tangents.
    Endpoints and nodes touching a missing or invalid edge have zero angle.
    The direction is the unit incoming × outgoing axis, zero when undefined.
    Sines within four machine epsilons of zero count as collinear (0 or π radians).
    """
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 positions of shape (nenv, nnode, 3)')
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    start, end = edges.T
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')
    if np.unique(start).size != start.size or np.unique(end).size != end.size:
        raise ValueError('a cable node can have at most one incoming and one outgoing edge')

    length, tangent = _normalize(position[:, end] - position[:, start])
    incoming = np.zeros_like(position)
    outgoing = np.zeros_like(position)
    incoming[:, end] = tangent
    outgoing[:, start] = tangent
    cosine = np.sum(incoming * outgoing, axis=-1)
    sine, direction = _normalize(np.cross(incoming, outgoing))
    valid = sine > 4 * np.finfo(position.dtype).eps
    direction[~valid] = 0
    angle = np.arctan2(np.where(valid, sine, 0), cosine)
    return CableGeometry(length, length > 0, tangent, angle, direction, valid)
