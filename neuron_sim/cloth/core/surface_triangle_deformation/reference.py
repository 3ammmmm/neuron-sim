"""Tangential deformation of independent, ordered triangle faces."""

from typing import NamedTuple

import numpy as np


class TriangleDeformation(NamedTuple):
    gradient: np.ndarray
    reference_area: np.ndarray
    current_area: np.ndarray
    valid: np.ndarray


def _edges(vertices):
    origin, first, second = np.moveaxis(vertices, -2, 0)
    edge01, edge02 = first - origin, second - origin
    double_area = np.hypot.reduce(np.cross(edge01, edge02), axis=-1)
    return edge01, edge02, double_area


def surface_triangle_deformation(reference: np.ndarray, current: np.ndarray) -> TriangleDeformation:
    """Map orthonormal reference coordinates to current world space.

    Rows are vertices 0, 1, 2 in xyz. Static reference (..., 3, 3) may
    omit leading axes of current (nenv, ..., 3, 3); a single (3, 3) pair
    also works. Outputs follow current's leading axes, with (3, 2) appended
    for the gradient. Both inputs use the same float32 or float64 dtype.

    Axis one follows edge 01; axis two points toward vertex 2 perpendicular
    to 01 in the reference plane. A zero edge or reference angle sine at
    most machine epsilon gives valid=False and zero gradient. Areas are
    unsigned and independent of validity; current collapse is a valid map.
    """
    if reference.shape[-2:] != (3, 3) or current.shape[-2:] != (3, 3):
        raise ValueError('expected triangle vertices with shape (..., 3, 3)')
    if reference.dtype != current.dtype or current.dtype not in (np.float32, np.float64):
        raise TypeError('expected matching float32 or float64 vertices')

    edge01, edge02, ref_area2 = _edges(reference)
    moved01, moved02, area2 = _edges(current)
    length = np.hypot.reduce(edge01, axis=-1)
    valid = ref_area2 > np.finfo(reference.dtype).eps * length * np.hypot.reduce(edge02, axis=-1)
    safe_length = np.where(valid, length, 1)
    axis = np.where(valid[..., None], edge01, 0) / safe_length[..., None]
    projection = np.sum(axis * edge02, axis=-1)
    height = np.where(valid, ref_area2 / safe_length, 1)

    first = moved01 / safe_length[..., None]
    second = (moved02 - first * projection[..., None]) / height[..., None]
    gradient = np.stack((first, second), axis=-1)
    return TriangleDeformation(
        np.where(valid[..., None, None], gradient, 0),
        np.broadcast_to(ref_area2 * 0.5, area2.shape),
        area2 * 0.5,
        np.broadcast_to(valid, area2.shape),
    )
