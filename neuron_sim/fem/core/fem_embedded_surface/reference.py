"""Material point interpolation and its transpose on a tetrahedral mesh."""

from typing import NamedTuple

import numpy as np


class FemEmbeddedSurface(NamedTuple):
    owner: np.ndarray
    valid: np.ndarray
    weights: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    external_force: np.ndarray


def _bind(reference, tets, points, candidates):
    sample, slot = np.nonzero((candidates >= 0) & (candidates < len(tets)))
    element = candidates[sample, slot].astype(np.intp)
    vertices = reference[tets[element]]
    finite = np.isfinite(vertices).all(axis=(1, 2)) & np.isfinite(points[sample]).all(axis=1)
    sample, element, vertices = sample[finite], element[finite], vertices[finite]
    origin = vertices[:, 0]
    first, second, third = (vertices[:, 1:] - origin[:, None]).transpose(1, 0, 2)
    normals = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    determinant = np.sum(first * normals[:, 0], axis=1)
    tol = 8 * np.finfo(reference.dtype).eps
    scale = np.max(np.abs(vertices[:, 1:] - origin[:, None]), axis=2).prod(axis=1)
    regular = np.abs(determinant) > tol * scale
    sample, element = sample[regular], element[regular]
    offset = points[sample] - origin[regular]
    tail = np.sum(normals[regular] * offset[:, None], axis=2) / determinant[regular, None]
    local = np.column_stack((1 - tail.sum(axis=1), tail))
    inside = ((local >= -tol) & (local <= 1 + tol)).all(axis=1)
    sample, element, local = sample[inside], element[inside], local[inside]

    owner = np.full(len(points), len(tets), dtype=np.intp)
    np.minimum.at(owner, sample, element)
    selected = element == owner[sample]
    weights = np.zeros((len(points), 4), dtype=reference.dtype)
    chosen = np.clip(local[selected], 0, 1)
    weights[sample[selected]] = chosen / chosen.sum(axis=1, keepdims=True)
    owner[owner == len(tets)] = -1
    return owner, weights


def fem_embedded_surface(reference, tets, points, candidates, position, velocity, surface_force) -> FemEmbeddedSurface:
    """Bind reference points (point, 3) to the lowest containing candidate tet ID.

    Candidates are integer (point, slot) or (point,) for one slot. Ignore
    out-of-range IDs, degenerate cells and non-finite reference geometry.
    An unbound point has owner -1, zero weights and state, and no load.
    Weights follow tets (tet, 4) local order, independent of environment.
    Map nodal states (env, node, 3) to points and point forces (env, point, 3)
    to external_force in the same layout as the nodal states.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('expected reference (node, 3) and points (point, 3)')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if candidates.ndim == 1:
        candidates = candidates[:, None]
    if candidates.ndim != 2 or len(candidates) != len(points) or candidates.dtype.kind not in 'iu':
        raise ValueError('expected integer candidates per point')
    if position.ndim != 3 or position.shape[1:] != reference.shape or velocity.shape != position.shape:
        raise ValueError('expected matching nodal states (env, node, 3)')
    if surface_force.shape != (len(position), *points.shape):
        raise ValueError('expected surface force (env, point, 3)')
    if reference.dtype not in (np.float32, np.float64) or any(
        array.dtype != reference.dtype for array in (points, position, velocity, surface_force)
    ):
        raise TypeError('coordinates, velocities and forces must share a float32 or float64 dtype')

    owner, weights = _bind(reference, tets, points, candidates)
    valid = owner >= 0
    nodes = tets[owner[valid]]
    factors = weights[None, valid, :, None]
    point_position = np.zeros_like(surface_force)
    point_velocity = np.zeros_like(surface_force)
    point_position[:, valid] = (factors * position[:, nodes]).sum(axis=2)
    point_velocity[:, valid] = (factors * velocity[:, nodes]).sum(axis=2)
    external_force = np.zeros_like(position)
    env = np.arange(len(position))[:, None, None]
    np.add.at(external_force, (env, nodes), factors * surface_force[:, valid, None, :])
    return FemEmbeddedSurface(owner, valid, weights, point_position, point_velocity, external_force)
