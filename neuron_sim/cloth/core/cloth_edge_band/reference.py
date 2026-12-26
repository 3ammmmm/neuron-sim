"""Boundary loops and axial trim loads on a triangulated cloth."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class ClothEdgeBand(NamedTuple):
    edges: np.ndarray
    loop_id: np.ndarray
    rest_length: np.ndarray
    length: np.ndarray
    extension: np.ndarray
    extension_rate: np.ndarray
    edge_valid: np.ndarray
    tension: np.ndarray
    edge_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray


def boundary_loops(triangles, node_count):
    """Return sorted undirected boundary pairs and loop IDs ordered by least node."""
    triangles = np.asarray(triangles)
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu':
        raise ValueError('expected integer triangles (face, 3)')
    if np.any(triangles < 0) or np.any(triangles >= node_count):
        raise IndexError('cloth node index out of bounds')
    faces = np.sort(triangles, axis=1)
    if np.any(faces[:, 1:] == faces[:, :-1]) or len(np.unique(faces, axis=0)) != len(faces):
        raise ValueError('repeated triangle or vertex')
    pairs = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [0, 2]]))
    edges, counts = np.unique(pairs, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('non-manifold edge with more than two incident faces')
    edges = edges[counts == 1]
    adjacent = {}
    for start, end in edges:
        adjacent.setdefault(start, []).append(end)
        adjacent.setdefault(end, []).append(start)
    if any(len(neighbors) != 2 for neighbors in adjacent.values()):
        raise ValueError('non-manifold boundary vertex')

    labels = {}
    loop = 0
    for root in adjacent:
        if root in labels:
            continue
        previous, node = None, root
        while node not in labels:
            labels[node] = loop
            first, second = adjacent[node]
            previous, node = node, second if first == previous else first
        loop += 1
    return edges, np.array([labels[node] for node in edges[:, 0]], dtype=np.intp)


def cloth_edge_band(reference, position, velocity, triangles, stiffness, damping=0.0,
                    pretension=0.0, region=True, fixed=False) -> ClothEdgeBand:
    """Apply bilateral springs, dashpots and constant tensile preload.

    Static reference (node, 3) and states (env, node, 3) share precision.
    Region and coefficients broadcast to (env, boundary edge) in boundary_loops
    order. Fixed broadcasts to (env, node). Rest lengths are static. Unselected
    edges retain geometry but do no work. A collapsed edge retains potential
    but has no direction, rate or applied tension. Energy is relative to rest,
    including preload work; dissipation is nonnegative power lost to damping.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node states (env, node, 3)')
    if reference.shape != position.shape[1:]:
        raise ValueError('expected static reference (node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 inputs')
    edges, loop_id = boundary_loops(triangles, len(reference))
    start, end = edges.T
    rest = np.hypot.reduce(reference[end] - reference[start], axis=-1)
    if not np.all(np.isfinite(rest) & (rest > 0)):
        raise ValueError('expected positive finite boundary rest lengths')
    length, tangent = _normalize(position[:, end] - position[:, start])
    region = np.broadcast_to(region, length.shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if region.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean region and fixed masks')

    def coefficient(value):
        field = np.where(region, np.broadcast_to(np.asarray(value, dtype=dtype), length.shape), 0)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative band coefficients')
        return field

    extension = length - rest
    rate = np.sum((velocity[:, end] - velocity[:, start]) * tangent, axis=-1)
    elastic = coefficient(stiffness) * extension
    viscous = coefficient(damping) * rate
    preload = coefficient(pretension)
    valid = length > 0
    tension = np.where(valid, elastic + viscous + preload, 0)
    force = tension[..., None] * tangent
    edge_force = np.stack((force, -force), axis=2)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), edges), edge_force)
    reaction = np.where(fixed[..., None], -node_force, 0)
    energy = (0.5 * elastic + preload) * extension
    return ClothEdgeBand(edges, loop_id, rest, length, extension, rate, valid, tension,
                         edge_force, node_force, reaction, energy, viscous * rate)
