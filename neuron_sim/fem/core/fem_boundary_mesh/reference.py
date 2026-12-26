"""Reference-oriented tetrahedral boundary and its current geometry."""

from typing import NamedTuple

import numpy as np


class FemBoundaryMesh(NamedTuple):
    faces: np.ndarray
    owner: np.ndarray
    opposite: np.ndarray
    surface_nodes: np.ndarray
    node_to_surface: np.ndarray
    degenerate_tets: np.ndarray
    nonmanifold_faces: np.ndarray
    triangles: np.ndarray
    area: np.ndarray
    normal: np.ndarray
    degenerate_faces: np.ndarray


def fem_boundary_mesh(reference, tets, current) -> FemBoundaryMesh:
    """Extract faces from (node, 3), (tet, 4) and (env, node, 3) inputs.

    Zero-volume reference tets are flagged and excluded before counting.
    Faces with more than two owners are reported as sorted node triples.
    Each singleton has global node IDs, an original tet row and a global
    opposite node. surface_nodes maps compact IDs to global IDs; the inverse
    is -1 off the surface. Only the last four outputs have an environment
    axis. Normals follow reference winding even after inversion; collapsed
    triangles have zero normals and a true degenerate_faces entry.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or current.ndim != 3 or current.shape[1:] != reference.shape:
        raise ValueError('expected reference (node, 3) and current (env, node, 3)')
    if reference.dtype not in (np.float32, np.float64) or current.dtype != reference.dtype:
        raise TypeError('coordinates must share a float32 or float64 dtype')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    if not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError('expected finite coordinates')

    ordered = np.sort(tets, axis=1)
    vertices = reference[ordered]
    first, second, third = (vertices[:, 1:] - vertices[:, :1]).transpose(1, 0, 2)
    volume6 = np.sum(first * np.cross(second, third), axis=-1)
    degenerate_tets = (volume6 == 0) | np.any(ordered[:, 1:] == ordered[:, :-1], axis=1)
    valid = np.flatnonzero(~degenerate_tets)
    nodes = ordered[valid]
    corners = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    keys = nodes[:, corners].reshape(-1, 3)
    unique, slots, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    faces = unique[counts == 1]
    slots = slots[counts == 1]
    owner = valid[slots // 4]
    opposite = nodes.ravel()[slots]

    start, middle, end = reference[faces].transpose(1, 0, 2)
    inward = np.sum(np.cross(middle - start, end - start) * (reference[opposite] - start), axis=-1) > 0
    faces[inward] = faces[inward, ::-1]
    surface_nodes = np.unique(faces)
    node_to_surface = np.full(len(reference), -1, dtype=np.intp)
    node_to_surface[surface_nodes] = np.arange(len(surface_nodes))

    triangles = current[:, faces]
    start, middle, end = triangles.transpose(2, 0, 1, 3)
    vector = np.cross(middle - start, end - start)
    twice_area = np.linalg.norm(vector, axis=-1)
    collapsed = twice_area == 0
    normal = np.divide(vector, twice_area[..., None], out=np.zeros_like(vector), where=~collapsed[..., None])
    return FemBoundaryMesh(
        faces, owner, opposite, surface_nodes, node_to_surface, degenerate_tets, unique[counts > 2],
        triangles, twice_area / 2, normal, collapsed,
    )
