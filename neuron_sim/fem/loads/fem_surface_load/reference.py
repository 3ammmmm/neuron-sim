"""Current-area loads on declared triangular faces of a tetrahedral mesh."""

from typing import NamedTuple

import numpy as np


class FemSurfaceLoad(NamedTuple):
    area_vector: np.ndarray
    external_force: np.ndarray
    total_force: np.ndarray
    total_moment: np.ndarray


def _boundary(tets, faces):
    opposite = {}
    for tet in tets.tolist():
        if len(set(tet)) != 4:
            raise ValueError('tetrahedron requires four distinct nodes')
        nodes = tuple(sorted(tet))
        for corner, node in enumerate(nodes):
            face = nodes[:corner] + nodes[corner + 1:]
            opposite[face] = None if face in opposite else node

    boundary = {}
    for index, row in enumerate(faces.tolist()):
        face = tuple(sorted(row))
        if face not in opposite:
            raise ValueError('declared face is not a tetrahedron face')
        if opposite[face] is not None:
            if face in boundary:
                raise ValueError('duplicate boundary face')
            boundary[face] = index, opposite[face]
    return np.asarray(list(boundary.values()), dtype=np.intp).reshape(-1, 2).T


def fem_surface_load(tets, faces, position, pressure, traction) -> FemSurfaceLoad:
    """Integrate constant face densities on position (env, node, 3).

    Declare each loaded exterior face once by three unordered node IDs.
    Pressure (env, face) is positive inward; traction (env, face, 3) stays
    in world axes. Both broadcast. Shared and zero-area faces contribute
    zero. A coplanar opposite vertex gives no outward side for pressure.
    Return outward area vectors in declaration order, nodal loads including
    fixed nodes, and per-environment force and moment about the world origin.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    nenv, nnode = position.shape[:2]
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if np.any(indices < 0) or np.any(indices >= nnode):
            raise IndexError('node index out of bounds')
    shape = (nenv, len(faces))
    pressure = np.broadcast_to(np.asarray(pressure, dtype=dtype), shape)
    traction = np.broadcast_to(np.asarray(traction, dtype=dtype), (*shape, 3))

    selected, opposite = _boundary(tets, faces)
    nodes = faces[selected]
    first, second, third = position[:, nodes].transpose(2, 0, 1, 3)
    normal = np.cross(second - first, third - first) / 2
    side = np.sum(normal * (first - position[:, opposite]), axis=-1, keepdims=True)
    area_vector = np.zeros((*shape, 3), dtype=dtype)
    area_vector[:, selected] = normal * np.sign(side)
    area = np.linalg.norm(normal, axis=-1, keepdims=True)
    force = area * traction[:, selected] - pressure[:, selected, None] * area_vector[:, selected]

    external_force = np.zeros_like(position)
    env = np.arange(nenv)[:, None, None]
    np.add.at(external_force, (env, nodes), force[:, :, None, :] / 3)
    moment = np.cross(position, external_force).sum(axis=1)
    return FemSurfaceLoad(area_vector, external_force, external_force.sum(axis=1), moment)
