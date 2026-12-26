# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Mesh-local ray parameters, with arbitrary leading axes and +inf for misses."""

import numpy as np

from neuron_sim.primitives.ray_mesh.static import _mesh_triangles
from neuron_sim.primitives.vector_math import reference as _math


def ray_triangle(v0, v1, v2, pnt, vec, basis):
    """Intersect broadcastable (...,3) vertices/rays; basis has shape (...,3,2).

    Both windings and triangle boundaries are included. The result is the
    nonnegative parameter in pnt + t * vec (distance only for a unit vec).
    Singular projections, parallel rays and degenerate triangles miss.
    """
    dtype = np.result_type(pnt, vec)
    v0, v1, v2 = (np.asarray(vertex, dtype=dtype) for vertex in (v0, v1, v2))
    planar0 = np.einsum('...i,...ij->...j', v0 - pnt, basis)
    planar1 = np.einsum('...i,...ij->...j', v1 - pnt, basis)
    planar2 = np.einsum('...i,...ij->...j', v2 - pnt, basis)
    column0, column1 = planar0 - planar2, planar1 - planar2
    rhs = -planar2
    det = column0[..., 0] * column1[..., 1] - column1[..., 0] * column0[..., 1]
    t0 = _math.safe_div(column1[..., 1] * rhs[..., 0] - column1[..., 0] * rhs[..., 1], det)
    t1 = _math.safe_div(-column0[..., 1] * rhs[..., 0] + column0[..., 0] * rhs[..., 1], det)
    normal = np.cross(v0 - v2, v1 - v2)
    denom = np.sum(vec * normal, axis=-1)
    dist = _math.safe_div(np.sum((v2 - pnt) * normal, axis=-1), denom)
    valid = (np.abs(det) >= 1e-15) & (np.abs(denom) >= 1e-15)
    valid &= (t0 >= 0) & (t1 >= 0) & (t0 + t1 <= 1) & (dist >= 0)
    return np.where(valid, dist, np.asarray(np.inf, dtype=dtype))


def ray_mesh(m, mesh_id, pnt, vec):
    """Nearest raw-face hit in mesh-local coordinates; rays have shape (...,3).

    No geom pose mapping, convex hull or bounding-box approximation is used.
    The triangle axis is appended after all broadcast ray/environment axes.
    An empty mesh or a ray with no forward intersection returns +inf.
    """
    pnt, vec = np.broadcast_arrays(pnt, vec)
    vert = _mesh_triangles(m, mesh_id).astype(np.result_type(pnt, vec), copy=False)
    basis = np.stack(_math.orthogonals(_math.normalize(vec)), axis=-1)
    dist = ray_triangle(vert[:, 0], vert[:, 1], vert[:, 2], pnt[..., None, :],
                        vec[..., None, :], basis[..., None, :, :])
    return np.min(dist, axis=-1, initial=np.inf)
