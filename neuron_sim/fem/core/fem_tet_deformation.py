"""Batched linear tetrahedron kinematics, independent of the rigid-body plan."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_tet_deformation",
    summary="Deformation gradient, reference volume and volume ratio of linear tetrahedra.",
    reference=("run",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def _edges(nodes, tets):
    vertices = nodes[..., tets, :]
    return (vertices[..., 1:, :] - vertices[..., :1, :]).swapaxes(-1, -2)


def run(reference: np.ndarray, tets: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return F (env, tet, 3, 3), reference volume (tet,), and signed det(F) (env, tet).

    For each index row (a, b, c, d), Dm and Ds have columns b-a, c-a, d-a
    in reference (node, 3) and current (env, node, 3) coordinates respectively.
    F maps reference column vectors to current ones: F @ Dm = Ds.
    """
    if reference.ndim != 2 or reference.shape[1] != 3 or current.ndim != 3 or current.shape[1:] != reference.shape:
        raise ValueError("expected reference (node, 3) and current (env, node, 3)")
    if reference.dtype not in (np.float32, np.float64) or current.dtype != reference.dtype:
        raise TypeError("coordinates must share a float32 or float64 dtype")
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in "iu":
        raise ValueError("expected integer tetrahedron indices (tet, 4)")
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError("tetrahedron node index out of bounds")

    dm = _edges(reference, tets)
    first, second, third = np.moveaxis(dm, -1, 0)
    adjugate = np.stack((np.cross(second, third), np.cross(third, first), np.cross(first, second)), axis=1)
    det_dm = np.sum(first * adjugate[:, 0], axis=-1)
    volume = np.abs(det_dm) / 6
    if np.any(volume == 0) or not np.all(np.isfinite(volume)):
        raise ValueError("zero or non-finite reference volume")

    ds = _edges(current, tets)
    gradient = ds @ (adjugate / det_dm[:, None, None])
    det_ds = np.sum(ds[..., 0] * np.cross(ds[..., 1], ds[..., 2]), axis=-1)
    return gradient, volume, det_ds / det_dm
