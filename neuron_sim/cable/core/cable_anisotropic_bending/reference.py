"""Two-axis elastic bending of directed cable chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry import reference as geometry


class CableAnisotropicBending(NamedTuple):
    curvature: np.ndarray
    energy: np.ndarray
    force_start: np.ndarray
    force_middle: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    hinge_valid: np.ndarray


def assemble(position, edges, frame, stiffness, rest_curvature=0) -> CableAnisotropicBending:
    """Return integrated curvatures, hinge energies (J) and negative gradients (N).

    Positions (m) are (nenv, nnode, 3); directed edges are static (nedge, 2).
    Supply two orthogonal world directions per hinge, broadcastable to
    (nenv, nnode, 2, 3). For a transverse frame choose the plane normal to
    the tangent bisector. Axes are normalized but held fixed in position
    derivatives: no transport or reprojection. Stiffness (J) and signed rest
    curvature broadcast to (nenv, nnode, 2).

    Project the outgoing minus incoming unit tangent onto each axis, then
    sum k_i (curvature_i - rest_i)^2 / 2. Straight hinges remain active;
    missing/zero edges, unresolved reversals and zero or collinear axes give
    zero response. Only node_force is scattered; other slots index the hinge.
    """
    bend = geometry.run(position, edges)
    shape = position.shape[:2]
    dtype = position.dtype
    frame = np.broadcast_to(np.asarray(frame, dtype=dtype), (*shape, 2, 3))
    stiffness = np.broadcast_to(np.asarray(stiffness, dtype=dtype), (*shape, 2))
    rest = np.broadcast_to(np.asarray(rest_curvature, dtype=dtype), (*shape, 2))
    if not np.all(np.isfinite(stiffness) & (stiffness >= 0)):
        raise ValueError('expected finite nonnegative bending stiffness')
    if not np.isfinite(frame).all() or not np.isfinite(rest).all():
        raise ValueError('expected finite frame and rest curvature')

    start, end = edges.T
    before = np.zeros_like(position)
    after = np.zeros_like(position)
    before[:, end] = after[:, start] = bend.tangent
    _, axes = geometry._normalize(frame)
    sine = np.hypot.reduce(np.cross(axes[..., 0, :], axes[..., 1, :]), axis=-1)
    valid = (sine > 4 * np.finfo(dtype).eps) & (bend.direction_valid | (np.sum(before * after, axis=-1) > 0))
    projection = np.sum(axes * (after - before)[..., None, :], axis=-1)
    curvature = np.where(valid[..., None], projection, 0)
    change = np.where(valid[..., None], curvature - rest, 0)
    moment = stiffness * change
    energy = 0.5 * np.sum(moment * change, axis=-1)
    gradient = np.sum(moment[..., None] * axes, axis=-2)

    def endpoint(hinges):
        local = gradient[:, hinges]
        transverse = local - bend.tangent * np.sum(local * bend.tangent, axis=-1, keepdims=True)
        force = np.zeros_like(position)
        force[:, hinges] = np.divide(-transverse, bend.edge_length[..., None],
                                    out=np.zeros_like(local), where=bend.edge_valid[..., None])
        return force

    force_start = endpoint(end)
    force_end = endpoint(start)
    force_middle = -(force_start + force_end)
    node_force = force_middle.copy()
    node_force[:, start] += force_start[:, end]
    node_force[:, end] += force_end[:, start]
    return CableAnisotropicBending(curvature, energy, force_start, force_middle, force_end, node_force, valid)
