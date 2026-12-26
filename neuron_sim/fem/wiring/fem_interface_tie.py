"""Binds ties between paired surface points of the FEM mesh and adds both sides' forces to the external load.

The normal of each tie point is the current normal of its side-A triangle, cross(x1 - x0, x2 - x0) of that
triangle's nodes in each environment, so the normal and tangent parts follow the mesh as it moves. Rows that
are inactive or have zero area (padding, possibly degenerate) take a placeholder axis; they carry no force.

An environment where a live tie has no usable normal (a NaN or an Inf in its positions or velocities, or a side-A
triangle collapsed to a zero or overflowing cross product) passes through the term: it keeps its external force
and the other environments step on (neuron_sim/fem/wiring/_rows.py).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


def _normals(position, nodes_a, area, active):
    """(normal (env, pair, 3), live (env, pair)): side-A triangle normals of the live ties, [0, 0, 1] elsewhere."""
    nodes = np.asarray(nodes_a)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or nodes.dtype.kind not in 'iu':
        raise ValueError('fem_interface_tie: expected integer triangle indices nodes_a (pair, 3)')
    position = np.asarray(position)
    shape = (len(position), len(nodes))
    live = np.broadcast_to(active, shape) & (np.broadcast_to(area, shape) != 0)
    # Only rows live in some environment are read; padded ids elsewhere (out of range or -1) gather node 0. An
    # out-of-range id on a live row is left to the operator, which refuses it by name.
    used = live.any(axis=0)[:, None] & (nodes >= 0) & (nodes < position.shape[1])
    corners = position[:, np.where(used, nodes, 0)]
    with np.errstate(invalid='ignore', over='ignore'):
        normal = np.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0])
    normal = np.where(live[..., None], normal, np.array([0, 0, 1], position.dtype))
    return normal, live


def _unusable(arguments):
    """(env,) bool: the rows where a live tie has a non-finite or zero normal."""
    normal, live = _normals(arguments['position'], arguments['nodes_a'], arguments['area'], arguments['active'])
    usable = np.isfinite(normal).all(axis=-1) & (normal != 0).any(axis=-1)
    return (live & ~usable).any(axis=1)


@_rows.held('position', 'velocity', writes=('external_force',), rows=_unusable)
def run(external_force, position, velocity, nodes_a, weights_a, nodes_b, weights_b, area,
        normal_stiffness, tangent_stiffness, normal_damping, tangent_damping, active, device):
    normal, _ = _normals(position, nodes_a, area, active)
    tie = ops.run('fem_interface_tie', position, velocity, nodes_a, weights_a, position, velocity, nodes_b,
                  weights_b, normal, area, normal_stiffness, tangent_stiffness, normal_damping, tangent_damping,
                  active=active, device=device)
    return {'external_force': external_force + tie.side_a.node_force + tie.side_b.node_force}
