"""Accumulate directed cable endpoint loads in node order."""

from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_nodal_force",
    summary="Sum of directed cable endpoint loads per node, with the count of contributing endpoints.",
    reference=("NodalForce", "run"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


class NodalForce(NamedTuple):
    node_force: np.ndarray
    contribution_count: np.ndarray


def run(edges: np.ndarray, force_start: np.ndarray, force_end: np.ndarray, edge_valid, nnode: int) -> NodalForce:
    """Sum (nenv, nedge, 3) loads using static (nedge, 2) start/end IDs.

    Each valid endpoint counts even for zero load or a fixed node. The mask
    broadcasts to (nenv, nedge). Motion constraints are applied elsewhere.
    """
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if nnode < 0 or np.any(edges < 0) or np.any(edges >= nnode):
        raise ValueError('node index out of range')
    if force_start.shape[1:] != (len(edges), 3) or force_end.shape != force_start.shape:
        raise ValueError('expected matching endpoint forces of shape (nenv, nedge, 3)')
    if force_start.dtype not in (np.float32, np.float64) or force_end.dtype != force_start.dtype:
        raise ValueError('expected matching float32 or float64 forces')
    edge_valid = np.broadcast_to(edge_valid, force_start.shape[:2])
    if edge_valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')

    shape = (force_start.shape[0], nnode)
    node_force = np.zeros((*shape, 3), dtype=force_start.dtype)
    contribution_count = np.zeros(shape, dtype=np.int32)
    for edge, (start, end) in enumerate(edges):
        valid = edge_valid[:, edge]
        for node, forces in ((start, force_start), (end, force_end)):
            total = node_force[:, node]
            np.add(total, forces[:, edge], out=total, where=valid[:, None])
            contribution_count[:, node] += valid
    return NodalForce(node_force, contribution_count)
