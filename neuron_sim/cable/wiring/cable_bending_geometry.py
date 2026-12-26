"""Discrete bending geometry of the committed cable chains."""

import numpy as np

from neuron_sim import ops


def run(sim, device):
    """Edge length, tangent and validity per segment, turning angle, bend axis and its validity per node,
    on the cable grid of the committed snapshot; slots outside the live chains are zero."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    nodes, dtype = position.shape[:-1], position.dtype
    out = {'edge_length': np.zeros(nodes, dtype), 'edge_valid': np.zeros(nodes, bool),
           'tangent': np.zeros_like(position), 'angle': np.zeros(nodes, dtype),
           'direction': np.zeros_like(position), 'direction_valid': np.zeros(nodes, bool)}
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        result = ops.run('cable_bending_geometry', group.nodes(position), group.edges, device=device)
        for name, value in result._asdict().items():
            group.place(out[name], value, segment=name in ('edge_length', 'edge_valid', 'tangent'))
    return out
