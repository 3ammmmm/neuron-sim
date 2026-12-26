"""Anisotropic linear fluid drag on the committed cable chains, added to the nodal loads of the coming step."""

import numpy as np

from neuron_sim import ops


def run(sim, device, flow, axial_drag, transverse_drag):
    """Drag of every live chain of the committed snapshot in a uniform ``flow`` (3,) with scalar axial
    and transverse coefficients. Returns the nodal force on the cable grid and the dissipated power per
    segment."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    force = np.zeros_like(position)
    power = np.zeros(position.shape[:-1], position.dtype)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        result = ops.run('cable_drag', group.nodes(position), group.nodes(snapshot['velocity']), group.edges, flow,
                         axial_drag, transverse_drag, device=device)
        group.place(force, result.node_force)
        group.place(power, result.dissipation_power, segment=True)
    solver.load(snapshot['node_id'], force=force)
    return {'node_force': force, 'dissipation_power': power}
