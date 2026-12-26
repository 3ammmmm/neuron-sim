"""Hydrostatic buoyancy on the committed cable chains, added to the nodal loads of the coming step."""

import numpy as np

from neuron_sim import ops


def run(sim, device, water_level, gravity, density, area):
    """Buoyancy of every live chain of the committed snapshot; ``water_level``, ``gravity`` (3,),
    ``density`` and the section ``area`` are scalars shared by all cables. Returns the nodal force and
    the displaced volume per segment on the cable grid."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    force = np.zeros_like(position)
    volume = np.zeros(position.shape[:-1], position.dtype)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        result = ops.run('cable_buoyancy', group.nodes(position), group.edges, water_level, gravity, density, area,
                         group.nodes(snapshot['fixed']), device=device)
        group.place(force, result.node_force)
        group.place(volume, result.displaced_volume, segment=True)
    solver.load(snapshot['node_id'], force=force)
    return {'node_force': force, 'displaced_volume': volume}
