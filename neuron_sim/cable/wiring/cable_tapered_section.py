"""Mass, stiffness and loads of linearly tapered circular sections on the committed cable chains."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring.cable_mass_load import reference_pose


def run(sim, device, radius, density, young, edge_load, endpoint_load, acceleration):
    """Sections with start and end ``radius``, ``density`` and ``young`` (scalars or pairs): the lumped
    node mass replaces the inverse mass of its node, the axial stiffness of the tapered section replaces the
    ``stiffness`` control of its segment and the consistent nodal force of ``edge_load`` (3,),
    ``endpoint_load`` (2, 3) and the uniform ``acceleration`` (3,) is added to the nodal loads. Returns the
    three on the cable grid (a segment on its lower slot)."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    position = snapshot['position']
    reference = reference_pose(solver, snapshot)
    force = np.zeros_like(position)
    mass = np.zeros(position.shape[:-1], position.dtype)
    stiffness = np.zeros(position.shape[:-1], position.dtype)
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        result = ops.run('cable_tapered_section', group.nodes(reference), group.nodes(position), group.edges,
                         radius, density, young, edge_load, endpoint_load, acceleration, device=device)
        group.place(force, result.node_force)
        group.place(mass, result.node_mass)
        group.place(stiffness, result.stiffness, segment=True)
    solver.load(snapshot['node_id'], force=force, mass=mass, stiffness=stiffness)
    return {'node_force': force, 'node_mass': mass, 'stiffness': stiffness}
