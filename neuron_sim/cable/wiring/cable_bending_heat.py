"""Viscous hinges of the committed cable chains: hinge loads added to the nodal loads of the coming step and
their heat, one step of ``cable_node_temperature``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal


def run(sim, device, temperature, damping, heat_capacity):
    """Hinge ``damping`` and segment ``heat_capacity`` (J/K) are shared by all cables; mechanically fixed
    nodes have zero velocity. ``temperature`` is on the bound frame's slots; the hinges act on the committed
    pose. Returns the new temperature (bound frame) and the hinge load, power and heat per node (committed
    grid)."""
    solver = sim.solver('cable')
    bound = solver.bound_ids()
    committed = solver.committed('node_id')['node_id']
    current = solver.remap(temperature, bound, committed, np.zeros_like(temperature))
    dt = _thermal.timestep(sim)
    out, snapshot = _thermal.advance(sim, current, lambda group, snapshot, nodes: ops.run(
        'cable_bending_heat', group.nodes(snapshot['position']), group.nodes(snapshot['velocity']), group.edges,
        damping, heat_capacity, nodes, dt, group.nodes(snapshot['fixed']), device=device),
        nodes=('node_force', 'power', 'node_heat'))
    if 'node_force' in out:
        solver.load(snapshot['node_id'], force=out['node_force'])
    out['temperature'] = solver.remap(out['temperature'], snapshot['node_id'], bound, np.array(temperature, copy=True))
    return out
