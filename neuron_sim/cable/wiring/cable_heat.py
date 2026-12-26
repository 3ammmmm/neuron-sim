"""Axial heat conduction, surface exchange and heat sources along the committed cable chains: one step of
``cable_node_temperature``."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal


def run(sim, device, temperature, area, conductivity, heat_capacity, transfer, ambient, edge_source):
    """Section ``area``, ``conductivity``, ``heat_capacity`` and ``edge_source`` per volume, surface
    ``transfer`` coefficient and ``ambient`` temperature are scalars shared by all cables; returns the new
    temperature, the lumped node capacity and the stored energy change per segment on the cable grid."""
    dt = _thermal.timestep(sim)
    out, _ = _thermal.advance(sim, temperature, lambda group, snapshot, nodes: ops.run(
        'cable_heat', group.nodes(snapshot['position']), group.edges, nodes, area, conductivity, heat_capacity, dt,
        transfer=transfer, ambient=ambient, edge_source=edge_source, device=device),
        nodes=('node_capacity',), segments=('edge_heat',))
    return out
