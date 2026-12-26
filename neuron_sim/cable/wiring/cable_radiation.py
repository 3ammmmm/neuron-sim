"""Grey-body radiation exchange of the committed cable chains with surrounding zones: one step of
``cable_node_temperature``."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal


def run(sim, device, temperature, radius, emissivity, radiation_temperature, visibility, heat_capacity):
    """Section ``radius``, ``emissivity``, zone temperatures ``radiation_temperature`` (zone,), visible
    fractions ``visibility`` (zone,) and node ``heat_capacity`` (J/K) are shared by all cables; returns the
    new temperature, the heat received per node and the lateral area per segment on the cable grid."""
    dt = _thermal.timestep(sim)
    out, _ = _thermal.advance(sim, temperature, lambda group, snapshot, nodes: ops.run(
        'cable_radiation', group.nodes(snapshot['position']), group.edges, radius, nodes, emissivity,
        radiation_temperature, visibility, heat_capacity, dt, device=device),
        nodes=('node_heat',), segments=('area',))
    return out
