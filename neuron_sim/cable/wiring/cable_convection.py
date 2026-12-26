"""Forced convection of the committed cable chains in a uniform flow: one step of
``cable_node_temperature``."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal


def run(sim, device, temperature, flow, radius, ambient_temperature, heat_capacity, axial_transfer,
        transverse_transfer):
    """Fluid ``flow`` (3,), section ``radius``, ``ambient_temperature``, node ``heat_capacity`` (J/K) and the
    two transfer slopes are shared by all cables; returns the new temperature, the heat received per node and
    the heat given to the fluid per segment on the cable grid."""
    dt = _thermal.timestep(sim)
    out, _ = _thermal.advance(sim, temperature, lambda group, snapshot, nodes: ops.run(
        'cable_convection', group.nodes(snapshot['position']), group.nodes(snapshot['velocity']), group.edges,
        flow, radius, nodes, ambient_temperature, heat_capacity, axial_transfer, transverse_transfer, dt,
        device=device), nodes=('node_heat',), segments=('external_heat',))
    return out
