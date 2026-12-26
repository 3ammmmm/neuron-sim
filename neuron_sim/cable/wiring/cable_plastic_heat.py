"""Plastic stretching of the committed cable chains and the heat of its work: one step of the segment
``plastic_stretch`` and of ``cable_node_temperature``."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _thermal
from neuron_sim.runtime import attach


def run(sim, device, temperature, yield_tension, hardening, heat_capacity, heat_fraction, expansion,
        reference_temperature):
    """Every segment yields at ``yield_tension`` with linear ``hardening`` on the stiffness control of the
    stepped frame and its reference length; node ``heat_capacity`` (J/K), the converted ``heat_fraction``,
    ``expansion`` and ``reference_temperature`` are shared by all cables. The new ``plastic_stretch``
    replaces the committed one, so the next frame starts from it. Returns the new temperature, the heat per
    node and the plastic stretch and plastic work per segment on the cable grid."""
    dt = _thermal.timestep(sim)
    controls = sim._data.controls
    out, snapshot = _thermal.advance(sim, temperature, lambda group, snapshot, nodes: ops.run(
        'cable_plastic_heat', group.nodes(snapshot['position']), group.edges,
        group.segments(snapshot['reference_length']), group.segments(controls[..., 8]), yield_tension, hardening,
        group.segments(snapshot['plastic_stretch']), nodes, heat_capacity, heat_fraction, expansion,
        reference_temperature, dt=dt, device=device),
        nodes=('node_heat',), segments=('plastic_stretch', 'plastic_work'))
    restored = sim._data.restored.copy()
    stretch = restored[..., 12]
    for group in sim.solver('cable').chains(snapshot):
        if len(group.edges):
            group.place(stretch, group.segments(out['plastic_stretch']), segment=True)
    attach.write_state(sim, restored=restored)
    return out
