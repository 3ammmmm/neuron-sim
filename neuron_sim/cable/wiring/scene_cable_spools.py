"""Static spool path tables over the node slots of this simulation's cables."""

from neuron_sim import ops
from neuron_sim.cable.core import cable_step_state


def run(sim, spools):
    """``load_cable_spools`` of the ``spools`` descriptions; node IDs range over the model's
    ``cable_capacity`` slots."""
    nnode = int(cable_step_state.dimensions(sim._model).capacity)
    return ops.locate('scene_cable_spools', 'host').load_cable_spools(spools, nnode)
