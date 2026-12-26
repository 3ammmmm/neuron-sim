"""Local views for the existing FEM and cloth reference advances."""

from neuron_sim.cloth.core.cloth_step_entry import reference as cloth_step_entry
from neuron_sim.coupling.deformable import step_fem_cloth
from neuron_sim.fem.core import step_fem

BINDING = step_fem_cloth.CLOTH.binding


def run(model, data, *, ports=step_fem_cloth.CLOTH):
    current = ports.project(model, data)
    if ports is step_fem_cloth.CLOTH:
        result = cloth_step_entry.run(model, current)
    else:
        result = step_fem._run(model.stat['fem_cloth_mesh'], current, history=ports is step_fem_cloth.HISTORY)
    return ports.commit(data, result)
