"""Binds the FEM state after a step to fem_aniso_conduction and returns the conducted temperature."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('position', 'temperature', writes=('temperature',))
def run(reference, tets, position, temperature, dt, fixed, axes, conductivity, nodal_capacity, device):
    result = ops.run('fem_aniso_conduction', reference, tets, position, axes, conductivity, nodal_capacity,
                     temperature, dt[:, 0], fixed=fixed, device=device)
    return {'temperature': result.temperature}
