"""Binds the deformed FEM exterior after a step to fem_surface_convection and returns the exchanged temperature."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('position', 'temperature', writes=('temperature',))
def run(tets, position, temperature, dt, fixed, faces, capacity, ambient, coefficient, insulated, device):
    result = ops.run('fem_surface_convection', tets, faces, position, temperature, capacity, ambient, coefficient,
                     dt[:, 0], fixed, insulated, device=device)
    return {'temperature': result.temperature}
