"""Binds the deformed FEM exterior after a step to fem_surface_radiation and returns the radiated temperature."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('position', 'temperature', writes=('temperature',))
def run(reference, tets, position, temperature, dt, fixed, heat_capacity, emissivity, ambient, device):
    result = ops.run('fem_surface_radiation', reference, tets, position, heat_capacity, temperature, dt[:, 0],
                     emissivity=emissivity, ambient=ambient, fixed=fixed, device=device)
    return {'temperature': result.temperature}
