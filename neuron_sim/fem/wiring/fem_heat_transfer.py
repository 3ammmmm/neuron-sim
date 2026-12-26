"""Binds the FEM temperature after a step to fem_heat_transfer and returns the conducted temperature."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('temperature', writes=('temperature',))
def run(reference, tets, temperature, dt, fixed, conductivity, heat_capacity, heat_flux, convection, ambient,
        device):
    result = ops.run('fem_heat_transfer', reference, tets, conductivity, heat_capacity, temperature, dt[:, 0],
                     heat_flux=heat_flux, convection=convection, ambient=ambient, fixed=fixed, device=device)
    return {'temperature': result.temperature}
