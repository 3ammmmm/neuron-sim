"""Binds the deformed FEM exterior after a step to fem_thermal_boundary and returns the bounded temperature."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('position', 'temperature', writes=('temperature',))
def run(tets, position, temperature, dt, fixed, faces, heat_flux, conduction_power, nodal_capacity,
        target_temperature, device):
    result = ops.run('fem_thermal_boundary', tets, faces, position, heat_flux, conduction_power, nodal_capacity,
                     temperature, fixed, target_temperature, dt[:, 0], device=device)
    return {'temperature': result.temperature}
