"""Binds the FEM state after a step to fem_thermoelastic_work; its thermal stress alone loads the next step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('position', 'velocity', 'temperature', writes=('temperature', 'external_force'))
def run(reference, tets, position, velocity, temperature, dt, lame_lambda, lame_mu, material_index, valid,
        external_force, reference_temperature, alpha, heat_capacity, device):
    result = ops.run('fem_thermoelastic_work', reference, tets, position, velocity, temperature,
                     reference_temperature, alpha, lame_lambda[material_index], lame_mu[material_index],
                     heat_capacity, dt[:, 0], device=device)
    element = ops.run('fem_element_force', reference, tets, result.thermal_stress, valid, device=device)
    force = external_force.copy()
    np.add.at(force, (slice(None), tets), element)
    return {'temperature': result.temperature, 'external_force': force}
