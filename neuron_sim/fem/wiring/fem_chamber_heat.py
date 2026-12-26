"""Binds the carried gas energy and volume of each chamber to fem_chamber_heat after a step.

The new volume becomes the next step's previous volume and the gas pressure load is added to the
external load of the next step. internal_energy and previous_volume give only the initial gas state.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('temperature', 'gas_energy', writes=('temperature', 'gas_energy', 'gas_volume', 'external_force'))
def run(external_force, position, temperature, gas_energy, gas_volume, dt, fixed, faces, cavity, capacity,
        gas_capacity, gamma, external_pressure, coefficient, insulated, active, internal_energy, previous_volume,
        device):
    del internal_energy, previous_volume
    chamber = ops.run('fem_chamber_heat', position, np.asarray(faces), np.asarray(cavity), temperature, capacity,
                      gas_volume, gas_energy, gas_capacity, gamma, external_pressure, coefficient, dt[:, 0],
                      fixed=fixed, insulated=insulated, active=active, device=device)
    return {'temperature': chamber.temperature, 'gas_energy': chamber.internal_energy, 'gas_volume': chamber.volume,
            'external_force': external_force + chamber.node_force}
