"""Binds the FEM state after a step and per-tet viscosities to fem_damping_heat; returns the heated temperature."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


@_rows.held('temperature', writes=('temperature',))
def run(reference, tets, position, velocity, bulk, shear, material_index, temperature, dt, valid, conversion,
        nodal_capacity, device):
    result = ops.run('fem_damping_heat', reference, tets, position, velocity, bulk[material_index],
                     shear[material_index], conversion, nodal_capacity, temperature, dt[:, 0], valid, device=device)
    return {'temperature': result.temperature}
