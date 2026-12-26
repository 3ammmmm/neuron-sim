"""``Options(transfer='mpm_affine_transfer')``: APIC deposit and gather around the elastic stages."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from tests.mpm.wiring.test_advance import DT, _active, _elastic_force, _run, _values

GRID_SHAPE = np.array([3, 2, 2])
GRAVITY = np.array([0, 0, -1], np.float32)


def test_mpm_affine_transfer_slots():
    values = _values()
    result = _run(values, transfer='mpm_affine_transfer')
    active = _active(result)
    scatter = ops.reference('mpm_affine_transfer', 'particle_to_grid')
    fit = ops.reference('mpm_affine_transfer', 'grid_to_particle')
    mass, momentum = np.zeros((2, 12), np.float32), np.zeros((2, 12, 3), np.float32)
    geometry = [(*_thermal.geometry(values['grid_position'], GRID_SHAPE, row), GRID_SHAPE) for row in range(2)]
    for row in range(2):
        rows = slice(row, row + 1)
        grid_mass, grid_momentum = scatter(values['particle_position'][rows], values['particle_mass'][rows],
                                           values['particle_velocity'][rows], values['affine'][rows], active[rows],
                                           *geometry[row])
        mass[row], momentum[row] = grid_mass[0], grid_momentum[0]
    assert_array_equal(result['grid_momentum'], momentum)
    free = ops.reference('mpm_grid_update')(mass, momentum, _elastic_force(values, result) + values['external_force'],
                                            GRAVITY, DT)
    assert_array_equal(result['grid_velocity'], free)
    velocity, affine = np.zeros((2, 3, 3), np.float32), np.zeros((2, 3, 3, 3), np.float32)
    for row in range(2):
        rows = slice(row, row + 1)
        recovered, slope = fit(values['particle_position'][rows], mass[rows], free[rows], active[rows], *geometry[row])
        velocity[row], affine[row] = recovered[0], slope[0]
    assert_array_equal(result['particle_velocity_new'], velocity)
    assert_array_equal(result['affine'], np.where(active[..., None, None], affine, values['affine']))
