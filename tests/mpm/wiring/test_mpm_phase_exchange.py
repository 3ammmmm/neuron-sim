"""``Options(grid_solve=ops.Use('mpm_phase_exchange', ...))``: frictional exchange between phase fields."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from tests.mpm.wiring.test_advance import _active, _run, _values
from tests.mpm.wiring.test_mpm_multimaterial import phase_free, phase_gather, phase_mean

GRID_SHAPE = np.array([3, 2, 2])
MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)


def _deposit(values, active):
    mass = np.zeros((2, 12, 2), np.float32)
    momentum = np.zeros((2, 12, 2, 3), np.float32)
    for row in range(2):
        rows = slice(row, row + 1)
        origin, spacing = _thermal.geometry(values['grid_position'], GRID_SHAPE, row)
        for phase in range(2):
            grid_mass, grid_momentum = ops.reference('mpm_particle_grid')(
                values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
                active[rows] & (MATERIAL[rows] == phase), origin, spacing, GRID_SHAPE)
            mass[row, :, phase], momentum[row, :, phase] = grid_mass.reshape(12), grid_momentum.reshape(12, 3)
    return mass, momentum


def _mass_gradient(values, result, active):
    gradient = np.zeros((2, 12, 2, 3), np.float32)
    env, particle, slot = np.nonzero(active[..., None] & result['neighbor_valid'])
    node = result['node_index'][env, particle, slot]
    contribution = values['particle_mass'][env, particle, None] * result['weight_gradient'][env, particle, slot]
    np.add.at(gradient, (env, node, MATERIAL[env, particle]), -contribution)
    return gradient


def test_mpm_phase_exchange_grid_solve():
    values = _values()
    result = _run(values, grid_solve=ops.Use('mpm_phase_exchange', nphase=2, friction=.5),
                  added={'material_id': MATERIAL.copy()})
    active = _active(result)
    mass, momentum = _deposit(values, active)
    free = phase_free(values, result, mass, momentum)
    _, impulse, velocity, _ = ops.reference('mpm_phase_exchange')(
        mass, mass[..., None] * free, _mass_gradient(values, result, active), np.float32(.5), MATERIAL,
        result['node_index'], result['weight'], active, result['neighbor_valid'])
    assert np.any(impulse != 0)
    assert_array_equal(result['grid_velocity'], phase_mean(mass, velocity))
    assert_array_equal(result['particle_velocity_new'], phase_gather(result, velocity, MATERIAL))
