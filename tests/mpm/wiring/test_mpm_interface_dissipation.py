"""``Options(force_terms=(ops.Use('mpm_interface_dissipation', ...),))`` after the elastic stress."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.mpm.wiring import _thermal
from tests.mpm.wiring.test_advance import _active, _run, _sim, _values

GRID_SHAPE = np.array([3, 2, 2])
MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)
TEMPERATURE = np.array([[300, 310, 300]] * 2, np.float32)


def _phases(values, active, capacity):
    deposit = ops.reference('mpm_particle_grid')
    mass = np.zeros((2, 12, 2), np.float32)
    momentum = np.zeros((2, 12, 2, 3), np.float32)
    heat = np.zeros_like(mass)
    for row in range(2):
        rows = slice(row, row + 1)
        origin, spacing = _thermal.geometry(values['grid_position'], GRID_SHAPE, row)
        for phase in range(2):
            valid = active[rows] & (MATERIAL[rows] == phase)
            arguments = (values['particle_position'][rows], values['particle_velocity'][rows], valid, origin,
                         spacing, GRID_SHAPE)
            grid_mass, grid_momentum = deposit(arguments[0], values['particle_mass'][rows], *arguments[1:])
            mass[row, :, phase], momentum[row, :, phase] = grid_mass.reshape(12), grid_momentum.reshape(12, 3)
            heat[row, :, phase] = deposit(arguments[0], capacity[rows], *arguments[1:])[0].reshape(12)
    return mass, momentum, heat


def test_mpm_interface_dissipation_term():
    values = _values()
    plain = _run(values)
    term = ops.Use('mpm_interface_dissipation', nphase=2, specific_heat=2, impulse_limit=10)
    result = _run(values, force_terms=(term,),
                  added={'material_id': MATERIAL.copy(), 'temperature': TEMPERATURE.copy()})
    active = _active(result)
    mass, momentum, heat = _phases(values, active, values['particle_mass'] * np.float32(2))
    expected = ops.reference('mpm_interface_dissipation')(
        mass, momentum, heat, 10, values['particle_velocity'], TEMPERATURE, MATERIAL, result['node_index'],
        result['weight'], active, result['neighbor_valid'])
    assert np.any(expected.temperature != TEMPERATURE)
    assert_array_equal(result['temperature'], expected.temperature)
    for name in ('grid_force', 'grid_velocity', 'particle_velocity', 'particle_position'):
        assert_array_equal(result[name], plain[name], err_msg=name)


@pytest.mark.parametrize('transfer', ['mpm_affine_transfer', 'mpm_particle_domain'])
def test_mpm_interface_dissipation_refused_with_other_transfers(transfer):
    term = ops.Use('mpm_interface_dissipation', nphase=2, specific_heat=2, impulse_limit=10)
    with pytest.raises(ValueError, match='mpm_interface_dissipation'):
        _sim().attach(ns.mpm.Options(state=_values(), transfer=transfer, force_terms=(term,),
                                     added={'material_id': MATERIAL.copy(), 'temperature': TEMPERATURE.copy()}))
