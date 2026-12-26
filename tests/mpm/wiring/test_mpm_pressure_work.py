"""``Options(force_terms=(ops.Use('mpm_pressure_work', ...),))`` after the elastic stress."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _elastic_force, _run, _sim, _values

ENERGY = np.array([[600, 800, 700]] * 2, np.float32)


def test_mpm_pressure_work_term():
    values = _values()
    values['bulk_modulus'][:] = 3
    previous = values['volume_ratio'] * np.float32(1.0625)
    term = ops.Use('mpm_pressure_work', specific_heat=2, thermal_pressure_coefficient=.125)
    result = _run(values, force_terms=(term,),
                  added={'specific_energy': ENERGY.copy(), 'previous_volume_ratio': previous.copy()})
    volume = values['reference_volume']
    expected = ops.reference('mpm_pressure_work')(
        values['particle_mass'], volume * previous, volume * values['volume_ratio'], ENERGY, 2, volume,
        values['bulk_modulus'], .125, result['node_index'], result['weight_gradient'], _active(result),
        result['neighbor_valid'], result['grid_mass'].shape[1], reference_pressure=0, reference_temperature=0)
    assert np.any(expected.specific_energy != ENERGY)
    assert_array_equal(result['specific_energy'], expected.specific_energy)
    assert_array_equal(result['pressure'], expected.pressure)
    assert_array_equal(result['grid_force'], _elastic_force(values, result) + expected.grid_force)
    assert_array_equal(result['previous_volume_ratio'], values['volume_ratio'])


def test_mpm_pressure_work_starts_from_the_frame_ratio():
    values = _values()
    term = ops.Use('mpm_pressure_work', specific_heat=2, thermal_pressure_coefficient=0)
    result = _run(values, force_terms=(term,), added={'specific_energy': ENERGY.copy()})
    assert_array_equal(result['specific_energy'], ENERGY)
    assert_array_equal(result['previous_volume_ratio'], values['volume_ratio'])


def test_mpm_pressure_work_refused_with_gas():
    import neuron_sim as ns

    sim = _sim()
    with pytest.raises(ValueError, match='select one'):
        sim.attach(ns.mpm.Options(
            state=_values(), stress=ops.Use('mpm_gas_energy', specific_heat=2, gamma=1.4),
            force_terms=(ops.Use('mpm_pressure_work', specific_heat=2, thermal_pressure_coefficient=0),)))
