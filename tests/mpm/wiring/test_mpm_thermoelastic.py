"""``Options(stress=ops.Use('mpm_thermoelastic', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _elastic_force, _run, _values

TEMPERATURE = np.array([[350, 300, 300]] * 2, np.float32)


def test_mpm_thermoelastic_stage():
    values = _values()
    stress = ops.Use('mpm_thermoelastic', reference_temperature=300, expansion_coefficient=.002)
    result = _run(values, stress=stress, added={'temperature': TEMPERATURE.copy()})
    expected = ops.reference('mpm_thermoelastic')(
        values['deformation_gradient'], TEMPERATURE, 300, .002, values['reference_volume'], values['lame_lambda'],
        values['shear_modulus'], result['node_index'], result['weight_gradient'], _active(result),
        result['neighbor_valid'], result['grid_mass'].shape[1])
    assert np.any(expected.grid_force != _elastic_force(values, result))
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['piola'], expected.piola)
    assert_array_equal(result['tau'], expected.tau)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['temperature'], TEMPERATURE)
