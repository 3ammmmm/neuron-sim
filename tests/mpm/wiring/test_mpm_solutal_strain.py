"""``Options(stress=ops.Use('mpm_solutal_strain', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _elastic_force, _run, _values

MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)
FRACTION = np.array([[.2, .4, 0]] * 2, np.float32)


def test_mpm_solutal_strain_stage():
    values = _values()
    result = _run(values, stress=ops.Use('mpm_solutal_strain', reference_concentration=.1,
                                         expansion_coefficient=[.05, .1]),
                  added={'material_id': MATERIAL.copy(), 'species_fraction': FRACTION.copy()})
    expected = ops.reference('mpm_solutal_strain')(
        values['deformation_gradient'], FRACTION, .1, MATERIAL, np.array([.05, .1], np.float32),
        values['reference_volume'], values['lame_lambda'], values['shear_modulus'], result['node_index'],
        result['weight_gradient'], _active(result), result['neighbor_valid'], result['grid_mass'].shape[1])
    assert np.any(expected.grid_force != _elastic_force(values, result))
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['piola'], expected.piola)
    assert_array_equal(result['tau'], expected.tau)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['species_fraction'], FRACTION)
