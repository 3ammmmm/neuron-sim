"""``Options(stress=ops.Use('mpm_deviatoric_plasticity', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _elastic_force, _run, _values


def test_mpm_deviatoric_plasticity_stage():
    values = _values()
    stress = ops.Use('mpm_deviatoric_plasticity', yield_stress=.01, hardening_modulus=.5)
    result = _run(values, stress=stress)
    gradient = values['deformation_gradient']
    strain = (gradient + gradient.swapaxes(-1, -2)) / 2 - np.eye(3, dtype=np.float32)
    expected = ops.reference('mpm_deviatoric_plasticity')(
        strain, np.zeros_like(strain), np.zeros_like(values['volume_ratio']),
        values['reference_volume'] * values['volume_ratio'], values['shear_modulus'], .01, .5, result['node_index'],
        result['weight_gradient'], _active(result), result['neighbor_valid'], result['grid_mass'].shape[1])
    assert np.any(expected.increment > 0)
    assert np.any(expected.grid_force != _elastic_force(values, result))
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['stress'], expected.stress)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['plastic_strain'], expected.plastic_strain)
    assert_array_equal(result['equivalent_plastic_strain'], expected.equivalent_plastic_strain)
    assert_array_equal(result['piola'], 0)
