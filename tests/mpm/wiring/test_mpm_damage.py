"""``Options(stress=ops.Use('mpm_damage', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _run, _values


def test_mpm_damage_stage():
    values = _values()
    result = _run(values, stress=ops.Use('mpm_damage', onset=0, failure=.125))
    expected = ops.reference('mpm_damage')(
        values['deformation_gradient'], np.zeros_like(values['volume_ratio']), values['reference_volume'],
        values['lame_lambda'], values['shear_modulus'], 0, .125, result['node_index'], result['weight_gradient'],
        _active(result), result['neighbor_valid'], result['grid_mass'].shape[1])
    assert np.any(expected.damage > 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['piola'], expected.piola)
    assert_array_equal(result['tau'], expected.tau)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['damage_energy'], expected.history)
