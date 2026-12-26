"""``Options(stress=ops.Use('mpm_frictional_yield', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _run, _values

SHEAR = np.array([1.5], np.float32)
FRICTION = np.array([.125], np.float32)


def test_mpm_frictional_yield_stage():
    values = _values()
    gradient = values['deformation_gradient']
    gradient[..., 0, 0], gradient[..., 1, 1], gradient[..., 0, 1] = .875, .9375, .0625
    result = _run(values, stress=ops.Use('mpm_frictional_yield', shear_modulus=SHEAR, friction=FRICTION))
    active, nnode = _active(result), result['grid_mass'].shape[1]
    tau = ops.reference('mpm_stress_scatter')(
        gradient, values['reference_volume'], values['lame_lambda'], values['shear_modulus'], result['node_index'],
        result['weight_gradient'], active, result['neighbor_valid'], nnode)[1]
    ratio = values['volume_ratio'][..., None, None]
    elastic = np.divide(tau, ratio, out=np.zeros_like(tau), where=ratio != 0)
    expected = ops.reference('mpm_frictional_yield')(
        elastic, np.zeros_like(values['volume_ratio']), values['reference_volume'] * values['volume_ratio'],
        np.zeros(active.shape, np.int32), SHEAR, FRICTION, np.ones(1, bool), result['node_index'],
        result['weight_gradient'], active, result['neighbor_valid'], nnode)
    assert np.any(expected.increment > 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['stress'], expected.stress)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['plastic_shear'], expected.plastic_shear)
    assert_array_equal(result['trial_stress'], expected.stress)
    assert_array_equal(result['elastic_stress'], elastic)
