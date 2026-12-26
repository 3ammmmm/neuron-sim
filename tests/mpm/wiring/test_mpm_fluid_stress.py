"""``Options(stress='mpm_fluid_stress')`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values


def test_mpm_fluid_stress_stage():
    values = _values()
    values['bulk_modulus'][:] = 4
    values['viscosity'][:] = .5
    result = _run(values, stress='mpm_fluid_stress')
    velocity = ops.reference('mpm_grid_update')(
        result['grid_mass'], result['grid_momentum'], np.zeros_like(result['grid_momentum']),
        np.zeros(3, np.float32), DT)
    _, ratio, _, pressure, stress, force, abnormal = ops.reference('mpm_fluid_stress')(
        values['particle_mass'], values['reference_volume'], values['volume_ratio'], velocity,
        result['node_index'], result['weight_gradient'], DT, values['bulk_modulus'], values['viscosity'],
        _active(result), result['neighbor_valid'])
    assert np.any(force != 0)
    assert_array_equal(result['grid_force'], force)
    assert_array_equal(result['stress'], stress)
    assert_array_equal(result['pressure'], pressure)
    assert_array_equal(result['abnormal'], abnormal)
    assert_array_equal(result['volume_ratio'], ratio)
    assert_array_equal(result['volume'], values['reference_volume'] * ratio)
    assert_array_equal(result['piola'], 0)
