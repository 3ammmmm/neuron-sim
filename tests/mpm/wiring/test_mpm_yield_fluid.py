"""``Options(stress=ops.Use('mpm_yield_fluid', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values

TEMPERATURE = np.array([[300, 310, 300]] * 2, np.float32)


def test_mpm_yield_fluid_stage():
    values = _values()
    stress = ops.Use('mpm_yield_fluid', yield_stress=.5, plastic_viscosity=.25, regularization=.1,
                     heat_capacity=2)
    result = _run(values, stress=stress, added={'temperature': TEMPERATURE.copy()})
    velocity = ops.reference('mpm_grid_update')(
        result['grid_mass'], result['grid_momentum'], np.zeros_like(result['grid_momentum']),
        np.zeros(3, np.float32), DT)
    expected = ops.reference('mpm_yield_fluid')(
        velocity, result['node_index'], result['weight_gradient'], values['reference_volume'] * values['volume_ratio'],
        .5, .25, .1, 2, TEMPERATURE, DT, _active(result), result['neighbor_valid'])
    assert np.any(expected.grid_force != 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['stress'], expected.stress)
    assert_array_equal(result['temperature'], expected.temperature)
    assert_array_equal(result['piola'], 0)
