"""``Options(velocity_terms=('mpm_viscous_stress',))``: viscous force on the solved grid velocity."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _elastic_force, _run, _values


def test_mpm_viscous_stress_term():
    values = _values()
    values['viscosity'][:] = .5
    result = _run(values, velocity_terms=('mpm_viscous_stress',))
    viscous = ops.reference('mpm_viscous_stress')(
        result['free_velocity'], result['node_index'], result['weight_gradient'],
        values['reference_volume'] * values['volume_ratio'], values['viscosity'], 0, _active(result),
        result['neighbor_valid'])
    velocity = ops.reference('mpm_grid_update')(
        result['grid_mass'], result['grid_mass'][..., None] * result['free_velocity'], viscous.grid_force,
        np.zeros(3, np.float32), DT)
    assert np.any(viscous.grid_force != 0)
    assert_array_equal(result['grid_velocity'], velocity)
    assert_array_equal(result['stress'], viscous.stress)
    assert_array_equal(result['grid_force'], _elastic_force(values, result) + viscous.grid_force)
