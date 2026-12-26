"""``Options(transfer=ops.Use('mpm_adaptive_transfer', ...))``: adaptive PIC/FLIP gather and advection."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values


def test_mpm_adaptive_transfer_slots():
    values = _values()
    plain = _run(values)
    result = _run(values, transfer=ops.Use('mpm_adaptive_transfer', flip_min=.25, flip_max=.75))
    active = _active(result)
    before = ops.reference('mpm_grid_update')(
        result['grid_mass'], result['grid_momentum'], np.zeros_like(result['grid_momentum']), np.zeros(3, np.float32),
        DT)
    expected = ops.reference('mpm_adaptive_transfer')(
        values['particle_position'], values['particle_mass'], values['particle_velocity'], result['node_index'],
        result['weight'], active, result['neighbor_valid'], np.zeros_like(active), result['grid_mass'], before,
        plain['grid_velocity'], DT, .25, .75)
    assert expected.updated.any()
    assert_array_equal(result['grid_velocity'], plain['grid_velocity'])
    assert_array_equal(result['particle_velocity_new'], expected.velocity)
    assert_array_equal(result['particle_position'], expected.position)
    assert_array_equal(result['particle_velocity'],
                       np.where(expected.updated[..., None], expected.velocity, values['particle_velocity']))
