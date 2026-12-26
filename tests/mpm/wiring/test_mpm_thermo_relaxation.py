"""``Options(stress=ops.Use('mpm_thermo_relaxation', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values

TABLES = dict(branch_modulus=[[.5, .25]], relaxation_time=[[.25, 1]], temperature_knots=[[250, 350]],
              shift_factors=[[2, .5]])
TEMPERATURE = np.array([[300, 320, 300]] * 2, np.float32)


def test_mpm_thermo_relaxation_stage():
    values = _values()
    result = _run(values, stress=ops.Use('mpm_thermo_relaxation', **TABLES),
                  added={'temperature': TEMPERATURE.copy()})
    rows = [np.broadcast_to(np.asarray(TABLES[name]), (6, 2)) for name in TABLES]
    expected = ops.reference('mpm_thermo_relaxation')(
        values['deformation_gradient'], np.zeros((2, 3, 2, 3, 3), np.float32), values['reference_volume'],
        np.arange(6).reshape(2, 3), values['lame_lambda'].ravel(), values['shear_modulus'].ravel(), rows[0], rows[1],
        TEMPERATURE, rows[2], rows[3], DT, result['node_index'], result['weight_gradient'], _active(result),
        result['neighbor_valid'], result['grid_mass'].shape[1], reduced_time=np.zeros((2, 3), np.float32))
    assert result['branch_strain'].shape == (2, 3, 2, 3, 3)
    assert np.any(expected.internal_strain != 0) and np.any(expected.reduced_time != 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['tau'], expected.kirchhoff)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['branch_strain'], expected.internal_strain)
    assert_array_equal(result['reduced_time'], expected.reduced_time)
