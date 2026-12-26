"""``Options(stress=ops.Use('mpm_cyclic_material', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.wiring.mpm_cyclic_material import FIELDS
from tests.mpm.wiring.test_advance import _active, _run, _values

DIRECTION = np.array([1, 0, 0], np.float32)


def test_mpm_cyclic_material_stage():
    values = _values()
    stress = ops.Use('mpm_cyclic_material', reference_direction=DIRECTION, modulus=4, rate=.5, residual=.25)
    result = _run(values, stress=stress)
    expected = ops.reference('mpm_cyclic_material')(
        values['deformation_gradient'], DIRECTION, values['reference_volume'], 4, .5, result['node_index'],
        result['weight_gradient'], _active(result), result['neighbor_valid'], result['grid_mass'].shape[1],
        residual=.25)
    assert np.any(expected.grid_force != 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['piola'], expected.piola)
    assert_array_equal(result['tau'], expected.tau)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['material_valid'], expected.valid)
    for name, value in zip(FIELDS, expected.history, strict=False):
        assert_array_equal(result[name], value, err_msg=name)
    assert result['cyclic_direction'].dtype == np.int32
