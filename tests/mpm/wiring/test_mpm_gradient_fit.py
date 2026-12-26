"""``Options(gradient='mpm_gradient_fit')`` in place of ``mpm_deformation_update``."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values


def test_mpm_gradient_fit_stage():
    values = _values()
    result = _run(values, gradient='mpm_gradient_fit')
    fit = ops.reference('mpm_gradient_fit')(
        values['particle_position'], result['grid_position'], result['grid_velocity'], result['node_index'],
        result['weight'], values['deformation_gradient'], DT, _active(result), result['neighbor_valid'])
    assert_array_equal(result['velocity_gradient'], fit.velocity_gradient)
    assert_array_equal(result['deformation_gradient'], fit.deformation_gradient)
    assert_array_equal(result['deformation_valid'], fit.valid)
    assert_allclose(result['volume_ratio'], np.linalg.det(fit.deformation_gradient.astype(np.float64)), rtol=1e-5)
