"""``Options(force_terms=(ops.Use('mpm_surface_traction', ...),))`` after the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _elastic_force, _run, _values

AREA = np.array([[[.1, 0, 0], [0, .1, 0], [0, 0, 0]]] * 2, np.float32)


def test_mpm_surface_traction_term():
    values = _values()
    result = _run(values, force_terms=(ops.Use('mpm_surface_traction', pressure=2, traction=[0, 0, 1]),),
                  added={'reference_area': AREA.copy()})
    load = ops.reference('mpm_surface_traction')(
        values['particle_position'], AREA, values['deformation_gradient'], np.full((2, 3), 2, np.float32),
        np.broadcast_to(np.array([0, 0, 1], np.float32), (2, 3, 3)).copy(), np.zeros((2, 3), np.int32),
        _active(result), result['node_index'], result['weight'], result['neighbor_valid'],
        result['grid_mass'].shape[1], 1)
    assert np.any(load.grid_force != 0)
    assert_array_equal(result['grid_force'], _elastic_force(values, result) + load.grid_force)
    assert_array_equal(result['reference_area'], AREA)
