"""``Options(transfer=ops.Use('mpm_moving_domain', velocity=..., omega=...))``: particle boxes on a moving grid."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT
from tests.mpm.wiring.test_mpm_domain_transfer import _check_commit, _geometry, _rows, _wide_run, _wide_values
from tests.mpm.wiring.test_mpm_moving_grid import OMEGA, VELOCITY, _frames

HALF_AXES = np.broadcast_to(np.diag([.1, .05, .1]).astype(np.float32), (2, 3, 3, 3)).copy()


def test_mpm_moving_domain_step():
    values = _wide_values(27)
    result = _wide_run(27, values, transfer=ops.Use('mpm_moving_domain', velocity=VELOCITY, omega=OMEGA),
                       added={'half_axes': HALF_AXES.copy()})
    start, stop = _frames(values, result)
    transfer = ops.reference('mpm_moving_domain')
    geometry = _geometry(values)
    expected = _rows(lambda row, rows: transfer(
        values['particle_position'][rows], HALF_AXES[rows], values['particle_mass'][rows],
        values['particle_velocity'][rows], values['affine'][rows], values['particle_valid'][rows],
        type(start)(*(value[rows] for value in start)), type(stop)(*(value[rows] for value in stop)),
        geometry[row][1], geometry[row][2], DT, nneighbor=27),
        ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
         'particle_velocity_new', 'particle_affine_new', 'particle_position'))
    assert expected['updated'].any()
    _check_commit(result, values, expected, expected['updated'])
    assert_array_equal(result['affine'], expected['particle_affine_new'])
    assert_array_equal(result['half_axes'], HALF_AXES)
