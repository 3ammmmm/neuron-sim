"""``Options(transfer='mpm_grid_recenter')``: an APIC grid window that follows the particles, whole step."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT
from tests.mpm.wiring.test_mpm_domain_transfer import _check_commit, _geometry, _rows, _wide_run, _wide_values

GRID = '6 4 4'


def test_mpm_grid_recenter_step():
    values = _wide_values(27, GRID)
    result = _wide_run(27, values, GRID, transfer='mpm_grid_recenter')
    transfer = ops.reference('mpm_grid_recenter')
    geometry = _geometry(values, GRID)
    expected = _rows(lambda row, rows: transfer(
        values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
        values['affine'][rows], values['particle_valid'][rows], *geometry[row], {}, np.zeros((1, 3), np.int64)),
        ('origin_cell', 'node_index', 'neighbor_valid', 'weight', 'grid_mass', 'grid_momentum', 'grid_velocity',
         'particle_velocity_new', 'affine_new'))
    active = values['particle_valid'] & (values['particle_mass'] > 0)
    expected['particle_position'] = ops.reference('mpm_particle_advection')(
        values['particle_position'], expected['particle_velocity_new'], DT, active)
    assert expected['origin_cell'].any()
    _check_commit(result, values, expected, active)
    assert_array_equal(result['affine'], expected['affine_new'])
    assert_array_equal(result['origin_cell'], expected['origin_cell'].astype(np.int32))
