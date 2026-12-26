"""``Options(transfer=ops.Use('mpm_periodic_transfer', periodic=...))``: periodic APIC with wrap counts."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT
from tests.mpm.wiring.test_mpm_domain_transfer import _check_commit, _geometry, _rows, _wide_run, _wide_values

PERIODIC = np.array([True, False, True])


def test_mpm_periodic_transfer_step():
    values = _wide_values(27)
    crossings = np.zeros((2, 3, 3), np.int32)
    crossings[:, 0] = [1, 0, -2]
    result = _wide_run(27, values, transfer=ops.Use('mpm_periodic_transfer', periodic=PERIODIC),
                       added={'crossings': crossings.copy()})
    transfer = ops.reference('mpm_periodic_transfer')
    geometry = _geometry(values)
    expected = _rows(lambda row, rows: transfer(
        values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
        values['affine'][rows], values['particle_valid'][rows], *geometry[row], PERIODIC, DT,
        crossings[rows].astype(np.int64)),
        ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
         'particle_velocity_new', 'particle_affine_new', 'particle_position', 'crossings'))
    assert expected['updated'].any()
    _check_commit(result, values, expected, expected['updated'])
    assert_array_equal(result['affine'], expected['particle_affine_new'])
    assert_array_equal(result['crossings'], expected['crossings'].astype(np.int32))
