"""``Options(transfer=ops.Use('mpm_moving_grid', velocity=..., omega=...))``: APIC on a moving grid."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT
from tests.mpm.wiring.test_mpm_domain_transfer import _check_commit, _geometry, _rows, _wide_run, _wide_values

VELOCITY = np.array([.25, 0, 0], np.float32)
OMEGA = np.array([0, 0, .5], np.float32)


def _frames(values, result):
    """The grid frame at the start of the step and the one the step ended with, after checking it."""
    frame = ops.reference('mpm_moving_grid', 'Frame')
    origin = values['grid_position'][:, 0]
    quat = np.tile(np.array([1, 0, 0, 0], np.float32), (2, 1))
    velocity, omega = np.tile(VELOCITY, (2, 1)), np.tile(OMEGA, (2, 1))
    angle = .5 * DT
    assert_allclose(result['frame_origin'], origin + VELOCITY * DT, rtol=1e-6)
    assert_allclose(result['frame_quat'], np.tile([np.cos(angle / 2), 0, 0, np.sin(angle / 2)], (2, 1)), rtol=1e-6,
                    atol=1e-7)
    return (frame(origin, quat, velocity, omega),
            frame(result['frame_origin'], result['frame_quat'], velocity, omega))


def test_mpm_moving_grid_step():
    values = _wide_values(27)
    result = _wide_run(27, values, transfer=ops.Use('mpm_moving_grid', velocity=VELOCITY, omega=OMEGA))
    start, stop = _frames(values, result)
    transfer = ops.reference('mpm_moving_grid')
    geometry = _geometry(values)
    expected = _rows(lambda row, rows: transfer(
        values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
        values['affine'][rows], values['particle_valid'][rows], type(start)(*(value[rows] for value in start)),
        type(stop)(*(value[rows] for value in stop)), geometry[row][1], geometry[row][2], DT),
        ('node_index', 'neighbor_valid', 'weight', 'updated', 'grid_mass', 'grid_momentum', 'grid_velocity',
         'particle_velocity_new', 'particle_affine_new', 'particle_position'))
    assert expected['updated'].any()
    _check_commit(result, values, expected, expected['updated'])
    assert_array_equal(result['affine'], expected['particle_affine_new'])
