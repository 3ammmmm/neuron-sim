"""``Options(stress=ops.Use('mpm_viscoelastic_history', ...))`` in place of the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT, _active, _run, _values

MATERIAL = np.array([[0, 1, 0]] * 2, np.int32)


def test_mpm_viscoelastic_history_stage():
    values = _values()
    result = _run(values, stress=ops.Use('mpm_viscoelastic_history', branch_modulus=[.5, 0], relaxation_time=.25),
                  added={'material_id': MATERIAL.copy()})
    expected = ops.reference('mpm_viscoelastic_history')(
        values['deformation_gradient'], np.zeros((2, 3, 3, 3), np.float32), values['reference_volume'],
        np.arange(6).reshape(2, 3), values['lame_lambda'].ravel(), values['shear_modulus'].ravel(),
        np.array([.5, 0, .5] * 2), .25, DT, result['node_index'], result['weight_gradient'], _active(result),
        result['neighbor_valid'], result['grid_mass'].shape[1])
    assert np.any(expected.internal_strain != 0)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['tau'], expected.kirchhoff)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['internal_strain'], expected.internal_strain)
    assert not result['piola'].any()


def test_mpm_viscoelastic_history_shared_tables_cover_every_material():
    values = _values()
    stress = ops.Use('mpm_viscoelastic_history', branch_modulus=.5, relaxation_time=.25)
    result = _run(values, stress=stress, added={'material_id': MATERIAL.copy()})
    single = _run(values, stress=stress, added={'material_id': np.zeros_like(MATERIAL)})
    expected = ops.reference('mpm_viscoelastic_history')(
        values['deformation_gradient'], np.zeros((2, 3, 3, 3), np.float32), values['reference_volume'],
        np.arange(6).reshape(2, 3), values['lame_lambda'].ravel(), values['shear_modulus'].ravel(),
        np.full(6, .5), np.full(6, .25), DT, result['node_index'], result['weight_gradient'], _active(result),
        result['neighbor_valid'], result['grid_mass'].shape[1])
    assert expected.valid[:, 1].any()
    assert np.abs(expected.kirchhoff[:, 1]).sum() > 0
    assert_array_equal(result['material_valid'], expected.valid)
    assert_array_equal(result['grid_force'], expected.grid_force)
    assert_array_equal(result['tau'], expected.kirchhoff)
    assert_array_equal(result['slot_force'], expected.slot_force)
    assert_array_equal(result['internal_strain'], expected.internal_strain)
    for name in ('material_valid', 'tau', 'slot_force', 'grid_force', 'internal_strain'):
        assert_array_equal(result[name], single[name])


def test_material_rows_shared_tables_serve_every_material():
    from neuron_sim.mpm.wiring import _materials
    material = np.array([[0, 1, 2], [3, -1, 0]], np.int32)
    valid = np.ones((2, 3), bool)
    index, ok, _, (branch,) = _materials.rows(material, valid, (), ((.5, 1),))
    assert_array_equal(index, np.arange(6).reshape(2, 3))
    assert_array_equal(ok, material >= 0)
    assert_array_equal(branch, np.full(6, .5))
    _, ok, _, (branch, time) = _materials.rows(material, valid, (), (([.5, .25], 1), (1., 1)))
    assert_array_equal(ok, (material >= 0) & (material < 2))
    assert_array_equal(branch, [.5, .25, .5, .5, .5, .5])
    assert_array_equal(time, np.ones(6))
