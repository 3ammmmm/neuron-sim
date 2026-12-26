"""``Options(transfer='mpm_convected_domain')``: particle domains convected by F under the stages of the advance."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import DT
from tests.mpm.wiring.test_mpm_domain_transfer import _geometry, _rows, _wide_run, _wide_values

HALF_AXES = np.broadcast_to(np.diag([.1, .05, .1]).astype(np.float32), (2, 3, 3, 3)).copy()
GRAVITY = np.array([0, 0, -1], np.float32)
SLOTS = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient')


def test_mpm_convected_domain_stencil_under_the_stages():
    values = _wide_values(216)
    result = _wide_run(216, values, transfer='mpm_convected_domain', added={'reference_half_axes': HALF_AXES.copy()})
    transfer = ops.reference('mpm_convected_domain')
    geometry = _geometry(values)
    deposit = _rows(lambda row, rows: transfer(
        values['particle_position'][rows], values['particle_mass'][rows], values['particle_velocity'][rows],
        values['particle_valid'][rows], HALF_AXES[rows], values['deformation_gradient'][rows], *geometry[row]),
        (*SLOTS, 'updated', 'grid_mass', 'grid_momentum'))
    active = deposit['updated']
    assert active.any()
    for name in (*SLOTS, 'grid_mass', 'grid_momentum'):
        assert_array_equal(result[name], deposit[name].astype(result[name].dtype), err_msg=name)
    node_index = deposit['node_index'].astype(result['node_index'].dtype)
    _, _, _, force, _ = ops.reference('mpm_stress_scatter')(
        values['deformation_gradient'], values['reference_volume'], values['lame_lambda'], values['shear_modulus'],
        node_index, deposit['weight_gradient'], active, deposit['neighbor_valid'], values['grid_mass'].shape[1])
    assert_array_equal(result['grid_force'], force)
    free = ops.reference('mpm_grid_update')(deposit['grid_mass'], deposit['grid_momentum'],
                                            force + values['external_force'], GRAVITY, DT)
    assert_array_equal(result['grid_velocity'], free)
    gathered = ops.reference('mpm_grid_to_particle')(free, node_index, deposit['weight'], active,
                                                     deposit['neighbor_valid'])
    assert_array_equal(result['particle_velocity_new'], gathered)
    assert_array_equal(result['particle_velocity'], np.where(active[..., None], gathered, values['particle_velocity']))
    assert_array_equal(result['particle_position'], ops.reference('mpm_particle_advection')(
        values['particle_position'], gathered, DT, active))
    rate, updated, ratio, valid, flipped = ops.reference('mpm_deformation_update')(
        free, node_index, deposit['weight_gradient'], values['deformation_gradient'], DT, active,
        deposit['neighbor_valid'])
    assert_array_equal(result['velocity_gradient'], rate)
    assert_array_equal(result['deformation_gradient'], updated)
    assert_array_equal(result['volume_ratio'], ratio)
    assert_array_equal(result['deformation_valid'], valid)
    assert_array_equal(result['flipped'], flipped)
