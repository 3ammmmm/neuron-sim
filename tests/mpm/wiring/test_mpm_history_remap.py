"""History remapping as an MPM tool, against the operator on the stepped frame."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim


def test_tool_matches_operator():
    sim, _ = scene_sim()
    sim.step()
    before = sim.solver('mpm').read()
    valid = before['particle_valid']
    gradient = before['deformation_gradient']
    weight = np.eye(valid.shape[1], dtype=gradient.dtype) * valid[:, None, :]
    returned = sim.tool('mpm_history_remap', target_weight=weight)
    after = sim.solver('mpm').read()
    material = np.where(valid, 0, -1).astype(np.int32)
    expected = ops.reference('mpm_history_remap')(
        gradient, np.zeros_like(gradient), np.zeros(valid.shape, gradient.dtype), material, weight, material,
        before['reference_volume'], before['lame_lambda'], before['shear_modulus'], before['node_index'],
        before['weight_gradient'], before['neighbor_valid'], before['grid_mass'].shape[1])
    remapped = expected.valid
    assert remapped.any() and not remapped.all()
    assert_array_equal(after['deformation_gradient'][remapped], expected.deformation_gradient[remapped])
    assert_array_equal(after['deformation_gradient'][~remapped], gradient[~remapped])
    assert_array_equal(after['tau'], expected.kirchhoff)
    assert_array_equal(after['grid_force'], expected.grid_force)
    assert_array_equal(returned.slot_force, expected.slot_force)
    sim.step()
