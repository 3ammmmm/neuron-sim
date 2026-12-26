"""``Options(force_terms=(ops.Use('mpm_volume_plastic', ...),))`` after the elastic stress."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.mpm.wiring.test_advance import _active, _elastic_force, _run, _values


def test_mpm_volume_plastic_term():
    values = _values()
    values['bulk_modulus'][:] = 3
    limits = dict(compression_limit=np.float32(.9), expansion_limit=np.float32(1.05))
    result = _run(values, force_terms=(ops.Use('mpm_volume_plastic', **limits),))
    plastic = ops.reference('mpm_volume_plastic')(
        values['volume_ratio'], values['plastic_ratio'], values['reference_volume'], values['bulk_modulus'],
        limits['compression_limit'], limits['expansion_limit'], result['node_index'], result['weight_gradient'],
        _active(result), result['neighbor_valid'], result['grid_mass'].shape[1])
    assert np.any(plastic.plastic != values['plastic_ratio'])
    assert_array_equal(result['plastic_ratio'], plastic.plastic)
    assert_array_equal(result['pressure'], plastic.pressure)
    elastic = ops.reference('mpm_stress_scatter')(
        values['deformation_gradient'], values['reference_volume'], values['lame_lambda'], values['shear_modulus'],
        result['node_index'], result['weight_gradient'], _active(result), result['neighbor_valid'],
        result['grid_mass'].shape[1])
    assert_array_equal(result['slot_force'], elastic[2] + plastic.slot_force)
    assert_array_equal(result['grid_force'], _elastic_force(values, result) + plastic.grid_force)
