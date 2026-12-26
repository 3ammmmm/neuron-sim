"""``sim.tool('sph_periodic_remap', ...)`` against ``sph_periodic_remap`` called on the same state."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_split_merge import CONFIG, attached, cloud


def test_remap_in_a_periodic_box():
    sim = attached()
    state = cloud(sim)
    target_pos = np.array([[[.05, 0., 0.], [1.95, 0., 0.]], [[.5, .1, 0.], [1., .1, 0.]]])
    target_valid = np.array([[True, True], [True, False]])
    box_size = np.array([2., 2., 2.])
    periodic = np.array([True, False, False])
    result = sim.tool('sph_periodic_remap', target_pos=target_pos, target_valid=target_valid,
                      box_size=box_size, periodic=periodic)
    expected = ops.reference('sph_periodic_remap')(
        state['pos'], state['vel'], state['mass'], state['valid'], state['particle_id'], target_pos, target_valid,
        CONFIG.origin, box_size, periodic, np.float64(1.))
    assert result.keys() == expected.keys()
    for name, value in expected.items():
        assert_array_equal(result[name], value)
