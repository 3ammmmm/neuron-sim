"""The step variant ``advection='transport'`` against ``sph_transport_velocity`` on the frame the step starts from."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sph.wiring.test_sph_compression_loss import state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked, variant


def test_transport_velocity_variant():
    actual, fields, plain = variant(state(), advection='transport', transport_epsilon=.5)

    def expected(group, radius):
        _, vel, _ = kicked(group, group['force'])
        moved = ops.reference('sph_transport_velocity')(
            group['pos'], vel, group['mass'], group['density'], radius, .5, group['dt'], group['valid'],
            np.zeros_like(group['valid']), group['pair'], group['pair_valid'])
        return {'pos': moved['pos'], 'vel': vel}

    want = groups(fields, expected)
    assert not np.allclose(want['pos'], plain['pos'], rtol=0, atol=1e-7)
    assert_array_equal(actual['vel'], plain['vel'])
    close(actual, want)
