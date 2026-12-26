"""The ``after`` term ``sph_diffusive_interface`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_scalar_transport import FRACTIONS, stepped


def test_diffusive_interface_after_step():
    start = np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()
    constants = dict(channel=0, diffusivity=.25, tension=.0625, temperature_slope=-.001, concentration_slope=.01)
    sim, plain = stepped(ns.ops.Use('sph_diffusive_interface', **constants), concentration=start)
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    expected = ops.reference('sph_diffusive_interface')(
        fields['pos'], fields['vel'], fields['mass'], fields['density'], fields['material_id'], fields['temperature'],
        start[..., 0], fields['support'][0], .25, np.full(2, .0625, np.float32), np.full(2, -.001, np.float32),
        np.full(2, .01, np.float32), dt, fields['valid'], fields['pair'], fields['pair_valid'])
    actual = sim.solver('sph').read('pos', 'vel', 'concentration')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_array_equal(actual['vel'], expected['vel'])
    assert_array_equal(actual['concentration'][..., 0], expected['concentration'])
    assert_array_equal(actual['concentration'][..., 1], start[..., 1])
