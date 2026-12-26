"""The ``after`` term ``sph_solutal_buoyancy`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_scalar_transport import FRACTIONS, stepped


def test_solutal_buoyancy_after_step():
    start = np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()
    constants = dict(channel=1, diffusivity=.5, reference_concentration=.25, solutal_coefficient=.125,
                     gravity=(0., 0., -9.81))
    sim, plain = stepped(ns.ops.Use('sph_solutal_buoyancy', **constants), concentration=start)
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    shape = (2, 4)
    expected = ops.reference('sph_solutal_buoyancy')(
        fields['pos'], fields['vel'], fields['mass'], fields['valid'], fields['density'], start[..., 1],
        fields['support'][0], .5, fields['pair'], fields['pair_valid'], np.full(shape, .25, np.float32),
        fields['material_params'][..., 0], np.full(shape, .125, np.float32),
        np.broadcast_to(np.float32([0., 0., -9.81]), (2, 3)), np.zeros_like(fields['vel']), dt)
    assert not np.array_equal(expected['vel'], fields['vel'])
    actual = sim.solver('sph').read('pos', 'vel', 'concentration')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_array_equal(actual['vel'], expected['vel'])
    assert_array_equal(actual['concentration'][..., 1], expected['concentration'])
    assert_array_equal(actual['concentration'][..., 0], start[..., 0])
