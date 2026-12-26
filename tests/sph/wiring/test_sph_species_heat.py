"""The ``after`` term ``sph_species_heat`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_scalar_transport import FRACTIONS, stepped


def test_species_heat_after_step():
    start = np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()
    specific_heat = np.array([4., 2.], np.float32)
    constants = dict(specific_heat=specific_heat, conductivity=.5, diffusivity=.25, fixed=False)
    sim, plain = stepped(ns.ops.Use('sph_species_heat', **constants), concentration=start)
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    shape = (2, 4)
    expected = ops.reference('sph_species_heat')(
        fields['pos'], fields['mass'], fields['density'], start, specific_heat, fields['temperature'],
        np.full(shape, .5, np.float32), fields['support'][0], .25, dt, fields['valid'], fields['pair'],
        fields['pair_valid'], np.zeros(shape, bool))
    assert not np.array_equal(expected['temperature'], fields['temperature'])
    actual = sim.solver('sph').read('pos', 'concentration', 'temperature')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_array_equal(actual['concentration'], expected['concentration'])
    assert_array_equal(actual['temperature'], expected['temperature'])
