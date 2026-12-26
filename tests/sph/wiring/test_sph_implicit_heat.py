"""The ``after`` term ``sph_implicit_heat`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_heat_transport import _row, _sim


def test_implicit_heat_after_step():
    constants = dict(conductivity=.5, heat_capacity=2., fixed=False, boundary_heat_rate=0., iterations=4)
    sim, plain = _sim(ns.ops.Use('sph_implicit_heat', **constants)), _sim()
    sim.step()
    plain.step()
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    conduct = ops.reference('sph_implicit_heat')
    expected = np.empty_like(fields['temperature'])
    for env in range(len(expected)):
        row = _row(fields, env)
        shape = row['mass'].shape
        expected[env] = conduct(row['pos'], row['mass'], row['density'], row['temperature'],
                                np.full(shape, .5, np.float32), np.full(shape, 2., np.float32),
                                fields['support'][env], dt[env:env + 1], row['valid'], row['pair'],
                                row['pair_valid'], np.zeros(shape, bool), np.zeros(shape, np.float32),
                                4)['temperature'][0]
    assert not np.array_equal(expected, fields['temperature'])
    actual = sim.solver('sph').read('pos', 'temperature')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_allclose(actual['temperature'], expected, rtol=1e-6, atol=1e-5)
