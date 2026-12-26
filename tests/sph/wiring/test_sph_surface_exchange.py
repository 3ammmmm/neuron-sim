"""The ``after`` term ``sph_surface_exchange`` against the operator on the frame the step left."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.sph.wiring.test_sph_heat_transport import _row, _sim

CONSTANTS = dict(ambient_temperature=280., convection_coefficient=10., emissivity=.5, heat_capacity=2.)


def surface(fields, env, dt, temperature, heat_capacity, ambient, convection, emissivity):
    """The operator on one environment of a frame without wall samples."""
    row = _row(fields, env)
    shape = row['mass'].shape
    return ops.reference('sph_surface_exchange')(
        row['pos'], row['mass'], row['density'], np.broadcast_to(np.asarray(temperature, np.float32), shape),
        np.broadcast_to(np.asarray(heat_capacity, np.float32), shape), row['valid'], np.zeros(shape, bool), row['pair'],
        row['pair_valid'], fields['support'][env], ambient, convection, emissivity, dt)


def test_surface_exchange_after_step():
    sim, plain = _sim(ns.ops.Use('sph_surface_exchange', **CONSTANTS)), _sim()
    sim.step()
    plain.step()
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    expected = np.stack([surface(fields, env, dt[env], fields['temperature'][env:env + 1], 2., 280., 10., .5)
                         ['temperature'][0] for env in range(len(dt))])
    assert not np.array_equal(expected, fields['temperature'])
    actual = sim.solver('sph').read('pos', 'temperature')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_allclose(actual['temperature'], expected, rtol=1e-6, atol=1e-5)
