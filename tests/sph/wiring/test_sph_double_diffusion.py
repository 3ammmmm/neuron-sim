"""The ``after`` term ``sph_double_diffusion`` against the operator on the state the step left."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, FRACTIONS, stepped


def test_double_diffusion_after_step():
    start = np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()
    constants = dict(channel=0, heat_capacity=4., conductivity=.5, diffusivity=.25, reference_temperature=300.,
                     reference_concentration=.25, thermal_expansion=.001, solutal_contraction=.01,
                     gravity=(0., 0., -9.81))
    sim, plain = stepped(ns.ops.Use('sph_double_diffusion', **constants), concentration=start)
    state = plain.solver('sph').read('pos', 'vel', 'mass', 'valid', 'temperature', 'support', 'material_params', 'dt')
    shape = (2, 4)

    def full(value):
        return np.full(shape, value, np.float32)

    expected = ops.reference('sph_double_diffusion')(
        state['pos'], state['vel'], state['mass'], state['valid'], state['temperature'], start[..., 0], full(4.),
        full(.5), .25, state['material_params'][..., 0], full(300.), full(.25), full(.001), full(.01),
        np.broadcast_to(np.float32([0., 0., -9.81]), (2, 3)), np.zeros_like(state['vel']), state['support'][0],
        CONFIG.capacity, state['dt'], cumulative_heat=np.zeros(shape, np.float32),
        cumulative_exchange=np.zeros(shape, np.float32))
    assert not np.array_equal(expected['temperature'], state['temperature'])
    actual = sim.solver('sph').read('pos', 'vel', 'temperature', 'concentration', 'cumulative_heat',
                                    'cumulative_exchange')
    assert_array_equal(actual['pos'], state['pos'])
    assert_array_equal(actual['vel'], expected['vel'])
    assert_array_equal(actual['temperature'], expected['temperature'])
    assert_array_equal(actual['concentration'][..., 0], expected['concentration'])
    assert_array_equal(actual['concentration'][..., 1], start[..., 1])
    assert_array_equal(actual['cumulative_heat'], expected['cumulative_heat'])
    assert_array_equal(actual['cumulative_exchange'][..., 0], expected['cumulative_exchange'])
    assert not actual['cumulative_exchange'][..., 1].any()
