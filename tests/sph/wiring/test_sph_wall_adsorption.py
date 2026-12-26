"""The ``after`` term ``sph_wall_adsorption`` against the operator on the state the step left."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.sph.wiring.test_sph_scalar_transport import FRACTIONS, cloud, stepped

WALLED = ns.sph.Config(4, 6, nboundary=2, nwall=1)


def test_wall_adsorption_after_step():
    data = cloud(WALLED)
    data.boundary_pos[:] = [[.25, .25, 0.], [.75, .75, 0.]]
    data.boundary_mass[:] = 1.
    data.boundary_valid[:] = True
    data.wall_id[:] = 0
    start = np.broadcast_to(FRACTIONS[:, 0], (2, 4)).copy()
    constants = dict(channel=0, capacity=.5, adsorption_rate=2., desorption_rate=.5)
    sim, plain = stepped(ns.ops.Use('sph_wall_adsorption', **constants), data=data, config=WALLED,
                         concentration=start, wall_inventory=np.zeros((2, 1), np.float32))
    state = plain.solver('sph').read('pos', 'mass', 'valid', 'support', 'dt', 'boundary_pos', 'boundary_valid',
                                     'wall_id')
    expected = ops.reference('sph_wall_adsorption')(
        state['pos'], state['mass'], start, state['valid'], state['boundary_pos'], state['boundary_valid'],
        state['wall_id'], np.zeros((2, 1), np.float32), np.full((2, 1), .5, np.float32), state['support'][0], 2.,
        .5, state['dt'])
    assert expected['inventory'].any()
    actual = sim.solver('sph').read('concentration', 'wall_inventory')
    assert actual['concentration'].shape == (2, 4, 1)
    assert_array_equal(actual['concentration'][..., 0], expected['concentration'])
    assert_array_equal(actual['wall_inventory'], expected['inventory'])
