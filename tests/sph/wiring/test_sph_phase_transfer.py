"""The ``after`` term ``sph_phase_transfer`` against the operator on the state the step left."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, cloud, stepped

COMPONENTS = np.array([[.25, 0.], [0., .125], [.5, .25], [0., 0.]], np.float32)


def test_phase_transfer_after_step():
    start = np.broadcast_to(COMPONENTS, (2, 4, 2)).copy()
    partition = np.array([[1., 2.], [2., 1.]])
    constants = dict(component=0, saturation=1., partition=partition, rate=4.)
    sim, plain = stepped(ns.ops.Use('sph_phase_transfer', **constants), component_mass=start)
    state = plain.solver('sph').read('pos', 'material_id', 'mass', 'valid', 'support', 'dt')
    expected = ops.reference('sph_phase_transfer')(
        state['pos'], state['material_id'], state['mass'], start, np.ones((2, 4), np.float32), 0, partition,
        state['support'][0], 4., state['dt'], state['valid'])
    assert not np.array_equal(expected['component_mass'], start)
    actual = sim.solver('sph').read('component_mass')['component_mass']
    assert_array_equal(actual, expected['component_mass'])


def test_phase_transfer_needs_component_mass():
    with pytest.raises(ValueError, match='component_mass'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=('sph_phase_transfer',)))
