"""The ``after`` term ``sph_tensor_conduction`` against the operator on the frame the step left."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, cloud, stepped

PRINCIPAL = np.broadcast_to(np.array([1., .5, .25], np.float32), (2, 4, 3)).copy()
ROTATION = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 4, 3, 3)).copy()


def test_tensor_conduction_after_step():
    sim, plain = stepped(ns.ops.Use('sph_tensor_conduction', heat_capacity=2.),
                         conductivity_tensor=(PRINCIPAL, ROTATION))
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    expected = ops.reference('sph_tensor_conduction')(
        fields['pos'], fields['mass'], fields['density'], fields['temperature'], PRINCIPAL, ROTATION,
        np.full((2, 4), 2., np.float32), fields['support'][0], dt, fields['valid'], fields['pair'],
        fields['pair_valid'])
    assert not np.array_equal(expected['temperature'], fields['temperature'])
    actual = sim.solver('sph').read('pos', 'temperature', 'principal', 'rotation')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_array_equal(actual['temperature'], expected['temperature'])
    assert_array_equal(actual['principal'], PRINCIPAL)
    assert_array_equal(actual['rotation'], ROTATION)


def test_tensor_conduction_needs_tensor():
    with pytest.raises(ValueError, match='conductivity_tensor'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=(
            ns.ops.Use('sph_tensor_conduction', heat_capacity=2.),)))
