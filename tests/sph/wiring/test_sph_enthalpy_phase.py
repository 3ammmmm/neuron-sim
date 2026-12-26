"""The ``after`` term ``sph_enthalpy_phase`` against the operator on the frame the step left."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, cloud, stepped

MATERIAL = dict(specific_heat=2., solidus=300., liquidus=306., latent_heat=4., conductivity=.5, solid_viscosity=1.,
                liquid_viscosity=.125)


def test_enthalpy_phase_after_step():
    data = cloud()
    start = (2. * data.mass * data.temperature).astype(np.float32)
    sim, plain = stepped(ns.ops.Use('sph_enthalpy_phase', **MATERIAL), enthalpy=start)
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    expected = ops.reference('sph_enthalpy_phase')(
        fields['pos'], fields['vel'], fields['mass'], fields['density'], start, *MATERIAL.values(),
        fields['support'][0], dt, fields['valid'], fields['pair'], fields['pair_valid'])
    assert not np.array_equal(expected['enthalpy'], start)
    assert not np.array_equal(expected['vel'], fields['vel'])
    actual = sim.solver('sph').read('pos', 'vel', 'enthalpy')
    assert_array_equal(actual['pos'], fields['pos'])
    assert_array_equal(actual['vel'], expected['vel'])
    assert_array_equal(actual['enthalpy'], expected['enthalpy'])


def test_enthalpy_phase_needs_enthalpy():
    with pytest.raises(ValueError, match='enthalpy'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=(
            ns.ops.Use('sph_enthalpy_phase', **MATERIAL),)))
