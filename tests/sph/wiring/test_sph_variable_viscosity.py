"""The step variant ``viscosity_model='variable'`` against ``sph_variable_viscosity`` on the starting frame."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked, variant


def test_variable_viscosity_variant():
    actual, fields, plain = variant(state(), viscosity_model='variable', shear_slope=.0625, viscosity_bounds=(0., 1.))

    def expected(group, radius):
        varied = ops.reference('sph_variable_viscosity')(
            group['pos'], group['vel'], group['mass'], group['density'], radius, CONFIG.viscosity, .0625, 0., 1.,
            group['dt'], group['valid'], group['pair'], group['pair_valid'])
        pos, vel, _ = kicked(group, group['pressure_force'] + varied['force'])
        return {'pos': pos, 'vel': vel}

    want = groups(fields, expected)
    assert not np.allclose(want['vel'], plain['vel'], rtol=0, atol=1e-7)
    close(actual, want)


def test_variable_viscosity_needs_bounds():
    with pytest.raises(ValueError, match='viscosity_bounds'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), viscosity_model='variable'))
