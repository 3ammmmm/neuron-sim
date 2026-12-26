"""The step variant ``support='particle'`` against ``sph_dual_support`` on the frame the step starts from."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked, variant


def lengths():
    """The four-particle state with a different smoothing length per particle."""
    data = state()
    data.smoothing_length[:] = [.5, .375, .4375, .5]
    return data


def test_dual_support_variant():
    actual, fields, plain = variant(lengths(), support='particle')

    def expected(group, radius):
        params = group['material_params']
        dual = ops.reference('sph_dual_support')(
            group['pos'], group['vel'], group['mass'], group['smoothing_length'], params[..., 0], params[..., 1],
            group['external_force'], group['dt'], group['valid'], eos='linear')
        viscous = ops.reference('sph_viscosity')(
            group['pos'], group['vel'], group['mass'], dual['density'], radius, CONFIG.viscosity, group['active'],
            group['pair'], group['pair_valid'])[2]
        pos, vel, _ = kicked(group, dual['force'] + viscous)
        return {'pos': pos, 'vel': vel, 'density': dual['density']}

    want = groups(fields, expected)
    assert not np.allclose(want['vel'], plain['vel'], rtol=0, atol=1e-7)
    close(actual, want)


def test_dual_support_excludes_other_pressures():
    with pytest.raises(ValueError, match="support='particle'"):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), support='particle', pressure='dual'))
