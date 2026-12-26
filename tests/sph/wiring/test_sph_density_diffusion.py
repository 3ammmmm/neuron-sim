"""The step variant ``density='diffusive'`` against ``sph_density_diffusion`` on the frame the step starts from."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state
from tests.sph.wiring.test_sph_density_reinit import corrected
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups


def test_density_diffusion_variant():
    actual, fields, plain = corrected(state(), density='diffusive', density_diffusivity=1.)

    def expected(group, radius):
        params = group['material_params']
        density = ops.reference('sph_density_diffusion')(
            group['pos'], group['mass'], group['density'], radius, 1., group['dt'], group['active'], group['pair'],
            group['pair_valid'])['density']
        pressure = ops.reference('sph_pressure')(density, params[..., 0], params[..., 1], group['active'],
                                                 eos='linear')
        return {'density': density, 'pressure': pressure}

    want = groups(fields, expected)
    assert not np.allclose(want['density'], fields['density'], rtol=0, atol=1e-6)
    assert not np.allclose(actual['vel'], plain, rtol=0, atol=1e-7)
    close({name: actual[name] for name in want}, want)


def test_density_diffusion_needs_a_diffusivity():
    with pytest.raises(ValueError, match='density_diffusivity'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), density='diffusive'))
