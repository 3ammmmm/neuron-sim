"""The step variant ``density='shepard'`` against ``sph_density_reinit`` on the frame the step starts from.

Also defines ``corrected`` and ``linked``, which the test of ``density='diffusive'`` imports.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, simulation, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups


def corrected(data, **options):
    """One step from ``data`` under the density variant ``options`` and one plain step.

    Returns the variant's ``density``, ``pressure`` and ``vel``, the frame the steps start from (with
    ``dt``) and the plain step's ``vel``.
    """
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(CONFIG, data, **options))
    fields = frame(sim)
    fields['dt'] = sim.solver('sph').read('dt')['dt']
    sim.step()
    plain = simulation(data)
    plain.step()
    return sim.solver('sph').read('density', 'pressure', 'vel'), fields, plain.solver('sph').read('vel')['vel']


def linked(pair, pair_valid, nparticle):
    """Directed ``(E, N, N)`` flags of the enabled pairs and of each particle with itself."""
    flags = np.zeros((len(pair), nparticle, nparticle), bool)
    flags[:, np.arange(nparticle), np.arange(nparticle)] = True
    for env, slot in zip(*np.nonzero(pair_valid), strict=True):
        first, second = pair[env, slot]
        flags[env, first, second] = flags[env, second, first] = True
    return flags


def test_density_reinit_variant():
    actual, fields, plain = corrected(state(), density='shepard', shepard_neighbors=2)

    def expected(group, radius):
        params = group['material_params']
        weight = ops.reference('sph_dual_support')(group['pos'], group['vel'], group['mass'], radius, params[..., 0],
                                                   params[..., 1], 0, 0, group['active'], eos='linear')['weight']
        weight = np.where(linked(group['pair'], group['pair_valid'], CONFIG.nparticle), weight, 0)
        result = ops.reference('sph_density_reinit')(
            group['mass'], group['density'], weight, group['active'], np.zeros_like(group['active']), True,
            params[..., 0], params[..., 1], min_neighbors=2, eos='linear')
        return {'density': result['density'], 'pressure': result['pressure']}

    want = groups(fields, expected)
    assert not np.allclose(want['density'], fields['density'], rtol=0, atol=1e-6)
    assert not np.allclose(actual['vel'], plain, rtol=0, atol=1e-7)
    close({name: actual[name] for name in want}, want)


def test_density_variants_need_the_shared_support():
    with pytest.raises(ValueError, match="support='particle'"):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), density='shepard',
                                                                 support='particle'))
