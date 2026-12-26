"""The step variant ``pressure='hydrostatic'`` against ``sph_hydrostatic_balance`` on the frame the step starts from."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state
from tests.sph.wiring.test_sph_implicit_viscosity import close, groups, kicked, variant

GRAVITY = (0., 0., -9.8125)
SURFACE = (0., 0., .5)


def test_hydrostatic_balance_variant():
    actual, fields, plain = variant(state(), pressure='hydrostatic', gravity=GRAVITY, free_surface=SURFACE)

    def expected(group, radius):
        balance = ops.reference('sph_hydrostatic_balance')(
            group['pos'], group['vel'], group['mass'], group['valid'], group['density'], group['pressure'],
            group['material_params'][:, 0, 0], GRAVITY, SURFACE, radius, group['dt'])
        pos, vel, _ = kicked(group, group['viscous_force'], balance['acceleration'])
        return {'pos': pos, 'vel': vel}

    want = groups(fields, expected)
    assert not np.allclose(want['vel'], plain['vel'], rtol=0, atol=1e-7)
    close(actual, want)


def test_hydrostatic_balance_needs_one_rest_density():
    data = state()
    data.material_params[0, 0, 0] = 2.
    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, pressure='hydrostatic', free_surface=SURFACE))
    with pytest.raises(ValueError, match='one rest density'):
        sim.step()


def test_hydrostatic_balance_needs_free_surface():
    with pytest.raises(ValueError, match='free_surface'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, state(), pressure='hydrostatic'))


def test_hydrostatic_balance_steps_with_an_empty_environment():
    data = state()
    data.valid[1] = False
    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, pressure='hydrostatic', free_surface=SURFACE))
    before = sim.solver('sph').read('pos')['pos'].copy()
    sim.step()
    after = sim.solver('sph').read('pos')['pos']
    np.testing.assert_array_equal(after[1], 0)  # the step writes the vacant value to every invalid slot
    assert not np.array_equal(after[0], before[0])
