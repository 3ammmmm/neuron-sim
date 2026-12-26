"""The ``after`` term ``sph_volume_sources`` against the operator on the state the step left."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.boundary.sph_volume_sources.reference import _volume_sources
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_periodic_step import BOX, box_state
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, FRACTIONS, cloud, stepped

SOURCES = dict(source_pos=np.full((2, 1, 3), [.5, .5, .25], np.float32), mass_rate=np.array([[2.], [-8.]], np.float32),
               source_temperature=np.full((2, 1), 350., np.float32), source_specific_heat=np.full((2, 1), 2., np.float32))


def test_volume_sources_after_step():
    sim, plain = stepped(ns.ops.Use('sph_volume_sources', heat_capacity=2., min_mass=0.), sources=SOURCES)
    state = plain.solver('sph').read('pos', 'vel', 'mass', 'temperature', 'valid', 'support', 'dt')
    expected = ops.reference('sph_volume_sources')(
        state['pos'], state['vel'], state['mass'], state['temperature'], np.full((2, 4), 2., np.float32),
        state['valid'], SOURCES['source_pos'], SOURCES['mass_rate'], np.zeros((2, 1, 3), np.float32),
        SOURCES['source_temperature'], SOURCES['source_specific_heat'], np.ones((2, 1), bool),
        np.broadcast_to(state['support'][:, None], (2, 1)), state['dt'], min_mass=np.zeros((2, 4), np.float32))
    assert expected['applied_mass'][0, 0] > 0 > expected['applied_mass'][1, 0]
    actual = sim.solver('sph').read('pos', 'vel', 'mass', 'temperature', 'valid', 'source_applied_mass')
    assert_array_equal(actual['pos'], state['pos'])
    for name in ('vel', 'mass', 'temperature'):
        assert_array_equal(actual[name], expected[name])
    assert_array_equal(actual['valid'], state['valid'] & (expected['mass'] > 0))
    assert_array_equal(actual['source_applied_mass'], expected['applied_mass'])


def test_volume_sources_need_sources():
    with pytest.raises(ValueError, match='sources'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=(
            ns.ops.Use('sph_volume_sources', heat_capacity=2., min_mass=0.),)))


def test_drained_slot_holds_no_term_state():
    """A particle a sink drains to zero mass leaves its slot with the vacant term state; the others keep theirs."""
    data = cloud()
    data.support[:] = .4
    sources = dict(source_pos=np.broadcast_to(data.pos[:, :1], (2, 1, 3)).copy(),
                   mass_rate=np.full((2, 1), -1e3, np.float32), source_temperature=np.full((2, 1), 300., np.float32),
                   source_specific_heat=np.full((2, 1), 2., np.float32))
    enthalpy = np.broadcast_to(np.array([1., 2., 3., 4.], np.float32), (2, 4)).copy()
    sim, plain = stepped(ns.ops.Use('sph_volume_sources', heat_capacity=2., min_mass=0.), data=data, sources=sources,
                         enthalpy=enthalpy, concentration=np.broadcast_to(FRACTIONS, (2, 4, 2)).copy(),
                         conformation=True)
    names = ('enthalpy', 'concentration', 'cumulative_heat', 'cumulative_exchange', 'conformation',
             'history_material')
    after = sim.solver('sph').read('valid', *names)
    kept = plain.solver('sph').read(*names)
    # Only particle 0 lies within the support of the sink placed on it.
    assert not after['valid'][:, 0].any() and after['valid'][:, 1:].all()
    for name in names:
        assert_array_equal(after[name][:, 0], -1 if name == 'history_material' else 0, err_msg=name)
        assert_array_equal(after[name][:, 1:], kept[name][:, 1:], err_msg=name)


def test_volume_sources_take_minimum_images_in_the_periodic_box():
    """Under advance='periodic' a source near a face also feeds the particles across it."""
    data = box_state()
    sources = dict(source_pos=np.full((2, 1, 3), [.46875, 0., 0.], np.float32),
                   mass_rate=np.full((2, 1), 2., np.float32), source_temperature=np.full((2, 1), 350., np.float32),
                   source_specific_heat=np.full((2, 1), 2., np.float32))
    term = ns.ops.Use('sph_volume_sources', heat_capacity=2., min_mass=0.)
    sims = []
    for terms in ((term,), ()):
        sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
        sim.attach(ns.sph.Options(BOX, data, terms=terms, advance='periodic', sources=sources))
        sim.step()
        sims.append(sim)
    sim, plain = sims
    state = plain.solver('sph').read('pos', 'vel', 'mass', 'temperature', 'valid', 'support', 'dt')
    arguments = (state['pos'], state['vel'], state['mass'], state['temperature'], np.full((2, 4), 2., np.float32),
                 state['valid'], sources['source_pos'], sources['mass_rate'], np.zeros((2, 1, 3), np.float32),
                 sources['source_temperature'], sources['source_specific_heat'], np.ones((2, 1), bool),
                 np.broadcast_to(state['support'][:, None], (2, 1)), state['dt'])
    floor = np.zeros((2, 4), np.float32)
    expected = _volume_sources(*arguments, min_mass=floor, box=(BOX.box_size, BOX.periodic))
    flat = ops.reference('sph_volume_sources')(*arguments, min_mass=floor)
    # Particle 1 sits just across the lower x face from the source.
    assert (expected['weight'][:, 0, 1] > 0).all() and (flat['weight'][:, 0, 1] == 0).all()
    actual = sim.solver('sph').read('vel', 'mass', 'temperature', 'source_applied_mass')
    for name in ('vel', 'mass', 'temperature'):
        assert_array_equal(actual[name], expected[name], err_msg=name)
    assert_array_equal(actual['source_applied_mass'], expected['applied_mass'])


def _transfers(plain, sources):
    """The operator's result on the state ``plain`` left, with the sources of ``sources``."""
    state = plain.solver('sph').read('pos', 'vel', 'mass', 'temperature', 'valid', 'support', 'dt')
    return state, ops.reference('sph_volume_sources')(
        state['pos'], state['vel'], state['mass'], state['temperature'], np.full((2, 4), 2., np.float32),
        state['valid'], sources['source_pos'], sources['mass_rate'], np.zeros((2, 1, 3), np.float32),
        sources['source_temperature'], sources['source_specific_heat'], np.ones((2, 1), bool),
        np.broadcast_to(state['support'][:, None], (2, 1)), state['dt'], min_mass=np.zeros((2, 4), np.float32))


@pytest.mark.parametrize('latent', [0., 10.])
def test_term_state_follows_sources_and_sinks(latent):
    """Injected fluid carries no species and brings its heat; a sink takes fluid in the particle's state.

    Environment 0 injects, environment 1 drains. The species mass ``c * m`` is conserved under the
    injection and leaves in proportion to the drained mass; ``enthalpy`` gains the heat the operator
    books (plus ``source_latent_heat`` per kg); a sink keeps the enthalpy per unit mass.
    """
    data = cloud()
    capacity = np.full((2, 4), 2., np.float32)
    enthalpy = (capacity * data.temperature).astype(np.float32)
    component = np.broadcast_to(np.array([1., 2., 3., 4.], np.float32)[:, None], (2, 4, 1)).copy()
    term = ns.ops.Use('sph_volume_sources', heat_capacity=2., min_mass=0., source_latent_heat=latent)
    sim, plain = stepped(term, sources=SOURCES, enthalpy=enthalpy, component_mass=component,
                         concentration=np.broadcast_to(FRACTIONS, (2, 4, 2)).copy())
    names = ('mass', 'concentration', 'enthalpy', 'component_mass', 'cumulative_exchange')
    before = plain.solver('sph').read(*names)
    after = sim.solver('sph').read(*names)
    state, expected = _transfers(plain, SOURCES)
    transfer = expected['transfer'].astype(np.float64)
    gained, lost = np.maximum(transfer, 0).sum(1), -np.minimum(transfer, 0).sum(1)
    assert gained[0].sum() > 0 and lost[0].sum() == 0 and lost[1].sum() > 0 and gained[1].sum() == 0
    mass = before['mass'].astype(np.float64)
    kept = (mass - lost) / mass
    species = after['concentration'] * after['mass'][..., None]
    assert_allclose(species, before['concentration'] * (mass - lost)[..., None], rtol=1e-5, atol=1e-7)
    assert_allclose(species[0].sum(0), (before['concentration'] * mass[..., None])[0].sum(0), rtol=1e-5)
    heat = gained * (2. * 350. + latent)
    assert_allclose(after['enthalpy'], before['enthalpy'] * kept + heat, rtol=1e-5, atol=1e-4)
    assert_allclose(after['enthalpy'][0].sum() - before['enthalpy'][0].sum(),
                    expected['heat'][0].sum() + latent * expected['applied_mass'][0].sum(), rtol=1e-4)
    for name in ('component_mass', 'cumulative_exchange'):
        assert_allclose(after[name], before[name] * kept[..., None], rtol=1e-5, atol=1e-7, err_msg=name)
    drained = (lost[1] > 0) & (after['mass'][1] > 0)
    assert drained.any()
    assert_allclose((after['enthalpy'] / after['mass'])[1, drained], (before['enthalpy'] / mass)[1, drained],
                    rtol=1e-5)
    assert_allclose(after['concentration'][1], before['concentration'][1], rtol=1e-6)


def test_term_state_untouched_without_transfer():
    """Particles outside every source keep their term state bit for bit."""
    sources = dict(SOURCES, source_pos=np.full((2, 1, 3), 50., np.float32))
    enthalpy = np.broadcast_to(np.array([1., 2., 3., 4.], np.float32), (2, 4)).copy()
    sim, plain = stepped(ns.ops.Use('sph_volume_sources', heat_capacity=2., min_mass=0.), sources=sources,
                         enthalpy=enthalpy, concentration=np.broadcast_to(FRACTIONS, (2, 4, 2)).copy())
    for name in ('enthalpy', 'concentration'):
        assert_array_equal(sim.solver('sph').read(name)[name], plain.solver('sph').read(name)[name], err_msg=name)
