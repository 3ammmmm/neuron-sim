"""The ``after`` term ``sph_surface_evaporation`` against the operators on the frame the step left."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.mpm.thermal.mpm_phase_enthalpy.reference import _phase
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_heat_transport import CONFIG, _sim, _state
from tests.sph.wiring.test_sph_surface_exchange import surface

CONSTANTS = dict(specific_heat=4., latent_heat=50., ambient_temperature=290., relative_humidity=.25,
                 evaporation_coefficient=2.)


def test_surface_evaporation_after_step():
    sim, plain = _sim(ns.ops.Use('sph_surface_evaporation', **CONSTANTS)), _sim()
    sim.step()
    plain.step()
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    area = np.stack([surface(fields, env, dt[env], fields['temperature'][env:env + 1],
                             fields['mass'][env:env + 1] * 4., 290., 0., 0.)['area'][0] for env in range(len(dt))])
    expected = ops.reference('sph_surface_evaporation')(
        fields['vel'], fields['mass'], fields['temperature'], fields['valid'], area, 4., 50., 290., .25, 2., dt)
    assert expected['evaporated_mass'].sum() > 0
    actual = sim.solver('sph').read('mass', 'temperature', 'valid')
    assert_array_equal(actual['valid'], expected['valid'])
    for name in ('mass', 'temperature'):
        assert_allclose(actual[name], expected[name], rtol=1e-6, atol=1e-6, err_msg=name)


def test_evaporated_slot_holds_no_term_state():
    """A particle that evaporates completely leaves its slot with the vacant term state; the others keep theirs."""
    complete = dict(CONSTANTS, latent_heat=1e-3, evaporation_coefficient=1e9)
    names = ('enthalpy', 'conformation', 'history_material')
    sims = []
    for terms in ((ns.ops.Use('sph_surface_evaporation', **complete),), ()):
        data = _state()
        sim = ns.Sim(XML, data.nenv, device='reference')
        sim.attach(ns.sph.Options(CONFIG, data, terms=terms, conformation=True,
                                  enthalpy=np.broadcast_to(np.array([1., 2., 3., 4.], np.float32), (2, 4)).copy()))
        sim.step()
        sims.append(sim)
    sim, plain = sims
    before = plain.solver('sph').read('valid', *names)
    after = sim.solver('sph').read('valid', *names)
    emptied = before['valid'] & ~after['valid']
    assert emptied.any()
    for name in names:
        assert_array_equal(after[name][emptied], -1 if name == 'history_material' else 0, err_msg=name)
        assert_array_equal(after[name][after['valid']], before[name][after['valid']], err_msg=name)


# Fully liquid between 200 K and 250 K, insulating and without drag, so the phase term leaves the
# enthalpy and the velocities as evaporation left them.
PHASE = dict(specific_heat=4., solidus=200., liquidus=250., latent_heat=20., conductivity=0., solid_viscosity=0.,
             liquid_viscosity=0.)


def _expected(plain):
    """The evaporation operator on the frame ``plain`` left."""
    fields = frame(plain)
    dt = plain.solver('sph').read('dt')['dt']
    area = np.stack([surface(fields, env, dt[env], fields['temperature'][env:env + 1],
                             fields['mass'][env:env + 1] * 4., 290., 0., 0.)['area'][0] for env in range(len(dt))])
    return ops.reference('sph_surface_evaporation')(
        fields['vel'], fields['mass'], fields['temperature'], fields['valid'], area, 4., 50., 290., .25, 2., dt)


def _stepped(*term_sets, enthalpy):
    sims = []
    for terms in term_sets:
        data = _state()
        sim = ns.Sim(XML, data.nenv, device='reference')
        sim.attach(ns.sph.Options(CONFIG, data, terms=terms, enthalpy=enthalpy))
        sim.step()
        sims.append(sim)
    return sims


def test_evaporation_takes_its_heat_out_of_enthalpy():
    """The particle gives up the latent heat, then the vapour leaves with its share of the enthalpy.

    With ``H = m (c T + L f)`` the temperature recovered from the enthalpy is the cooled temperature the
    row writes, below the temperature before: evaporation cools the liquid it leaves.
    """
    data = _state()
    start = (data.mass * (4. * data.temperature + PHASE['latent_heat'])).astype(np.float32)
    evaporation = ns.ops.Use('sph_surface_evaporation', **CONSTANTS)
    phase = ns.ops.Use('sph_enthalpy_phase', **PHASE)
    both, alone, plain = _stepped((evaporation, phase), (evaporation,), (), enthalpy=start)
    expected = _expected(plain)
    before = plain.solver('sph').read('mass', 'temperature', 'enthalpy')
    after = alone.solver('sph').read('mass', 'temperature', 'valid', 'enthalpy')
    live = after['valid'] & (expected['evaporated_mass'] > 0)
    assert live.any()
    mass = before['mass'].astype(np.float64)
    assert_allclose(after['enthalpy'][after['valid']],
                    ((before['enthalpy'] - expected['latent_out']) * expected['mass'] / mass)[after['valid']],
                    rtol=1e-5)
    assert_array_equal(both.solver('sph').read('enthalpy')['enthalpy'], after['enthalpy'])
    capacity = after['mass'] * PHASE['specific_heat']
    recovered, fraction = _phase(after['enthalpy'], capacity, PHASE['solidus'], PHASE['liquidus'],
                                 after['mass'] * PHASE['latent_heat'])
    assert_allclose(fraction[after['valid']], 1)
    assert_allclose(recovered[live], after['temperature'][live], rtol=1e-5)
    assert (recovered[live] <= before['temperature'][live]).all()
    assert (recovered[live] < before['temperature'][live]).any()
    untouched = after['valid'] & ~live
    assert_array_equal(after['enthalpy'][untouched], before['enthalpy'][untouched])


def test_surface_evaporation_leaves_a_stray_particle_out():
    """A diverged particle in environment 0 neither fails the batch nor evaporates; environment 1 is unchanged."""
    from tests.sph.wiring.test_sph_open_boundary import check_stray, with_stray

    term = ns.ops.Use('sph_surface_evaporation', **CONSTANTS)
    clean, sim = _sim(term), with_stray(_sim(term))
    before = sim.solver('sph').read('mass', 'temperature', 'valid')
    clean.step()
    sim.step()
    check_stray(clean, sim, ('mass', 'temperature', 'valid', 'vel'), before)
