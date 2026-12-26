"""The ``after`` term ``sph_open_enthalpy`` against the operator on the state the step left."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_open_boundary import PLANES, RATE, SAMPLES, check_births, vacant
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, FRACTIONS, cloud, stepped

ENTHALPY_SAMPLES = dict(SAMPLES, material_id=np.ones((2, 1, 2), np.int64),
                        heat_capacity=np.full((2, 1, 2), 3., np.float32),
                        concentration=np.full((2, 1, 2, 2), .25, np.float32))
PARTICLE = ('pos', 'vel', 'mass', 'valid', 'particle_id', 'temperature', 'material_id')
LEDGERS = ('concentration', 'cumulative_exchange', 'cumulative_heat')


def test_open_enthalpy_after_step():
    start = np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()
    inlets = dict(planes=PLANES, samples=ENTHALPY_SAMPLES, rate=RATE)
    sim, plain = stepped(ns.ops.Use('sph_open_enthalpy', heat_capacity=2.), inlets=inlets, concentration=start)
    solver = plain.solver('sph')
    state = solver.read(*PARTICLE)
    state.update(heat_capacity=np.full((2, 4), 2., np.float32), concentration=start,
                 cumulative_exchange=np.zeros_like(start), cumulative_heat=np.zeros((2, 4), np.float32))
    expected = ops.reference('sph_open_enthalpy')(
        state, PLANES, ENTHALPY_SAMPLES, RATE, solver.read('dt')['dt'], np.zeros((2, 1), np.float32),
        np.zeros((2, 1), np.int64), solver.read('next_id')['next_id'], history_fields=('cumulative_heat',))
    assert expected['removed'].any() and (expected['inlet'] >= 0).any()
    assert expected['enthalpy_out'].any() and expected['species_in'].any()
    actual = sim.solver('sph').read(*PARTICLE, *LEDGERS, 'next_id', 'inlet_budget', 'inlet_cursor')
    for name in (*PARTICLE, *LEDGERS):
        assert_array_equal(actual[name], expected['state'][name])
    assert_array_equal(actual['next_id'], expected['next_id'])
    assert_array_equal(actual['inlet_budget'], expected['budget'])
    assert_array_equal(actual['inlet_cursor'], expected['cursor'])


def test_open_enthalpy_fills_vacant_slots_over_two_steps():
    data = vacant()
    data.material_id[:, 3] = -1
    first_id = data.next_id.copy()[:, None]
    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=(ns.ops.Use('sph_open_enthalpy', heat_capacity=2.),),
                              inlets=dict(planes=PLANES, samples=ENTHALPY_SAMPLES, rate=RATE),
                              concentration=np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()))
    solver = sim.solver('sph')
    sim.step()
    assert check_births(solver, first_id).any()
    sim.step()
    born = check_births(solver, first_id)
    assert born[:, 3].all()
    assert_array_equal(solver.read('concentration')['concentration'][born], .25)


def test_open_terms_exclude_each_other():
    inlets = dict(planes=PLANES, samples=ENTHALPY_SAMPLES, rate=RATE)
    terms = ('sph_open_boundary', ns.ops.Use('sph_open_enthalpy', heat_capacity=2.))
    with pytest.raises(ValueError, match='same state'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=terms, inlets=inlets,
                                                                 concentration=np.broadcast_to(FRACTIONS, (2, 4, 2))))


def test_open_enthalpy_leaves_a_stray_particle_out():
    """A diverged particle in environment 0 neither fails the batch nor loses its slot or its ledgers."""
    from tests.sph.wiring.test_sph_open_boundary import check_stray, with_stray

    inlets = dict(planes=PLANES, samples=ENTHALPY_SAMPLES, rate=RATE)
    runs = []
    for stray in (False, True):
        data = vacant()
        data.material_id[:, 3] = -1
        sim = ns.Sim(XML, data.nenv, device='reference')
        sim.attach(ns.sph.Options(CONFIG, data, terms=(ns.ops.Use('sph_open_enthalpy', heat_capacity=2.),),
                                  inlets=inlets, concentration=np.broadcast_to(FRACTIONS, (2, 4, 2)).copy()))
        runs.append(with_stray(sim) if stray else sim)
    clean, sim = runs
    before = sim.solver('sph').read('pos', 'vel', 'mass', 'valid', 'particle_id', 'material_id', *LEDGERS)
    clean.step()
    sim.step()
    check_stray(clean, sim, (*PARTICLE, *LEDGERS, 'next_id', 'inlet_budget', 'inlet_cursor'), before)
