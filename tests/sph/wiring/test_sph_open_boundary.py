"""The ``after`` term ``sph_open_boundary`` against the operator on the state the step left.

Also defines ``PLANES``, ``SAMPLES``, ``RATE`` and ``vacant``, the open-boundary case
``test_sph_open_enthalpy`` imports.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.core.sph_split_merge.reference import APPLIED
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_scalar_transport import CONFIG, cloud, stepped

PLANES = np.array([[1., 0., 0., .7]], np.float32)
SAMPLES = dict(pos=np.broadcast_to(np.array([[.5, .5, .5], [.375, .5, .5]], np.float32), (2, 1, 2, 3)).copy(),
               vel=np.zeros((2, 1, 2, 3), np.float32), mass=np.ones((2, 1, 2), np.float32),
               temperature=np.full((2, 1, 2), 320., np.float32))
RATE = 64.
PARTICLE = ('pos', 'vel', 'mass', 'valid', 'particle_id', 'temperature')


def vacant():
    """``cloud()`` with slot 3 vacant (identity -1, zero fields): births land in it from the second step on."""
    data = cloud()
    data.valid[:, 3] = False
    data.particle_id[:, 3] = data.generation[:, 3] = -1
    data.pos[:, 3] = data.vel[:, 3] = 0
    data.mass[:, 3] = data.temperature[:, 3] = 0
    return data


def check_births(solver, first_id):
    """Every present particle has a generation; every particle born from ``first_id`` on starts at 0."""
    state = solver.read('valid', 'particle_id', 'generation')
    valid = state['valid']
    assert (state['generation'][valid] >= 0).all()
    born = valid & (state['particle_id'] >= first_id)
    assert_array_equal(state['generation'][born], 0)
    return born


def test_open_boundary_after_step():
    inlets = dict(planes=PLANES, samples=SAMPLES, rate=RATE)
    sim, plain = stepped('sph_open_boundary', inlets=inlets)
    solver = plain.solver('sph')
    state = solver.read(*PARTICLE)
    expected = ops.reference('sph_open_boundary')(
        state, PLANES, SAMPLES, RATE, solver.read('dt')['dt'], np.zeros((2, 1), np.float32),
        np.zeros((2, 1), np.int64), solver.read('next_id')['next_id'])
    assert expected['removed'].any() and (expected['inlet'] >= 0).any()
    actual = sim.solver('sph').read(*PARTICLE, 'next_id', 'inlet_budget', 'inlet_cursor')
    for name in PARTICLE:
        assert_array_equal(actual[name], expected['state'][name])
    assert_array_equal(actual['next_id'], expected['next_id'])
    assert_array_equal(actual['inlet_budget'], expected['budget'])
    assert actual['inlet_cursor'].dtype == np.int32
    assert_array_equal(actual['inlet_cursor'], expected['cursor'])


def test_open_boundary_fills_vacant_slots_over_two_steps():
    data = vacant()
    first_id = data.next_id.copy()[:, None]
    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=('sph_open_boundary',),
                              inlets=dict(planes=PLANES, samples=SAMPLES, rate=RATE)))
    solver = sim.solver('sph')
    sim.step()
    assert check_births(solver, first_id).any()
    sim.step()
    born = check_births(solver, first_id)
    assert born[:, 3].all()
    assert solver.read('valid')['valid'].all()


def test_open_boundary_needs_inlets():
    with pytest.raises(ValueError, match='inlets'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(CONFIG, cloud(), terms=('sph_open_boundary',)))


def test_open_boundary_refuses_term_state_births_cannot_carry():
    inlets = dict(planes=PLANES, samples=SAMPLES, rate=RATE)
    for option in (dict(enthalpy=np.zeros((2, 4), np.float32)), dict(concentration=np.zeros((2, 4), np.float32)),
                   dict(component_mass=np.zeros((2, 4, 1), np.float32))):
        with pytest.raises(ValueError, match='creates particles'):
            ns.Sim(XML, 2, device='reference').attach(
                ns.sph.Options(CONFIG, cloud(), terms=('sph_open_boundary',), inlets=inlets, **option))


def test_births_start_with_a_fresh_conformation():
    data = vacant()
    first_id = data.next_id.copy()[:, None]
    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=('sph_open_boundary',),
                              conformation=np.full((2, 4, 3, 3), 2., np.float32),
                              inlets=dict(planes=PLANES, samples=SAMPLES, rate=RATE)))
    solver = sim.solver('sph')
    sim.step()
    sim.step()
    born = check_births(solver, first_id)
    assert born.any()
    state = solver.read('conformation', 'history_material')
    assert_array_equal(state['conformation'][born], np.broadcast_to(np.eye(3), (int(born.sum()), 3, 3)))
    assert_array_equal(state['history_material'][born], -1)


def test_births_and_emptied_slots_start_with_zero_crossings():
    """A born or emptied slot does not keep the box count of the particle that held it; survivors keep theirs."""
    data = vacant()
    data.crossings[:, :3] = 2
    first_id = data.next_id.copy()[:, None]
    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=('sph_open_boundary',),
                              inlets=dict(planes=PLANES, samples=SAMPLES, rate=RATE)))
    solver = sim.solver('sph')
    sim.step()
    sim.step()
    born = check_births(solver, first_id)
    assert born.any()
    state = solver.read('crossings', 'valid')
    assert_array_equal(state['crossings'][born], 0)
    assert_array_equal(state['crossings'][~state['valid']], 0)
    kept = state['valid'] & ~born
    assert_array_equal(state['crossings'][kept], 2)


def test_birth_in_a_merged_away_slot_takes_the_initial_material_and_length():
    """A slot that ``sph_split_merge`` emptied holds material -1 and zero length; a birth there does not keep them."""
    data = cloud()
    first = {name: getattr(data, name)[:, 0].copy() for name in ('material_id', 'smoothing_length', 'material_params')}
    sim = ns.Sim(XML, data.nenv, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=('sph_open_boundary',),
                              inlets=dict(planes=PLANES, samples=SAMPLES, rate=RATE)))
    solver = sim.solver('sph')
    before = solver.read('particle_id', 'valid')
    ids = before['particle_id']
    request = np.stack([ids[:, 0], ids[:, 1]], axis=-1)[:, None]
    result = sim.tool('sph_split_merge', request=request, request_valid=np.ones((2, 1), bool))
    assert_array_equal(result['status'], [[APPLIED], [APPLIED]])
    merged = solver.read('valid', 'material_id', 'smoothing_length', 'next_id')
    vacated = before['valid'] & ~merged['valid']
    assert vacated.sum(axis=1).tolist() == [1, 1]
    assert (merged['material_id'][vacated] == -1).all() and (merged['smoothing_length'][vacated] == 0).all()
    first_id = merged['next_id'].copy()[:, None]
    for _ in range(4):
        sim.step()
        if solver.read('valid')['valid'][vacated].all():
            break
    born = check_births(solver, first_id) & vacated
    assert_array_equal(born, vacated)
    state = solver.read('material_id', 'smoothing_length', 'material_params', 'particle_id')
    env = np.nonzero(born)[0]
    for name, value in first.items():
        assert_array_equal(state[name][born], value[env])
    assert (state['material_id'][born] >= 0).all() and (state['smoothing_length'][born] > 0).all()
    survivor = state['particle_id'][np.arange(2), np.where(vacated[:, 0], 1, 0)]
    again = np.stack([survivor, state['particle_id'][born]], axis=-1)[:, None]
    result = sim.tool('sph_split_merge', request=again, request_valid=np.ones((2, 1), bool))
    assert_array_equal(result['status'], [[APPLIED], [APPLIED]])


def test_inlets_into_an_empty_environment_need_every_birth_field():
    data = cloud()
    data.valid[1] = False
    data.particle_id[1] = data.generation[1] = -1
    with pytest.raises(ValueError, match='no valid particle'):
        ns.Sim(XML, 2, device='reference').attach(ns.sph.Options(
            CONFIG, data, terms=('sph_open_boundary',), inlets=dict(planes=PLANES, samples=SAMPLES, rate=RATE)))
    params = data.material_params.shape[-1]
    samples = dict(SAMPLES, smoothing_length=np.full((2, 1, 2), data.smoothing_length[0, 0], np.float32),
                   material_id=np.zeros((2, 1, 2), np.int64),
                   material_params=np.broadcast_to(data.material_params[0, 0], (2, 1, 2, params)).copy())
    sim = ns.Sim(XML, 2, device='reference')
    sim.attach(ns.sph.Options(CONFIG, data, terms=('sph_open_boundary',),
                              inlets=dict(planes=PLANES, samples=samples, rate=RATE)))
    sim.step()
    state = sim.solver('sph').read('valid', 'material_id', 'smoothing_length')
    assert state['valid'][1].any()
    assert (state['material_id'][state['valid']] >= 0).all() and (state['smoothing_length'][state['valid']] > 0).all()


def with_stray(sim, slot=(0, 1)):
    """Write a non-finite position into ``slot`` of the attached SPH state, as a diverged particle has; returns
    ``sim``. The step leaves such a particle out and carries its state unchanged."""
    solver = sim.solver('sph')
    pos = solver.read('pos')['pos']
    pos[slot] = np.nan
    solver.write(pos=pos)
    return sim


def check_stray(clean, sim, names, before, slot=(0, 1)):
    """Environment 1 of ``sim`` matches the clean run in ``names``; the stray ``slot`` keeps its state ``before``."""
    actual, expected = sim.solver('sph').read(*names), clean.solver('sph').read(*names)
    for name in names:
        assert_array_equal(actual[name][1], expected[name][1], err_msg=name)
    after = sim.solver('sph').read(*before)
    assert after['valid'][slot]
    for name, value in before.items():
        assert_array_equal(after[name][slot], value[slot], err_msg=name)


def test_open_boundary_leaves_a_stray_particle_out():
    """A diverged particle in environment 0 neither fails the batch nor loses its slot to a new particle."""
    inlets = dict(planes=PLANES, samples=SAMPLES, rate=RATE)
    runs = []
    for stray in (False, True):
        data = vacant()
        sim = ns.Sim(XML, data.nenv, device='reference')
        sim.attach(ns.sph.Options(CONFIG, data, terms=('sph_open_boundary',), inlets=inlets))
        runs.append(with_stray(sim) if stray else sim)
    clean, sim = runs
    before = sim.solver('sph').read('pos', 'vel', 'mass', 'valid', 'particle_id', 'generation')
    clean.step()
    sim.step()
    assert np.isnan(sim.solver('sph').read('pos')['pos'][0, 1]).all()
    check_stray(clean, sim, (*PARTICLE, 'generation', 'next_id', 'inlet_budget', 'inlet_cursor'), before)
