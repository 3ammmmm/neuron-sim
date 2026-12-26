"""``sim.tool('sph_split_merge', ...)`` against ``sph_split_merge`` called on the same SPH state.

Also defines ``attached`` and ``cloud``, the small SPH simulation the other tool tests of this
folder import.
"""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.core.sph_split_merge.reference import APPLIED
from neuron_sim.sph.wiring import _carry
from neuron_sim.sph.wiring.sph_restart import PER_PARTICLE
from neuron_sim.sph.wiring.sph_split_merge import FIELDS
from tests.runtime.test_step_extension_behaviour import XML

CONFIG = ns.sph.Config(4, 6)


def attached(config=CONFIG, nenv=2, dtype=np.float64):
    """A reference-device simulation with the SPH advance attached and no term switched on."""
    sim = ns.Sim(XML, nenv, device='reference', dtype=dtype)
    sim.attach(ns.sph.Options(config, ns.sph.state(config, nenv, dtype)))
    return sim


def cloud(sim):
    """Three particles on a line moving along +x, the last slot vacant; environment 1 is shifted in y."""
    solver = sim.solver('sph')
    state = solver.read('pos', 'valid', 'temperature')
    pos = np.zeros_like(state['pos'])
    pos[..., 0] = [0., .3, .6, 2.5]
    pos[1, :, 1] = .1
    vel = np.zeros_like(pos)
    vel[..., 0] = .5
    valid = state['valid'].copy()
    valid[:, 3] = False
    temperature = np.broadcast_to(np.array([300., 310., 320., 0.], pos.dtype), state['temperature'].shape).copy()
    solver.write(pos=pos, vel=vel, valid=valid, temperature=temperature)
    return solver.read()


def test_split_and_merge_are_written():
    sim = attached()
    cloud(sim)
    solver = sim.solver('sph')
    before = solver.read(*FIELDS, 'generation')
    ids = before['particle_id']
    request = np.array([[[ids[0, 0], -1]], [[ids[1, 1], ids[1, 2]]]])
    request_valid = np.ones((2, 1), bool)
    expected = ops.reference('sph_split_merge')(*(before[name] for name in FIELDS), request, request_valid)
    result = sim.tool('sph_split_merge', request=request, request_valid=request_valid)
    assert_array_equal(result['status'], [[APPLIED], [APPLIED]])
    after = solver.read(*FIELDS, 'generation')
    for name in FIELDS:
        assert_array_equal(after[name], expected[name])
        assert_array_equal(result[name], expected[name])
    fresh = expected['valid'] & (expected['particle_id'] != ids)
    assert fresh.any()
    assert_array_equal(after['generation'], np.where(fresh, 0, before['generation']))
    sim.step()
    assert np.isfinite(solver.read('pos')['pos'][solver.read('valid')['valid']]).all()


def test_term_state_follows_split_and_merge():
    """Enthalpy splits in the mass ratio and adds up; concentration is copied and mass-averaged; vacant slots hold 0."""
    nenv, dtype = 2, np.float64
    sim = ns.Sim(XML, nenv, device='reference', dtype=dtype)
    sim.attach(ns.sph.Options(CONFIG, ns.sph.state(CONFIG, nenv, dtype),
                              enthalpy=np.broadcast_to([10., 20., 30., 0.], (nenv, 4)).copy(),
                              concentration=np.broadcast_to([.2, .4, .8, 0.], (nenv, 4)).copy(), conformation=True))
    cloud(sim)
    solver = sim.solver('sph')
    solver.write(mass=np.broadcast_to(np.array([1., 1., 3., 1.]), (nenv, 4)).copy())
    before = solver.read(*FIELDS, 'enthalpy')
    ids = before['particle_id']
    request = np.array([[[ids[0, 0], -1]], [[ids[1, 1], ids[1, 2]]]])
    result = sim.tool('sph_split_merge', request=request, request_valid=np.ones((2, 1), bool))
    assert_array_equal(result['status'], [[APPLIED], [APPLIED]])
    after = solver.read('valid', 'mass', 'enthalpy', 'concentration', 'cumulative_heat', 'conformation',
                        'history_material')
    # Environment 0: slot 0 splits into slots 0 and 3 (the first free slot).
    assert_array_equal(after['valid'][0], [True, True, True, True])
    assert_array_equal(after['enthalpy'][0], [5., 20., 30., 5.])
    assert_array_equal(after['enthalpy'][0] / after['mass'][0], [10., 20., 10., 10.])
    assert_array_equal(after['concentration'][0, :, 0], [.2, .4, .8, .2])
    assert_array_equal(after['history_material'][0], 0)
    # Environment 1: the lower id survives the merge; the other slot is vacated.
    survivor, absorbed = (2, 1) if ids[1, 2] < ids[1, 1] else (1, 2)
    assert not after['valid'][1, absorbed]
    assert after['enthalpy'][1, survivor] == 50.
    np.testing.assert_allclose(after['concentration'][1, survivor, 0], (1 * .4 + 3 * .8) / 4)
    assert after['enthalpy'][1, absorbed] == after['concentration'][1, absorbed, 0] == 0
    assert after['history_material'][1, absorbed] == -1
    assert_array_equal(after['conformation'][1, absorbed], 0)
    present = after['valid']
    assert_array_equal(after['conformation'][present], np.broadcast_to(np.eye(3), (int(present.sum()), 3, 3)))
    for env in range(nenv):
        np.testing.assert_allclose(after['enthalpy'][env][after['valid'][env]].sum(),
                                   before['enthalpy'][env][before['valid'][env]].sum())
    assert_array_equal(after['cumulative_heat'], 0)



def test_merge_keeps_the_history_of_a_current_partner():
    """A merge of a fresh particle (history_material -1) with an older one keeps the older one's conformation."""
    nenv, dtype = 2, np.float64
    sim = ns.Sim(XML, nenv, device='reference', dtype=dtype)
    sim.attach(ns.sph.Options(CONFIG, ns.sph.state(CONFIG, nenv, dtype), conformation=True))
    cloud(sim)
    solver = sim.solver('sph')
    ids = solver.read('particle_id')['particle_id']
    survivor, absorbed = (2, 1) if ids[0, 2] < ids[0, 1] else (1, 2)
    mass = np.ones((nenv, 4))
    mass[:, absorbed] = 3.
    stretched = np.diag([2., 1., .5])
    conformation = np.broadcast_to(np.eye(3), (nenv, 4, 3, 3)).copy()
    conformation[:, absorbed] = stretched
    history = np.zeros((nenv, 4), np.int32)
    history[:, survivor] = -1
    solver.write(mass=mass, conformation=conformation, history_material=history)
    request = np.stack([np.stack([ids[env, 1], ids[env, 2]])[None] for env in range(nenv)])
    result = sim.tool('sph_split_merge', request=request, request_valid=np.ones((nenv, 1), bool))
    assert_array_equal(result['status'], [[APPLIED], [APPLIED]])
    after = solver.read('valid', 'conformation', 'history_material')
    assert not after['valid'][:, absorbed].any()
    # The stale side counts as the identity; the mix is labelled with the merge's material, not -1.
    expected = (1 * np.eye(3) + 3 * stretched) / 4
    for env in range(nenv):
        np.testing.assert_allclose(after['conformation'][env, survivor], expected)
    assert_array_equal(after['history_material'][:, survivor], 0)
    assert_array_equal(after['history_material'][:, absorbed], -1)

def test_every_per_particle_field_has_a_carry_rule():
    rules = (*_carry.EXTENSIVE, *_carry.PER_MASS, *_carry.TENSOR, *_carry.LABEL)
    assert sorted(rules) == sorted(PER_PARTICLE)
    assert set(_carry.NEWBORN) <= set(PER_PARTICLE)
