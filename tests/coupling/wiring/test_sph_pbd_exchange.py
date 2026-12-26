"""sph_pbd_exchange as the step of the sph-pbd link, against the operator on the link's arrays with the fluid-only
density and the particle-sample pairs the step forms."""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring import case
from tests.coupling.wiring.test_cloth_pbd_heat import NENV

BINDINGS = np.array([[0, 1, 2], [1, 3, 2]])
ENDPOINTS = np.array([[0, 1], [1, 3], [3, 2], [2, 0]])
SHARED = dict(smoothing_length=.6, reference_density=1., pressure_coefficient=2., viscosity=.1, iterations=2)


def arrays():
    """Six particles above a square of four PBD nodes, two triangle samples and four distance edges."""
    rng = np.random.default_rng(7)
    position = rng.uniform(0, 1, (NENV, 6, 3)).astype(np.float32)
    sph = dict(position=position, velocity=np.zeros_like(position), mass=np.full((NENV, 6), .02, np.float32),
               valid=np.ones((NENV, 6), bool))
    nodes = np.broadcast_to(np.float32([[0, 0, .5], [1, 0, .5], [0, 1, .5], [1, 1, .5]]), (NENV, 4, 3)).copy()
    pbd = dict(position=nodes, velocity=np.zeros_like(nodes), inv_mass=np.ones((NENV, 4), np.float32),
               valid=np.ones((NENV, 4), bool))
    return dict(sph=sph, pbd=pbd, bindings=BINDINGS,
                weights=np.broadcast_to(np.float32([1 / 3, 1 / 3, 1 / 3]), (NENV, 2, 3)).copy(),
                boundary_mass=np.full((NENV, 2), .05, np.float32), boundary_valid=np.ones((NENV, 2), bool),
                endpoints=ENDPOINTS, rest_length=np.ones((NENV, 4), np.float32),
                compliance=np.zeros((NENV, 4), np.float32), constraint_valid=np.ones((NENV, 4), bool), **SHARED)


def test_link_kinds():
    assert ns.coupling.Link('sph', 'pbd').joined
    link = ns.coupling.Link('pbd', 'sph', **arrays())
    assert not link.joined and link.pair == ('sph', 'pbd')


def test_sph_pbd_exchange_step():
    given = arrays()
    sim = Sim(case.XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'pbd', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    sph, pbd = given['sph'], given['pbd']
    _, _, density = ops.reference('sph_density')(sph['position'], sph['mass'], sph['valid'], .6)
    pair = np.stack(np.meshgrid(np.arange(6), np.arange(2), indexing='ij'), axis=-1).reshape(-1, 2)
    pair = np.broadcast_to(pair.astype(np.int32), (NENV, *pair.shape))
    expected = ops.reference('sph_pbd_exchange')(
        sph['position'], sph['velocity'], sph['mass'], density, sph['valid'], pbd['position'], pbd['velocity'],
        pbd['inv_mass'], pbd['valid'], BINDINGS, given['weights'], given['boundary_mass'], given['boundary_valid'],
        pair, np.ones((NENV, 12), bool), .6, 1., 2., .1, np.float32(case.DT), ENDPOINTS, given['rest_length'],
        given['compliance'], given['constraint_valid'], 2)
    assert np.any(expected['node_force'])
    assert_allclose(state['sph_position'], expected['pos'])
    assert_allclose(state['sph_velocity'], expected['vel'])
    assert_allclose(state['pbd_position'], expected['position'])
    assert_allclose(state['pbd_velocity'], expected['velocity'])
    assert_allclose(state['sph_density'], expected['density'])
    assert_allclose(state['pbd_node_force'], expected['node_force'])
