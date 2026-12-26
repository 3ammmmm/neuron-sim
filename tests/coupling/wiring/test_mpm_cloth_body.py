"""mpm_cloth_body as the step of the mpm-cloth-rigid link, against the operator on the link's arrays.

The attachment is switched off here, so the particles and the cloth do not depend on the bodies and the link
puts no load on them.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_mpm_cable_body import GRID, NENV


def arrays():
    """Four particles and a four-node cloth inside a 3x3x3 grid, two samples and one inactive attachment."""
    rng = np.random.default_rng(31)
    mpm = dict(position=rng.uniform(.25, .75, (NENV, 4, 3)).astype(np.float32),
               velocity=rng.uniform(-.5, .5, (NENV, 4, 3)).astype(np.float32),
               mass=np.ones((NENV, 4), np.float32), valid=np.ones((NENV, 4), bool))
    cloth = dict(position=np.broadcast_to(np.array([[.3, .3, .5], [.7, .3, .5], [.3, .7, .5], [.7, .7, .5]],
                                                   np.float32), (NENV, 4, 3)).copy(),
                 velocity=rng.uniform(-.5, .5, (NENV, 4, 3)).astype(np.float32),
                 mass=np.ones((NENV, 4), np.float32), fixed=np.zeros((NENV, 4), bool))
    return dict(mpm=mpm, cloth=cloth, **GRID, face=np.array([[0, 1, 2], [1, 3, 2]]), sample_face=np.array([0, 1]),
                barycentric=np.full((2, 3), 1 / 3, np.float32), friction=.5, bindings=np.array([[0, 1, 2, 1]]),
                weights=np.full((1, 3), 1 / 3, np.float32), local_offset=np.zeros(3, np.float32), stiffness=4.,
                damping=.25, active=np.zeros((NENV, 1), bool))


def test_link_kinds():
    link = ns.coupling.Link('cloth', 'rigid', 'mpm', **arrays())
    assert not link.joined and link.pair == ('mpm', 'cloth', 'rigid')


def test_mpm_cloth_body_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('mpm', 'cloth', 'rigid', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    mpm, cloth = given['mpm'], given['cloth']
    nbody = sim._model.nbody
    expected = ops.reference('mpm_cloth_body')(
        mpm['position'], mpm['mass'], mpm['velocity'], mpm['valid'], GRID['origin'], GRID['spacing'],
        GRID['grid_shape'], cloth['position'], cloth['velocity'], cloth['mass'], given['face'], given['sample_face'],
        given['barycentric'], .5, np.zeros((NENV, nbody, 3), np.float32),
        np.tile(np.float32([1, 0, 0, 0]), (NENV, nbody, 1)), np.zeros((NENV, nbody, 3), np.float32),
        np.zeros((NENV, nbody, 3), np.float32), np.zeros(nbody, np.float32), np.zeros((nbody, 3, 3), np.float32),
        given['bindings'], given['weights'], given['local_offset'], 4., .25, np.float32(DT), fixed=cloth['fixed'],
        active=given['active'])
    assert not np.array_equal(expected.particle_velocity, mpm['velocity'])
    assert_allclose(state['mpm_position'], expected.particle_position)
    assert_allclose(state['mpm_velocity'], expected.particle_velocity)
    assert_allclose(state['cloth_position'], expected.cloth.position)
    assert_allclose(state['cloth_velocity'], expected.cloth.velocity)
    assert not state['qfrc_coupling'].any()
