"""mpm_cable_body as the step of the mpm-cable-rigid link, against the operator on the link's arrays.

The cable hangs on no body here, so the particles and the cable do not depend on the bodies and the link puts
no load on them.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML

NENV = 2
GRID = dict(origin=np.zeros(3, np.float32), spacing=np.float32(.5), grid_shape=(3, 3, 3))


def arrays():
    """Four particles and a four-node cable with one fixed end inside a 3x3x3 grid, and the operator's arrays."""
    rng = np.random.default_rng(29)
    mpm = dict(position=rng.uniform(.25, .75, (NENV, 4, 3)).astype(np.float32),
               velocity=rng.uniform(-.5, .5, (NENV, 4, 3)).astype(np.float32),
               mass=np.ones((NENV, 4), np.float32), valid=np.ones((NENV, 4), bool))
    cable = dict(position=np.broadcast_to(np.array([[.2, .5, .5], [.4, .5, .5], [.6, .5, .5], [.8, .5, .5]],
                                                   np.float32), (NENV, 4, 3)).copy(),
                 velocity=rng.uniform(-.5, .5, (NENV, 4, 3)).astype(np.float32),
                 inv_mass=np.ones((NENV, 4), np.float32), fixed=np.zeros((NENV, 4), bool))
    cable['fixed'][:, 0] = True
    return dict(mpm=mpm, cable=cable, **GRID, edges=np.array([[0, 1], [1, 2], [2, 3]]),
                rest_length=np.float32(.2), stiffness=4., damping=.25, sample_edge=np.array([0, 1, 2]),
                coordinate=np.float32(.5), axial_gain=.5, transverse_gain=.25, body_id=np.full(4, -1),
                anchor=np.zeros(3, np.float32))


def test_link_kinds():
    link = ns.coupling.Link('rigid', 'cable', 'mpm', **arrays())
    assert not link.joined and link.pair == ('mpm', 'cable', 'rigid')


def test_mpm_cable_body_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('mpm', 'cable', 'rigid', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    mpm, cable = given['mpm'], given['cable']
    nbody = sim._model.nbody
    bodies = dict(xpos=np.zeros((NENV, nbody, 3), np.float32),
                  xquat=np.tile(np.float32([1, 0, 0, 0]), (NENV, nbody, 1)),
                  body_velocity=np.zeros((NENV, nbody, 3), np.float32), omega=np.zeros((NENV, nbody, 3), np.float32),
                  body_mass=np.zeros(nbody, np.float32), inertia=np.zeros((nbody, 3, 3), np.float32))
    parameters = {name: given[name] for name in ('edges', 'rest_length', 'stiffness', 'damping', 'sample_edge',
                                                 'coordinate', 'axial_gain', 'transverse_gain', 'body_id', 'anchor')}
    expected = ops.reference('mpm_cable_body')(
        mpm['position'], mpm['mass'], mpm['velocity'], mpm['valid'], GRID['origin'], GRID['spacing'],
        GRID['grid_shape'], np.float32(DT), cable_position=cable['position'], cable_velocity=cable['velocity'],
        inv_mass=cable['inv_mass'], fixed=cable['fixed'], **bodies, **parameters)
    assert not np.array_equal(expected.particle_velocity, mpm['velocity'])
    assert_allclose(state['mpm_position'], expected.particle_position)
    assert_allclose(state['mpm_velocity'], expected.particle_velocity)
    assert_allclose(state['cable_position'], expected.cable.position)
    assert_allclose(state['cable_velocity'], expected.cable.velocity)
    assert not state['qfrc_coupling'].any()
