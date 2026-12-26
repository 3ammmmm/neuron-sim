"""sph_mpm_body as the step of the sph-mpm-rigid link, against the operator on the link's arrays.

The boundary samples on the body are switched off here, so the particles and the material points exchange only
drag through the grid, do not depend on the bodies and put no load on them.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_mpm_cable_body import NENV
from tests.coupling.wiring.test_sph_cable_body import bodies

GRID = dict(origin=np.zeros(3, np.float32), spacing=1., grid_shape=(3, 3, 3), smoothing_length=1.,
            reference_density=1., pressure_coefficient=.125, viscosity=.25, drag=100.)


def arrays():
    """Two particles and two material points sharing grid cells, and one switched-off sample on model body 1."""
    def batch(value, dtype=np.float32):
        return np.repeat(np.asarray(value, dtype)[None], NENV, axis=0)

    sph = dict(position=batch([[.625, .5, .5], [1.125, .625, .5]]), velocity=batch([[.875, .25, .125],
                                                                                    [.375, -.125, .25]]),
               mass=batch([1, .75]), valid=batch([True, True], bool))
    mpm = dict(position=batch([[.5, .5, .5], [.25, .75, .625]]), velocity=batch([[-.75, .25, -.25],
                                                                                 [-.5, -.125, .25]]),
               mass=batch([1.25, .5]), valid=batch([True, True], bool))
    return dict(sph=sph, mpm=mpm, body_id=batch([1], np.int32), boundary_local=batch([[0, .375, 0]]),
                boundary_mass=batch([1]), normal_local=batch([[1, 0, 0]]), boundary_valid=batch([False], bool),
                **GRID)


def test_link_kinds():
    link = ns.coupling.Link('mpm', 'rigid', 'sph', **arrays())
    assert not link.joined and link.pair == ('sph', 'mpm', 'rigid')


def test_sph_mpm_body_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'mpm', 'rigid', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    sph, mpm = given['sph'], given['mpm']
    parameters = {name: value for name, value in given.items() if name not in ('sph', 'mpm')}
    rigid = bodies(sim._model.nbody)
    expected = ops.reference('sph_mpm_body')(
        sph['position'], sph['velocity'], sph['mass'], sph['valid'], mpm['position'], mpm['velocity'], mpm['mass'],
        mpm['valid'], dt=np.float32(DT), xpos=rigid['xpos'], xquat=rigid['xquat'], velocity=rigid['body_velocity'],
        omega=rigid['omega'], body_mass=rigid['body_mass'], inertia=rigid['inertia'], **parameters)
    assert not np.array_equal(expected['mpm_vel'], mpm['velocity'])
    assert_allclose(state['sph_position'], expected['sph_pos'])
    assert_allclose(state['sph_velocity'], expected['sph_vel'])
    assert_allclose(state['mpm_position'], expected['mpm_pos'])
    assert_allclose(state['mpm_velocity'], expected['mpm_vel'])
    assert not state['qfrc_coupling'].any()
