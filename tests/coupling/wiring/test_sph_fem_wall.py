"""sph_fem_wall as the step of the sph-fem link (``variant="sph_fem_wall"``), against the operator on the link's
arrays."""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.deformable.test_sph_fem_body import scene
from tests.coupling.wiring.test_mpm_cable_body import NENV
from tests.coupling.wiring.test_sph_fem_coupling import nodes

WALL = dict(surface_density=.5, smoothing_length=1., reference_density=1., pressure_coefficient=.5, viscosity=.125)


def arrays():
    case = scene(np.float32, NENV)
    return {**nodes(case), 'faces': case['faces'], 'weights': case['weights'], **WALL}


def test_sph_fem_wall_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'fem', **given), variant='sph_fem_wall'))
    sim.step()
    state = sim.solver('coupling').read()
    sph, fem = given['sph'], given['fem']
    expected = ops.reference('sph_fem_wall')(
        sph['position'], sph['velocity'], sph['mass'], sph['valid'], fem['position'], fem['velocity'],
        fem['inv_mass'], fem['fixed'], given['faces'], given['weights'], dt=np.float32(DT), **WALL)
    assert not np.array_equal(expected.vel, sph['velocity'])
    assert_allclose(state['sph_position'], expected.pos)
    assert_allclose(state['sph_velocity'], expected.vel)
    assert_allclose(state['fem_position'], expected.position)
    assert_allclose(state['fem_velocity'], expected.velocity)

