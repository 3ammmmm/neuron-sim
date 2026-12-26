"""sph_fem_coupling as the step of the sph-fem link, against the operator on the link's arrays.

``nodes`` gives the particles and solid nodes of the single-tetrahedron case of the operator's unit test; the
other tests of links with SPH and FEM import it.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.deformable.test_sph_fem_body import scene
from tests.coupling.wiring.test_mpm_cable_body import NENV

MESH = ('reference', 'tets', 'faces', 'weights', 'boundary_mass', 'smoothing_length', 'reference_density',
        'pressure_coefficient', 'viscosity')


def nodes(case):
    """The particle set and the solid nodes of ``case`` as the link takes them."""
    return dict(sph=dict(position=case['pos'], velocity=case['vel'], mass=case['mass'], valid=case['valid']),
                fem=dict(position=case['position'], velocity=case['velocity'], inv_mass=case['inv_mass'],
                         fixed=case['fixed']))


def arrays():
    case = scene(np.float32, NENV)
    return {**nodes(case), **{name: case[name] for name in MESH}}


def test_link_kinds():
    assert ns.coupling.Link('sph', 'fem').joined
    link = ns.coupling.Link('fem', 'sph', **arrays())
    assert not link.joined and link.pair == ('sph', 'fem')


def test_sph_fem_coupling_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'fem', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    sph, fem = given['sph'], given['fem']
    expected = ops.reference('sph_fem_coupling')(
        sph['position'], sph['velocity'], sph['mass'], sph['valid'], given['reference'], given['tets'],
        fem['position'], fem['velocity'], fem['inv_mass'], fem['fixed'], given['faces'], given['weights'],
        given['boundary_mass'], given['smoothing_length'], given['reference_density'],
        given['pressure_coefficient'], given['viscosity'], np.float32(DT))
    assert not np.array_equal(expected['position'], fem['position'])
    assert_allclose(state['sph_position'], expected['pos'])
    assert_allclose(state['sph_velocity'], expected['vel'])
    assert_allclose(state['fem_position'], expected['position'])
    assert_allclose(state['fem_velocity'], expected['velocity'])
