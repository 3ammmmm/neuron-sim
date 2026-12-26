"""sph_fem_body as the step of the sph-fem-rigid link, against the operator on the link's arrays.

The links to the body are switched off here, so the particles and the solid nodes do not depend on the bodies and
the link puts no load on them.
"""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.deformable.test_sph_fem_body import scene
from tests.coupling.wiring.test_mpm_cable_body import NENV
from tests.coupling.wiring.test_sph_cable_body import bodies
from tests.coupling.wiring.test_sph_fem_coupling import MESH, nodes

LINKS = ('points', 'candidates', 'local_anchor', 'stiffness', 'damping')


def arrays():
    """The single-tetrahedron case with its two links on model body 1, switched off."""
    case = scene(np.float32, NENV)
    return {**nodes(case), **{name: case[name] for name in (*MESH, *LINKS)}, 'body_id': np.array([1, 1]),
            'active': np.zeros((NENV, 2), bool)}


def test_link_kinds():
    link = ns.coupling.Link('rigid', 'fem', 'sph', **arrays())
    assert not link.joined and link.pair == ('sph', 'fem', 'rigid')


def test_sph_fem_body_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'fem', 'rigid', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    sph, fem = given['sph'], given['fem']
    parameters = {name: value for name, value in given.items() if name not in ('sph', 'fem')}
    expected = ops.reference('sph_fem_body')(
        pos=sph['position'], vel=sph['velocity'], mass=sph['mass'], valid=sph['valid'], position=fem['position'],
        velocity=fem['velocity'], inv_mass=fem['inv_mass'], fixed=fem['fixed'], dt=np.float32(DT),
        **bodies(sim._model.nbody), **parameters)
    assert not np.array_equal(expected['position'], fem['position'])
    assert_allclose(state['sph_position'], expected['pos'])
    assert_allclose(state['sph_velocity'], expected['vel'])
    assert_allclose(state['fem_position'], expected['position'])
    assert_allclose(state['fem_velocity'], expected['velocity'])
    assert not state['qfrc_coupling'].any()
