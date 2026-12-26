"""fem_cloth_cable as the step of the fem-cloth-cable link, against the operator on the link's arrays."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.deformable.fem_cloth_cable.reference import Binding, Joint, Mesh, Segments
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML

NENV = 2


def nodes(rng, count):
    return dict(position=rng.uniform(-1, 1, (NENV, count, 3)).astype(np.float32),
                velocity=rng.uniform(-.5, .5, (NENV, count, 3)).astype(np.float32),
                inv_mass=np.ones((NENV, count), np.float32), fixed=np.zeros((NENV, count), bool))


def arrays():
    """Five FEM nodes, four cloth nodes and a four-node cable with one fixed end, and the joints between them."""
    rng = np.random.default_rng(23)
    fem, cloth, cable = nodes(rng, 5), nodes(rng, 4), nodes(rng, 4)
    cable['fixed'][:, 0] = True
    fem['external_force'] = rng.uniform(-.1, .1, (NENV, 5, 3)).astype(np.float32)
    segments = Segments(np.array([[0, 1], [1, 2], [2, 3]]), np.full((NENV, 3), .5, np.float32), 4., .25)
    tet = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    fem_cable = Joint(Binding(tet, np.array([.25, .25, .25, .25], np.float32)),
                      Binding(np.array([[2], [3]]), 1), 3., .5, np.full((NENV, 2), .25, np.float32))
    cloth_cable = Joint(Binding(np.array([[0, 1, 2], [1, 2, 3]]), np.array([.5, .25, .25], np.float32)),
                        Binding(np.array([[1, 2], [2, 3]]), np.array([.5, .5], np.float32)), 2., .25)
    return dict(fem=fem, cloth=cloth, cable=cable, segments=segments, fem_cable=fem_cable, cloth_cable=cloth_cable)


def test_link_kinds():
    link = ns.coupling.Link('cable', 'fem', 'cloth', **arrays())
    assert not link.joined and link.pair == ('fem', 'cloth', 'cable')
    assert link.topics == ('cable', 'fem', 'cloth')


def test_fem_cloth_cable_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('fem', 'cloth', 'cable', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    meshes = [Mesh(**given[side]) for side in ('fem', 'cloth', 'cable')]
    expected = ops.reference('fem_cloth_cable')(*meshes, given['segments'], given['fem_cable'], given['cloth_cable'],
                                                np.float32(DT))
    assert not np.array_equal(expected.cable.position, given['cable']['position'])
    for side in ('fem', 'cloth', 'cable'):
        for name in ('position', 'velocity', 'reaction'):
            assert_array_equal(state[f'{side}_{name}'], getattr(getattr(expected, side), name))
    assert_array_equal(state['fem_external_force'], given['fem']['external_force'])
    assert not state['cloth_internal_force'].any()
