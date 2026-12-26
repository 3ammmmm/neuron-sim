"""cable_pbd_binding as the step of the cable-pbd link, against the operator on the link's arrays."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.deformable.cable_pbd_binding.reference import Nodes
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_cloth_pbd_binding import NENV, surface

BINDINGS = np.array([[0, 1, 0, 1, 2], [2, 3, 1, 2, 3]])


def arrays():
    """The link arrays: a four-node cable with a fixed end, a four-node PBD set and two bindings."""
    rng = np.random.default_rng(23)
    cable, pbd = surface(rng, 4), surface(rng, 4)
    cable['inv_mass'][:, 0] = 0
    for nodes in (cable, pbd):
        nodes['force'] = rng.uniform(-.25, .25, nodes['position'].shape).astype(np.float32)
    return dict(cable=cable, pbd=pbd, bindings=BINDINGS, fraction=np.array([[.25, .75]] * NENV, np.float32),
                weights=np.broadcast_to(np.array([.5, .25, .25], np.float32), (NENV, 2, 3)).copy(),
                compliance=np.array([[0, .001]] * NENV, np.float32), constraint_valid=np.ones((NENV, 2), bool),
                iterations=2)


def test_link_kinds():
    assert ns.coupling.Link('cable', 'pbd').pair == ('pbd', 'cable')
    assert ns.coupling.Link('cable', 'pbd', **arrays()).pair == ('cable', 'pbd')


def test_cable_pbd_binding_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('cable', 'pbd', **given)))
    sim.step()
    state = sim.solver('coupling').read()
    expected = ops.reference('cable_pbd_binding')(
        Nodes(**given['cable']), Nodes(**given['pbd']), BINDINGS, given['fraction'], given['weights'],
        given['compliance'], given['constraint_valid'], np.float32(DT), 2)
    assert not np.array_equal(expected.pbd.position, given['pbd']['position'])
    for side, step in (('cable', expected.cable), ('pbd', expected.pbd)):
        for name in ('position', 'velocity', 'reaction', 'anchor'):
            assert_array_equal(state[f'{side}_{name}'], getattr(step, name))
    assert_array_equal(state['binding_multiplier'], expected.multiplier)
    assert_array_equal(state['binding_no_response'], expected.no_response)
