"""pbd_cable_anchor as the step of the cable-pbd link (variant of the link), against the operator on the link's
arrays over two steps, the second warm-started from the anchor history of the first."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.deformable.pbd_cable_anchor.reference import History, Nodes
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_cloth_pbd_binding import NENV, surface
from tests.coupling.wiring.test_cloth_pbd_binding import arrays as cloth_pbd_arrays

PARTICLE = np.array([1, 3])


def arrays():
    """The link arrays: a four-node cable along material 0..3 with a fixed end, a four-node PBD set and two
    anchors."""
    rng = np.random.default_rng(29)
    cable, pbd = surface(rng, 4), surface(rng, 4)
    cable['inv_mass'][:, 0] = 0
    for nodes in (cable, pbd):
        nodes['force'] = rng.uniform(-.25, .25, nodes['position'].shape).astype(np.float32)
    return dict(cable=cable, pbd=pbd, material=np.broadcast_to(np.arange(4, dtype=np.float32), (NENV, 4)).copy(),
                particle=PARTICLE, arc_length=np.array([[.5, 2.25]] * NENV, np.float32),
                compliance=np.array([[0, .001]] * NENV, np.float32), constraint_valid=np.ones((NENV, 2), bool),
                iterations=2)


def attached(given):
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('cable', 'pbd', **given), variant='pbd_cable_anchor'))
    return sim


def test_pbd_cable_anchor_step():
    given = arrays()
    sim = attached(given)
    shape = (NENV, len(PARTICLE))
    history = History(np.float32(DT), PARTICLE, np.full(shape, -1, np.int32), np.zeros((*shape, 2), np.float32),
                      np.zeros(shape, np.float32), np.zeros(shape, bool), np.zeros((*shape, 3), np.float32))
    pbd, cable = Nodes(**given['pbd']), Nodes(**given['cable'])
    for _ in range(2):
        sim.step()
        expected = ops.reference('pbd_cable_anchor')(pbd, cable, given['material'], PARTICLE, given['arc_length'],
                                                     given['compliance'], given['constraint_valid'], np.float32(DT),
                                                     2, history)
        state = sim.solver('coupling').read()
        for side, step in (('pbd', expected.pbd), ('cable', expected.cable)):
            for name in ('position', 'velocity', 'reaction'):
                assert_array_equal(state[f'{side}_{name}'], getattr(step, name))
        assert_array_equal(state['history_multiplier'], expected.history.multiplier)
        assert_array_equal(state['history_valid'], expected.history.valid)
        pbd = pbd._replace(position=expected.pbd.position, velocity=expected.pbd.velocity)
        cable = cable._replace(position=expected.cable.position, velocity=expected.cable.velocity)
        history = expected.history
    assert np.any(history.valid)


def test_variant_needs_its_link():
    link = ns.coupling.Link('cloth', 'pbd', **cloth_pbd_arrays())
    with pytest.raises(ValueError, match='runs on the cable-pbd link'):
        Sim(XML, NENV, 'reference').attach(ns.coupling.Options(link, variant='pbd_cable_anchor'))
