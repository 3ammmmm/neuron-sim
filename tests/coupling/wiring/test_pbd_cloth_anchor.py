"""pbd_cloth_anchor as the step of the cloth-pbd link (variant of the link), against the operator on the link's
arrays over two steps, the second warm-started from the anchor history of the first."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.deformable.pbd_cloth_anchor.reference import AnchorHistory
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import DT, XML
from tests.coupling.wiring.test_cloth_pbd_binding import NENV, surface
from tests.coupling.wiring.test_pbd_cable_anchor import arrays as cable_pbd_arrays

IDS = dict(particle=np.array([1, 2], np.int32), face_nodes=np.array([[0, 1, 2], [1, 3, 2]], np.int32),
           face_id=np.array([7, 9], np.int32), constraint_id=np.array([3, 5], np.int32))


def arrays():
    """The link arrays: a four-node cloth with a fixed node, a three-node PBD set and two anchors."""
    rng = np.random.default_rng(37)
    cloth, pbd = surface(rng, 4), surface(rng, 3)
    cloth['inv_mass'][:, 0] = 0
    cloth['position'][:] = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .25]], np.float32)
    for nodes in (cloth, pbd):
        nodes['acceleration'] = rng.uniform(-.25, .25, nodes['position'].shape).astype(np.float32)
    return dict(cloth=cloth, pbd=pbd, **IDS, weights=np.array([[.25, .25, .5], [.5, .25, .25]], np.float32),
                compliance=np.array([0, .001], np.float32), constraint_valid=np.ones((NENV, 2), bool), iterations=2)


def test_pbd_cloth_anchor_step():
    given = arrays()
    sim = Sim(XML, NENV, 'reference')
    sim.attach(ns.coupling.Options(ns.coupling.Link('cloth', 'pbd', **given), variant='pbd_cloth_anchor'))
    shape = (NENV, 2)
    ids = {name: np.broadcast_to(value, (*shape, *value.shape[1:])).copy() for name, value in IDS.items()}
    weights = np.broadcast_to(given['weights'], (*shape, 3)).copy()
    compliance = np.broadcast_to(given['compliance'], shape).copy()
    history = AnchorHistory(np.float32(DT), ids['constraint_id'], ids['particle'], ids['face_id'], ids['face_nodes'],
                            weights, compliance, np.zeros(shape, bool), np.zeros((*shape, 3), np.float32))
    pbd, cloth = dict(given['pbd']), dict(given['cloth'])
    for _ in range(2):
        sim.step()
        expected = ops.reference('pbd_cloth_anchor')(
            np.float32(DT), pbd['position'], pbd['velocity'], pbd['acceleration'], pbd['inv_mass'], pbd['valid'],
            cloth['position'], cloth['velocity'], cloth['acceleration'], cloth['inv_mass'], cloth['valid'],
            ids['particle'], ids['face_nodes'], weights, compliance, given['constraint_valid'],
            ids['constraint_id'], ids['face_id'], 2, history)
        state = sim.solver('coupling').read()
        for side, prefix in (('pbd', ''), ('cloth', 'cloth_')):
            for name in ('position', 'velocity', 'reaction'):
                assert_array_equal(state[f'{side}_{name}'], getattr(expected, prefix + name))
        assert_array_equal(state['history_multiplier'], expected.history.multiplier)
        assert_array_equal(state['history_valid'], expected.history.valid)
        pbd.update(position=expected.position, velocity=expected.velocity)
        cloth.update(position=expected.cloth_position, velocity=expected.cloth_velocity)
        history = expected.history
    assert np.any(history.valid)


def test_variant_needs_its_link():
    link = ns.coupling.Link('cable', 'pbd', **cable_pbd_arrays())
    with pytest.raises(ValueError, match='runs on the cloth-pbd link'):
        Sim(XML, NENV, 'reference').attach(ns.coupling.Options(link, variant='pbd_cloth_anchor'))
