"""pbd_cluster_damping as an after term: half of the nonrigid velocity of one cluster of all nodes removed."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_curve_length import ENABLED, term_sim
from tests.pbd.wiring.test_pbd_shape_matching import FIXED_MASS, check_cluster_constants, node_masses

CONSTANTS = dict(membership=np.ones((1, 4), bool), damping=.5)


def test_pbd_cluster_damping_term():
    sim = term_sim((ops.Use('pbd_cluster_damping', fixed_mass=FIXED_MASS, **CONSTANTS),))
    plain = term_sim(())
    before = sim.solver('pbd').read('position', 'velocity')
    sim.step()
    plain.step()
    state = plain.solver('pbd').read()
    mass, fixed = node_masses(state)
    expected = ops.reference('pbd_cluster_damping')(position=state['position'], velocity=state['velocity'],
                                                    mass=mass, fixed=fixed, valid=state['valid'], **CONSTANTS)
    actual = sim.solver('pbd').read('position', 'velocity')
    assert_allclose(actual['velocity'][ENABLED], expected.velocity[ENABLED], rtol=1e-12, atol=0)
    assert not np.allclose(actual['velocity'][ENABLED], state['velocity'][ENABLED])
    assert_array_equal(actual['position'], state['position'])
    assert_array_equal(actual['velocity'][~ENABLED], before['velocity'][~ENABLED])


def test_pbd_cluster_damping_constants():
    check_cluster_constants('pbd_cluster_damping', CONSTANTS)
