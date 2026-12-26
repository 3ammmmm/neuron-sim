"""pbd_momentum_restore as an after term: the dynamic nodes brought back to zero linear and angular momentum.

The fixed node 0 of the scene has zero mass in the term.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.wiring import pbd_momentum_restore
from neuron_sim.pbd.wiring.common import masses
from tests.pbd.wiring.test_pbd_curve_length import ENABLED, check_missing_constants, term_sim
from tests.pbd.wiring.test_pbd_directional_damping import check_velocity_device

CONSTANTS = dict(target_linear=np.zeros((2, 3)), target_angular=np.zeros((2, 3)))


def test_pbd_momentum_restore_term():
    sim, plain = term_sim((ops.Use('pbd_momentum_restore', **CONSTANTS),)), term_sim(())
    before = sim.solver('pbd').read('position', 'velocity')
    sim.step()
    plain.step()
    state = plain.solver('pbd').read()
    mass, fixed = masses(state['inv_mass'], state['valid'])
    expected = ops.reference('pbd_momentum_restore')(position=state['position'], velocity=state['velocity'],
                                                     mass=mass, fixed=fixed, valid=state['valid'], **CONSTANTS)
    actual = sim.solver('pbd').read('position', 'velocity')
    assert_allclose(actual['velocity'][ENABLED], expected.velocity[ENABLED], rtol=1e-12, atol=0)
    assert not np.allclose(state['velocity'][ENABLED], expected.velocity[ENABLED])
    momentum = (mass[..., None] * actual['velocity']).sum(axis=1)
    assert_allclose(momentum[ENABLED], 0, atol=1e-12)
    assert_array_equal(actual['position'], state['position'])
    assert_array_equal(actual['velocity'][~ENABLED], before['velocity'][~ENABLED])


def test_pbd_momentum_restore_constants():
    check_missing_constants('pbd_momentum_restore', CONSTANTS)


@pytest.mark.simulator
def test_pbd_momentum_restore_simulator():
    check_velocity_device(pbd_momentum_restore.run, CONSTANTS)
