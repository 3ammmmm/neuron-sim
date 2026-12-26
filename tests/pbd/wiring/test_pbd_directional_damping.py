"""pbd_directional_damping as an after term, and the checks the velocity terms of this folder share.

A velocity term changes only the velocities the advance recovered; the positions stay where the
advance projected them.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.wiring import pbd_directional_damping
from tests.pbd.wiring.test_pbd_curve_length import ENABLED, check_missing_constants, term_sim
from tests.pbd.wiring.test_pbd_tet_shear import device_state


def check_velocity(name, constants):
    """Step once with the term switched on and compare with the operator on the plain step's state.

    The plain simulation has no terms; the reference of ``name`` on its positions and velocities after
    one step gives the expected velocities of the advanced environment. Positions are the plain ones,
    and the environment that is not advanced keeps its arrays.
    """
    sim, plain = term_sim((ops.Use(name, **constants),)), term_sim(())
    before = sim.solver('pbd').read('position', 'velocity')
    sim.step()
    plain.step()
    state = plain.solver('pbd').read()
    expected = ops.reference(name)(position=state['position'], velocity=state['velocity'],
                                   inv_mass=state['inv_mass'], valid=state['valid'], **constants)
    actual = sim.solver('pbd').read('position', 'velocity')
    assert_allclose(actual['velocity'][ENABLED], expected.velocity[ENABLED], rtol=1e-12, atol=0)
    assert not np.allclose(actual['velocity'][ENABLED], state['velocity'][ENABLED])
    assert_array_equal(actual['position'], state['position'])
    assert_array_equal(actual['velocity'][~ENABLED], before['velocity'][~ENABLED])


def velocity_state():
    """The float32 node arrays of ``device_state`` with the velocities that carried the nodes to their positions."""
    state = device_state()
    state['velocity'] = (state['position'] - state['original_position']) / state['timestep'][0]
    return {name: state[name] for name in ('position', 'velocity', 'inv_mass', 'valid', 'enabled')}


def check_velocity_device(run, constants):
    """The glue on the simulator agrees with the glue on the reference, both in float32."""
    state = velocity_state()
    expected = run(**state, device='reference', **constants)['velocity']
    actual = run(**state, device='sim', **constants)['velocity']
    assert actual.dtype == expected.dtype == np.float32
    assert np.all(np.abs(actual - expected) <= 2.**-17 * (1 + np.abs(expected)))
    assert_array_equal(actual[~ENABLED], state['velocity'][~ENABLED])
    assert not np.array_equal(expected[ENABLED], state['velocity'][ENABLED])


CONSTANTS = dict(endpoints=np.array([[0, 1], [1, 3]]), constraint_valid=np.ones((2, 2), bool), damping=.5,
                 iterations=2)


def test_pbd_directional_damping_term():
    check_velocity('pbd_directional_damping', CONSTANTS)


def test_pbd_directional_damping_constants():
    check_missing_constants('pbd_directional_damping', CONSTANTS)


@pytest.mark.simulator
def test_pbd_directional_damping_simulator():
    check_velocity_device(pbd_directional_damping.run, CONSTANTS)
