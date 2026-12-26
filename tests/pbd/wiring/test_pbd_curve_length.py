"""pbd_curve_length as an after term, and the check every continued PBD term of this folder shares."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops, pbd
from neuron_sim.pbd.wiring.common import continued
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.runtime.test_step_extension_behaviour import XML

ENABLED = np.array([True, False])


def term_sim(terms):
    """Two float64 environments with the mixed scene attached; the second environment is not advanced."""
    inputs = {key: value for key, value in scene(2).items() if key != 'timestep'}
    sim = Sim(XML, nenv=2, dtype=np.float64)
    sim.attach(pbd.Options(MIXED, **inputs, terms=terms))
    sim.solver('pbd').write(enabled=ENABLED)
    return sim


def check_continued(name, constants):
    """Step once with the term switched on and compare with the operator on the continued plain step.

    The plain simulation has no terms. Its state after one step, through ``continued``, is what the
    term receives; the reference of ``name`` on it gives the expected positions and velocities of the
    advanced environment. The environment that is not advanced keeps its arrays.
    """
    sim, plain = term_sim((ops.Use(name, **constants),)), term_sim(())
    before = sim.solver('pbd').read('position', 'velocity')
    sim.step()
    plain.step()
    state = plain.solver('pbd').read()
    step, start, carry, acceleration = continued(state['timestep'], state['position'], state['original_position'])
    expected = ops.reference(name)(timestep=step, position=start, velocity=carry, acceleration=acceleration,
                                   inv_mass=state['inv_mass'], valid=state['valid'], **constants)
    actual = sim.solver('pbd').read('position', 'velocity')
    assert_allclose(actual['position'][ENABLED], expected.position[ENABLED], rtol=1e-12, atol=0)
    assert_allclose(actual['velocity'][ENABLED], expected.velocity[ENABLED], rtol=1e-12, atol=0)
    assert not np.allclose(actual['position'][ENABLED], state['position'][ENABLED])
    assert_array_equal(actual['position'][~ENABLED], before['position'][~ENABLED])
    assert_array_equal(actual['velocity'][~ENABLED], before['velocity'][~ENABLED])


def check_missing_constants(name, constants):
    """The term is refused when one of its constants is not given."""
    dropped = dict(constants)
    dropped.pop(sorted(dropped)[0])
    with pytest.raises(ValueError, match='constants'):
        term_sim((ops.Use(name, **dropped),))
    with pytest.raises(ValueError, match='constants'):
        term_sim((name,))


CONSTANTS = dict(rest_length=np.array([[4.], [4.]]), compliance=np.array([[1e-3], [1e-3]]),
                 chains=(np.array([0, 1, 3, 2]),), closed=np.array([False]),
                 constraint_valid=np.ones((2, 1), bool), iterations=3)


def test_pbd_curve_length_term():
    check_continued('pbd_curve_length', CONSTANTS)


def test_pbd_curve_length_constants():
    check_missing_constants('pbd_curve_length', CONSTANTS)
