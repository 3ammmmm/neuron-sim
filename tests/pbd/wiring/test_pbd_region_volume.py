"""pbd_region_volume as an after term, and the check the PBD volume terms of this folder share.

The volume terms need a body with volume: node 3 of the mixed scene is lifted off the plane of the
other three, so the four nodes span one positively oriented tetrahedron.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops, pbd
from neuron_sim.pbd.wiring.common import continued
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.runtime.test_step_extension_behaviour import XML

ENABLED = np.array([True, False])
TET = np.array([[0, 1, 2, 3]])
FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


def lifted_sim(terms):
    """Two float64 environments with the lifted mixed scene attached; the second one is not advanced."""
    inputs = {key: value for key, value in scene(2).items() if key != 'timestep'}
    inputs['position'][:, 3, 2] = 1.5
    sim = Sim(XML, nenv=2, dtype=np.float64)
    sim.attach(pbd.Options(MIXED, **inputs, terms=terms))
    sim.solver('pbd').write(enabled=ENABLED)
    return sim


def node_arguments(state):
    """The node arguments a continued term receives from the PBD state after one plain step."""
    step, start, carry, acceleration = continued(state['timestep'], state['position'], state['original_position'])
    return dict(timestep=step, position=start, velocity=carry, acceleration=acceleration,
                inv_mass=state['inv_mass'], valid=state['valid'])


def check_lifted(name, constants, arguments=None):
    """Step once with the term switched on and compare with the operator on the continued plain step.

    ``arguments(state)`` gives the keyword arguments of the operator's reference from the plain state
    after one step; by default the node arguments and the constants. The environment that is not
    advanced keeps its arrays.
    """
    sim, plain = lifted_sim((ops.Use(name, **constants),)), lifted_sim(())
    before = sim.solver('pbd').read('position', 'velocity')
    sim.step()
    plain.step()
    state = plain.solver('pbd').read()
    keywords = {**node_arguments(state), **constants} if arguments is None else arguments(state)
    expected = ops.reference(name)(**keywords)
    actual = sim.solver('pbd').read('position', 'velocity')
    assert_allclose(actual['position'][ENABLED], expected.position[ENABLED], rtol=1e-12, atol=0)
    assert_allclose(actual['velocity'][ENABLED], expected.velocity[ENABLED], rtol=1e-12, atol=0)
    assert not np.allclose(actual['position'][ENABLED], state['position'][ENABLED])
    assert_array_equal(actual['position'][~ENABLED], before['position'][~ENABLED])
    assert_array_equal(actual['velocity'][~ENABLED], before['velocity'][~ENABLED])


CONSTANTS = dict(rest_volume=np.full((2, 1), .6), compliance=np.full((2, 1), 1e-3), endpoints=TET,
                 membership=np.ones((1, 1), bool), constraint_valid=np.ones((2, 1), bool), iterations=3)


def test_pbd_region_volume_term():
    check_lifted('pbd_region_volume', CONSTANTS)


def test_pbd_region_volume_constants():
    check_missing_constants('pbd_region_volume', CONSTANTS)
