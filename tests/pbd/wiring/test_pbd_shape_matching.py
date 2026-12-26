"""pbd_shape_matching as an after term, and the checks the cluster terms of this folder share.

Node 0 of the scene is fixed (zero inverse mass); the cluster operators still weigh it in their fits,
with the mass given as the constant ``fixed_mass``.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.wiring import pbd_shape_matching
from neuron_sim.pbd.wiring.common import continued, masses
from tests.pbd.core.test_pbd_step_state import scene
from tests.pbd.wiring.test_pbd_curve_length import ENABLED, check_missing_constants, term_sim

FIXED_MASS = 3.
REST = scene(2)['position']


def node_masses(state):
    """Masses and fixed mask of the step state, with ``FIXED_MASS`` on the fixed nodes."""
    mass, fixed = masses(state['inv_mass'], state['valid'])
    return np.where(fixed, FIXED_MASS, mass), fixed


def check_cluster(name, constants):
    """Step once with the term switched on and compare with the operator on the continued plain step.

    As ``check_continued`` of ``test_pbd_curve_length``, for an operator that takes node masses and
    the fixed mask instead of inverse masses.
    """
    sim, plain = term_sim((ops.Use(name, fixed_mass=FIXED_MASS, **constants),)), term_sim(())
    before = sim.solver('pbd').read('position', 'velocity')
    sim.step()
    plain.step()
    state = plain.solver('pbd').read()
    step, start, carry, acceleration = continued(state['timestep'], state['position'], state['original_position'])
    mass, fixed = node_masses(state)
    expected = ops.reference(name)(timestep=step, position=start, velocity=carry, acceleration=acceleration,
                                   mass=mass, fixed=fixed, valid=state['valid'], **constants)
    actual = sim.solver('pbd').read('position', 'velocity')
    assert_allclose(actual['position'][ENABLED], expected.position[ENABLED], rtol=1e-12, atol=0)
    assert_allclose(actual['velocity'][ENABLED], expected.velocity[ENABLED], rtol=1e-12, atol=0)
    assert not np.allclose(actual['position'][ENABLED], state['position'][ENABLED])
    assert_array_equal(actual['position'][~ENABLED], before['position'][~ENABLED])
    assert_array_equal(actual['velocity'][~ENABLED], before['velocity'][~ENABLED])


def check_cluster_constants(name, constants):
    """The term is refused when one of its constants, ``fixed_mass`` included, is not given."""
    check_missing_constants(name, dict(constants, fixed_mass=FIXED_MASS))


def device_state():
    """A float32 step state of the scene: the nodes moved from their start of step, the second environment off."""
    nodes = scene(2, np.float32)
    start = nodes['position']
    return dict(timestep=np.full(2, .5, np.float32), position=start * np.float32(1.25), original_position=start,
                velocity=np.zeros_like(start), inv_mass=nodes['inv_mass'], valid=nodes['valid'], enabled=ENABLED)


def check_device(run, constants):
    """The glue on the simulator agrees with the glue on the reference, both in float32."""
    state = device_state()
    expected = run(**state, device='reference', fixed_mass=FIXED_MASS, **constants)
    actual = run(**state, device='sim', fixed_mass=FIXED_MASS, **constants)
    for field in ('position', 'velocity'):
        value, target = actual[field], expected[field]
        assert value.dtype == target.dtype == np.float32
        assert np.all(np.abs(value - target) <= 2.**-19 * (1 + np.abs(target))), field
        assert_array_equal(value[~ENABLED], state[field][~ENABLED])


CONSTANTS = dict(rest_position=REST, membership=np.array([[1, 1, 1, 0], [0, 1, 1, 1]], bool), iterations=2)


def test_pbd_shape_matching_term():
    check_cluster('pbd_shape_matching', CONSTANTS)


def test_pbd_shape_matching_constants():
    check_cluster_constants('pbd_shape_matching', CONSTANTS)


def test_pbd_shape_matching_unused_when_disabled():
    state = device_state()
    state['enabled'] = np.zeros(2, bool)
    result = pbd_shape_matching.run(**state, device='reference', fixed_mass=FIXED_MASS, **CONSTANTS)
    assert result['position'] is state['position'] and result['velocity'] is state['velocity']
