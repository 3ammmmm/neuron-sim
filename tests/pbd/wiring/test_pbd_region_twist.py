"""pbd_region_twist as a term of the PBD step, against the operator on the continued step."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.pbd.wiring import pbd_region_twist
from neuron_sim.pbd.wiring.common import masses
from tests.pbd.core.test_pbd_step_state import scene
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, NENV, advanced, attached, compare, rows, start
from tests.pbd.wiring.test_pbd_shape_matching import device_state

CONSTANTS = dict(rest_position=scene(NENV)['position'],
                 membership=np.array([[True, True, True, False], [False, True, True, True]]),
                 axis=rows([0, 0, 1]), lower=rows(-.1), upper=rows(.1), compliance=rows(0.), iterations=2,
                 fixed_mass=rows([1, 1, 1, 1]))
CARRIED = dict(twist_angle=rows(0.), twist_angle_valid=rows(False, bool))


def test_region_twist_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_region_twist', **CONSTANTS), carried=CARRIED)
    sim.step()
    inputs = start(state)
    mass, fixed = masses(inputs.pop('inv_mass'), state['valid'])
    constants = dict(CONSTANTS)
    mass = np.where(fixed, constants.pop('fixed_mass'), mass)
    result = ops.reference('pbd_region_twist')(**inputs, mass=mass, fixed=fixed, **constants,
                                               previous_angle=CARRIED['twist_angle'],
                                               history_valid=CARRIED['twist_angle_valid'])
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'twist_angle': result.angle,
                  'twist_angle_valid': result.history_valid},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_region_twist_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_region_twist', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_region_twist'), carried=CARRIED)


@pytest.mark.simulator
def test_region_twist_ports():
    """The glue on the simulator (kernel launched port by port) agrees with the glue on the reference, in float32."""
    state = device_state()
    constants = {name: value.astype(np.float32) if value.dtype.kind == 'f' else value
                 for name, value in CONSTANTS.items() if isinstance(value, np.ndarray)}
    constants['iterations'] = CONSTANTS['iterations']
    angle, angle_valid = CARRIED['twist_angle'].astype(np.float32), CARRIED['twist_angle_valid']
    expected = pbd_region_twist.entry(**state, angle=angle, angle_valid=angle_valid, device='reference', **constants)
    actual = pbd_region_twist.entry(**state, angle=angle, angle_valid=angle_valid, device='sim', **constants)
    for field in ('position', 'velocity', 'angle'):
        value, target = actual[field], expected[field]
        assert value.dtype == target.dtype == np.float32
        assert np.all(np.abs(value - target) <= 2.**-19 * (1 + np.abs(target))), field
    assert_array_equal(actual['angle_valid'], expected['angle_valid'])
    assert_array_equal(actual['position'][~ENABLED], state['position'][~ENABLED])
    assert_array_equal(actual['angle'][~ENABLED], angle[~ENABLED])
