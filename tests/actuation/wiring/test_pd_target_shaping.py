import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_implicit_pd_energy_budget import (held_load, replaced, transmission_inputs,
                                                                     transmission_start)


def test_pd_target_shaping_shapes_references_and_drives_in_step():
    name = 'pd_target_shaping'
    inputs = transmission_inputs(name, enabled=[True, True, False])
    command = inputs.pop(f'{name}_target_length')
    del inputs[f'{name}_target_velocity']
    inputs[f'{name}_command'] = command
    constants = dict(velocity_min=np.float32(-.8), velocity_max=np.float32(.8), acceleration_min=np.float32(-20),
                     acceleration_max=np.float32(20), force_min=np.float32(-3), force_max=np.float32(3))
    before = transmission_start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    enabled = inputs[f'{name}_enabled']
    zeros = np.zeros((NENV, 3), np.float32)
    result = ops.reference(name)(
        before['M'], before['moment'], before['length'], before['velocity'], command, zeros, zeros,
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, constants['velocity_min'], constants['velocity_max'],
        constants['acceleration_min'], constants['acceleration_max'], reset=np.ones((NENV, 1), bool),
        enabled=enabled, force_min=constants['force_min'], force_max=constants['force_max'],
        qfrc_applied=held_load(before, enabled))
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_previous_length'], result.history[0])
    assert_array_equal(state[f'{name}_previous_velocity'], result.history[1])
    assert_array_equal(state[f'{name}_target_length'], result.target_length)
    assert_array_equal(state[f'{name}_target_velocity'], result.target_velocity)
    assert_array_equal(state[f'{name}_delta_qvel'], result.delta_qvel)
    assert state[f'{name}_started'].all()
    expected = replaced(before, before['slots'], enabled, result.actuator_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], expected['qfrc_actuator'])


@pytest.mark.parametrize('constants, message', [
    (dict(velocity_min=.1), 'pd_target_shaping constant velocity_min must be at most zero'),
    (dict(acceleration_max=-1.), 'pd_target_shaping constant acceleration_max must be at least zero'),
    (dict(velocity_max=np.inf), 'pd_target_shaping constant velocity_max must be finite'),
    (dict(acceleration_min=np.full(4, -1.)), 'pd_target_shaping constant acceleration_min must be a scalar'),
    (dict(force_min=1., force_max=-1.), 'force_min must not exceed force_max'),
])
def test_pd_target_shaping_constants_are_checked_at_attach(constants, message):
    """Intervals that do not contain zero, or are not finite, are refused when attached, naming the constant."""
    name = 'pd_target_shaping'
    inputs = transmission_inputs(name, enabled=[True, True, False])
    inputs[f'{name}_command'] = inputs.pop(f'{name}_target_length')
    del inputs[f'{name}_target_velocity']
    base = dict(velocity_min=-.8, velocity_max=.8, acceleration_min=-20., acceleration_max=20.)
    with pytest.raises(OptionsError, match=message):
        case(law(name, inputs, **dict(base, **constants)))
