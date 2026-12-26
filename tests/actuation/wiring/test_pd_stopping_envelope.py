import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_stopping_envelope_shapes_targets_and_adds_force_in_step():
    name = 'pd_stopping_envelope'
    inputs = joint_inputs(name, enabled=True)
    constants = dict(lower=np.float32(-.25), upper=np.float32(.25), brake_lower=np.float32(4),
                     brake_upper=np.float32(6), velocity_min=np.float32(-.8), velocity_max=np.float32(.8),
                     force_min=np.float32(-3), force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    load = before['qfrc_applied'] + before['qfrc_actuator']
    lower, upper, brake_lower, brake_upper = (constants.pop(key) for key in ('lower', 'upper', 'brake_lower',
                                                                           'brake_upper'))
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], load, TIMESTEP, lower, upper, brake_lower, brake_upper,
        enabled=inputs[f'{name}_enabled'], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_stopping_lower'], result.stopping_lower)
    assert_array_equal(state[f'{name}_stopping_upper'], result.stopping_upper)
    assert_array_equal(state[f'{name}_velocity_low'], result.velocity_min)
    assert_array_equal(state[f'{name}_velocity_high'], result.velocity_max)
    assert_array_equal(state[f'{name}_shaped_qpos'], result.target_qpos)
    assert_array_equal(state[f'{name}_shaped_qvel'], result.target_qvel)
    assert_array_equal(state[f'{name}_limited'], result.limited)
    assert_array_equal(state[f'{name}_infeasible'], result.infeasible)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
