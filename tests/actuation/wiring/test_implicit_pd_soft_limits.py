import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_implicit_pd_soft_limits_adds_drive_and_stop_force_in_step():
    name = 'implicit_pd_soft_limits'
    inputs = joint_inputs(name, enabled=True)
    constants = dict(lower=np.float32(-.05), upper=np.float32(.05), limit_kp=np.float32(500),
                     limit_kd=np.float32(5), force_min=np.float32(-4), force_max=np.float32(4))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'], inputs[f'{name}_target_qvel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], before['qfrc_applied'] + before['qfrc_actuator'], TIMESTEP,
        constants['lower'], constants['upper'], constants['limit_kp'], constants['limit_kd'],
        force_min=constants['force_min'], force_max=constants['force_max'], enabled=inputs[f'{name}_enabled'])
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(state[f'{name}_limit_force'], result.limit_force)
    assert_array_equal(state[f'{name}_active'], result.active)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'],
                       before['qfrc_actuator'] + result.actuator_force + result.limit_force)
