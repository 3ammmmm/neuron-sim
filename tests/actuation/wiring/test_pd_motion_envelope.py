import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import joint_inputs, law, start


def test_pd_motion_envelope_plans_targets_and_adds_force_in_step():
    name = 'pd_motion_envelope'
    rng = np.random.default_rng(29)
    base = joint_inputs(name)
    inputs = {f'{name}_desired_qpos': base[f'{name}_target_qpos'], f'{name}_desired_qvel': base[f'{name}_target_qvel'],
              f'{name}_kp': base[f'{name}_kp'], f'{name}_kd': base[f'{name}_kd'],
              f'{name}_previous_qpos': rng.uniform(-.2, .2, (NENV, 2)).astype(np.float32),
              f'{name}_previous_qvel': rng.uniform(-.5, .5, (NENV, 2)).astype(np.float32)}
    constants = dict(lower=np.float32(-.25), upper=np.float32(.25), velocity_min=np.float32(-1),
                     velocity_max=np.float32(1), acceleration_min=np.float32(-60), acceleration_max=np.float32(60),
                     position_rate=np.float32(3), velocity_rate=np.float32(50), force_min=np.float32(-3),
                     force_max=np.float32(3))
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], inputs[f'{name}_desired_qpos'], inputs[f'{name}_desired_qvel'],
        inputs[f'{name}_previous_qpos'], inputs[f'{name}_previous_qvel'], inputs[f'{name}_kp'], inputs[f'{name}_kd'],
        TIMESTEP, qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_feasible'], result.feasible)
    assert_array_equal(state[f'{name}_previous_qpos'], result.target_qpos)
    assert_array_equal(state[f'{name}_previous_qvel'], result.target_qvel)
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
