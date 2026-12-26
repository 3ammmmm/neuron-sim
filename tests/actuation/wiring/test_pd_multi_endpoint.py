import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start, unit


def test_pd_multi_endpoint_drives_both_hands_in_step():
    name = 'pd_multi_endpoint'
    rng = np.random.default_rng(41)
    before = arm_start()
    tasks = (NENV, HANDS.size)
    target = before['xpos'][:, HANDS] + rng.uniform(-.05, .05, (*tasks, 3))
    inputs = {f'{name}_target_xpos': target.astype(np.float32),
              f'{name}_target_xquat': unit(rng, tasks),
              f'{name}_target_vel': rng.uniform(-.2, .2, (*tasks, 6)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (*tasks, 6)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (*tasks, 6)).astype(np.float32),
              f'{name}_enabled': np.ones(tasks, bool)}
    constants = dict(weight=np.array([1, .5], np.float32), force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], bodies=HANDS, **constants))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, HANDS], before['xquat'][:, HANDS], before['jac'], before['qvel'], before['response'],
        inputs[f'{name}_target_xpos'], inputs[f'{name}_target_xquat'], inputs[f'{name}_target_vel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, enabled=inputs[f'{name}_enabled'], **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_error'], result.error)
    assert_array_equal(state[f'{name}_end_error'], result.end_error)
    assert_array_equal(state[f'{name}_feedback'], result.feedback)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
