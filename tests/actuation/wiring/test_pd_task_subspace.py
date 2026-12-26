import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start, unit


def test_pd_task_subspace_drives_selected_task_axes_in_step():
    name = 'pd_task_subspace'
    rng = np.random.default_rng(89)
    before = arm_start()
    body = int(HANDS[0])
    inputs = {f'{name}_target_xpos': (before['xpos'][:, body] + rng.uniform(-.05, .05, (NENV, 3))).astype(np.float32),
              f'{name}_target_xquat': unit(rng, (NENV,)),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, 6)).astype(np.float32),
              f'{name}_task_xquat': unit(rng, (NENV,)),
              f'{name}_active': np.broadcast_to(np.array([True, False, True, False, True, False]), (NENV, 6)).copy(),
              f'{name}_kp': rng.uniform(10, 80, (NENV, 6)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 6)).astype(np.float32)}
    bounds = dict(force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], body=body, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, body], before['xquat'][:, body], before['jac'][:, 0], before['qvel'], before['response'],
        inputs[f'{name}_target_xpos'], inputs[f'{name}_target_xquat'], inputs[f'{name}_target_vel'],
        inputs[f'{name}_task_xquat'], inputs[f'{name}_active'], inputs[f'{name}_kp'], inputs[f'{name}_kd'],
        TIMESTEP, **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_error'], result.error)
    assert_array_equal(state[f'{name}_velocity_error'], result.velocity_error)
    assert_array_equal(state[f'{name}_feedback'], result.feedback)
    assert_array_equal(state[f'{name}_task_force'], result.task_force)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
