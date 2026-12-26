import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def test_pd_path_follow_pulls_body_onto_path_in_step():
    name = 'pd_path_follow'
    rng = np.random.default_rng(53)
    before = arm_start()
    body = int(HANDS[0])
    steps = np.linspace(-.1, .1, 4, dtype=np.float32)[:, None] * np.array([1, .5, 0], np.float32)
    path = (before['xpos'][:, body, None] + steps + rng.uniform(-.02, .02, (NENV, 4, 3))).astype(np.float32)
    inputs = {f'{name}_path': path, f'{name}_kp': rng.uniform(10, 80, (NENV, 1)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 1)).astype(np.float32),
              f'{name}_enabled': np.ones((NENV, 1), bool)}
    bounds = dict(force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], body=body, points=4, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, body], path, before['jac'][:, 0, :, :3], before['qvel'], before['response'],
        inputs[f'{name}_kp'][:, 0], inputs[f'{name}_kd'][:, 0], TIMESTEP, enabled=inputs[f'{name}_enabled'][:, 0],
        **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_segment'], result.segment[:, None])
    assert_array_equal(state[f'{name}_arc'], result.arc[:, None])
    assert_array_equal(state[f'{name}_started'], np.ones((NENV, 1), bool))
    assert_array_equal(state[f'{name}_lateral_error'], result.lateral_error)
    assert_array_equal(state[f'{name}_endpoint'], result.endpoint[:, None])
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
