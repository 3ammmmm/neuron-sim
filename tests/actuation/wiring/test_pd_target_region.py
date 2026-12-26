import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def test_pd_target_region_pushes_body_back_into_ellipsoid_in_step():
    name = 'pd_target_region'
    rng = np.random.default_rng(89)
    before = arm_start()
    body = int(HANDS[0])
    rotation = np.linalg.qr(rng.normal(size=(NENV, 3, 3)))[0].astype(np.float32)
    inputs = {f'{name}_center': (before['xpos'][:, body] + rng.uniform(-.1, .1, (NENV, 3))).astype(np.float32),
              f'{name}_rotation': rotation,
              f'{name}_semiaxes': rng.uniform(.02, .05, (NENV, 3)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, 1)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 1)).astype(np.float32)}
    bounds = dict(force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], body=body, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, body], before['jac'][:, 0, :, :3], before['qvel'], before['response'],
        inputs[f'{name}_center'], rotation, inputs[f'{name}_semiaxes'], inputs[f'{name}_kp'][:, 0],
        inputs[f'{name}_kd'][:, 0], TIMESTEP, **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_closest'], result.closest)
    assert_array_equal(state[f'{name}_normal'], result.normal)
    assert_array_equal(state[f'{name}_distance'], result.distance[:, None])
    assert_array_equal(state[f'{name}_outside'], result.outside[:, None])
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
