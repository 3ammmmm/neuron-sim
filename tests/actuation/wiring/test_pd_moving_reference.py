import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start, unit


def test_pd_moving_reference_tracks_target_in_moving_frame_in_step():
    name = 'pd_moving_reference'
    rng = np.random.default_rng(37)
    before = arm_start()
    body = int(HANDS[0])
    inputs = {f'{name}_ref_xpos': (before['xpos'][:, body] + rng.uniform(-.05, .05, (NENV, 3))).astype(np.float32),
              f'{name}_ref_xquat': unit(rng, (NENV,)),
              f'{name}_ref_vel': rng.uniform(-.2, .2, (NENV, 6)).astype(np.float32),
              f'{name}_target_xpos': rng.uniform(-.03, .03, (NENV, 3)).astype(np.float32),
              f'{name}_target_xquat': unit(rng, (NENV,)),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, 6)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, 6)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 6)).astype(np.float32),
              f'{name}_enabled': np.ones((NENV, 6), bool)}
    bounds = dict(force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], body=body, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, body], before['xquat'][:, body], before['jac'][:, 0], inputs[f'{name}_ref_xpos'],
        inputs[f'{name}_ref_xquat'], inputs[f'{name}_ref_vel'], before['qvel'], before['response'],
        inputs[f'{name}_target_xpos'], inputs[f'{name}_target_xquat'], inputs[f'{name}_target_vel'],
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_world_xpos'], result.target_xpos)
    assert_array_equal(state[f'{name}_world_xquat'], result.target_xquat)
    assert_array_equal(state[f'{name}_world_vel'], result.target_vel)
    assert_array_equal(state[f'{name}_error'], result.error)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
