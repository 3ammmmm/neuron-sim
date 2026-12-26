import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pd_inverse_feedforward import arm_before
from tests.actuation.wiring.test_pose_implicit_pd import arm_case


def test_pd_replan_starts_quintic_reference_at_measured_state_in_step():
    name = 'pd_replan'
    rng = np.random.default_rng(71)
    shape = (NENV, 6)
    inputs = {f'{name}_goal_qpos': rng.uniform(-.4, .4, shape).astype(np.float32),
              f'{name}_goal_qvel': rng.uniform(-.3, .3, shape).astype(np.float32),
              f'{name}_goal_qacc': rng.uniform(-1, 1, shape).astype(np.float32),
              f'{name}_duration': rng.uniform(.05, .5, shape).astype(np.float32),
              f'{name}_kp': rng.uniform(5, 30, shape).astype(np.float32),
              f'{name}_kd': rng.uniform(.5, 3, shape).astype(np.float32),
              f'{name}_enabled': np.ones(shape, bool)}
    bounds = dict(force_min=np.float32(-4), force_max=np.float32(4))
    before = arm_before('qfrc_bias')
    sim = arm_case(law(name, inputs, response=before['response'], **bounds))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], (before['qpos'], before['qvel'], np.zeros_like(before['qvel'])),
        inputs[f'{name}_goal_qpos'], inputs[f'{name}_goal_qvel'], inputs[f'{name}_goal_qacc'],
        inputs[f'{name}_duration'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP,
        enabled=inputs[f'{name}_enabled'], qfrc_bias=before['qfrc_bias'],
        qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_started'], np.ones((NENV, 1), bool))
    assert_array_equal(state[f'{name}_target_qpos'], result.target_qpos)
    assert_array_equal(state[f'{name}_target_qvel'], result.target_qvel)
    assert_array_equal(state[f'{name}_target_qacc'], result.target_qacc)
    assert_array_equal(state[f'{name}_elapsed'], result.history.elapsed)
    assert_array_equal(state[f'{name}_start_qpos'], result.history.start[0])
    assert_array_equal(state[f'{name}_feedforward_force'], result.feedforward_force)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
