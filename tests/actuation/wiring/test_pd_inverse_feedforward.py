import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import arm_case, arm_start


def arm_before(*fields):
    """The state a PD law sees on the two arms, with further fields read after forward."""
    sim = arm_case()
    sim.forward()
    return {**arm_start(), **sim.read(*fields)}


def arm_joint_inputs(name, *fields):
    """Per degree of freedom targets, gains and fields of a joint-space law on the two arms, all enabled."""
    rng = np.random.default_rng(29)
    shape = (NENV, 6)
    inputs = {f'{name}_target_qpos': rng.uniform(-.4, .4, shape).astype(np.float32),
              f'{name}_target_qvel': rng.uniform(-.5, .5, shape).astype(np.float32),
              f'{name}_kp': rng.uniform(5, 30, shape).astype(np.float32),
              f'{name}_kd': rng.uniform(.5, 3, shape).astype(np.float32),
              f'{name}_enabled': np.ones(shape, bool)}
    inputs.update({f'{name}_{field}': rng.uniform(-1, 1, shape).astype(np.float32) for field in fields})
    return inputs


def test_pd_inverse_feedforward_adds_feedforward_and_feedback_in_step():
    name = 'pd_inverse_feedforward'
    inputs = arm_joint_inputs(name, 'target_qacc')
    bounds = dict(force_min=np.float32(-4), force_max=np.float32(4))
    before = arm_before('qfrc_bias')
    sim = arm_case(law(name, inputs, response=before['response'], **bounds))
    sim.step()
    feedforward_force, unlimited, force, *_ = ops.reference(name)(
        before['M'], before['qfrc_bias'], before['qpos'], before['qvel'], inputs[f'{name}_target_qpos'],
        inputs[f'{name}_target_qvel'], inputs[f'{name}_target_qacc'], inputs[f'{name}_kp'], inputs[f'{name}_kd'],
        TIMESTEP, enabled=inputs[f'{name}_enabled'], qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'],
        **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_feedforward_force'], feedforward_force)
    assert_array_equal(state[f'{name}_unlimited_force'], unlimited)
    assert_array_equal(state[f'{name}_force'], force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + force)
