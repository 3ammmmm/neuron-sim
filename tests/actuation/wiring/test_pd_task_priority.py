import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def test_pd_task_priority_adds_prioritized_task_force_in_step():
    name = 'pd_task_priority'
    rng = np.random.default_rng(83)
    before = arm_start()
    ntask = 3 * HANDS.size
    xpos = before['xpos'][:, HANDS].reshape(NENV, ntask)
    inputs = {f'{name}_target_xpos': (xpos + rng.uniform(-.05, .05, (NENV, ntask))).astype(np.float32),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, ntask)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, ntask)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, ntask)).astype(np.float32),
              f'{name}_enabled': np.ones((NENV, ntask), bool)}
    priority = np.array([0, 0, 0, 1, 1, 1])
    bounds = dict(force_min=np.float32(-4), force_max=np.float32(4))
    sim = arm_case(law(name, inputs, response=before['response'], bodies=HANDS, priority=priority, **bounds))
    sim.step()
    jac = before['jac'][..., :3].transpose(0, 1, 3, 2).reshape(NENV, ntask, -1)
    result = ops.reference(name)(
        before['response'], jac, priority, xpos, before['qvel'], inputs[f'{name}_target_xpos'],
        inputs[f'{name}_target_vel'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP,
        enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_velocity'], result.velocity)
    assert_array_equal(state[f'{name}_unmet'], result.unmet)
    assert_array_equal(state[f'{name}_layer_force'], result.layer_force)
    assert_array_equal(state[f'{name}_layer_active'], result.layer_active)
    assert_array_equal(state[f'{name}_active'], result.active)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
