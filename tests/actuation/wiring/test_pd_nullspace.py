import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def test_pd_nullspace_adds_task_and_posture_force_in_step():
    name = 'pd_nullspace'
    rng = np.random.default_rng(43)
    before = arm_start()
    bodies = HANDS[1:]
    position = before['xpos'][:, bodies].reshape(NENV, 3)
    inputs = {f'{name}_target_xpos': (position + rng.uniform(-.05, .05, (NENV, 3))).astype(np.float32),
              f'{name}_target_vel': rng.uniform(-.2, .2, (NENV, 3)).astype(np.float32),
              f'{name}_kp': rng.uniform(10, 80, (NENV, 3)).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, (NENV, 3)).astype(np.float32),
              f'{name}_ref_qpos': rng.uniform(-.5, .5, (NENV, 6)).astype(np.float32),
              f'{name}_posture_kp': rng.uniform(1, 10, (NENV, 6)).astype(np.float32),
              f'{name}_posture_kd': rng.uniform(.1, 1, (NENV, 6)).astype(np.float32)}
    bounds = dict(force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], bodies=bodies, **bounds))
    sim.step()
    jac = before['jac'][:, 1:, :, :3].transpose(0, 1, 3, 2).reshape(NENV, 3, 6)
    task_force, primary, secondary, submitted, _, valid = ops.reference(name)(
        before['M'], jac, position, before['qpos'], before['qvel'], inputs[f'{name}_target_xpos'],
        inputs[f'{name}_target_vel'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], inputs[f'{name}_ref_qpos'],
        inputs[f'{name}_posture_kp'], inputs[f'{name}_posture_kd'], TIMESTEP, **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_task_force'], task_force)
    assert_array_equal(state[f'{name}_valid'], valid)
    assert_array_equal(state[f'{name}_primary'], primary)
    assert_array_equal(state[f'{name}_secondary'], secondary)
    assert_array_equal(state[f'{name}_force'], submitted)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + submitted)
