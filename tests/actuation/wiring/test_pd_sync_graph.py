import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import arm_case, arm_start


def test_pd_sync_graph_couples_joint_pairs_in_step():
    name = 'pd_sync_graph'
    rng = np.random.default_rng(83)
    edges = np.array([[0, 1], [3, 4], [0, 3]])
    ratio = np.array([2, -.5, 1], np.float32)
    shape = (NENV, len(edges))
    inputs = {f'{name}_target_phase': rng.uniform(-.3, .3, shape).astype(np.float32),
              f'{name}_target_velocity': rng.uniform(-.5, .5, shape).astype(np.float32),
              f'{name}_kp': rng.uniform(5, 30, shape).astype(np.float32),
              f'{name}_kd': rng.uniform(.5, 3, shape).astype(np.float32),
              f'{name}_enabled': np.array([True, False, True])[None].repeat(NENV, axis=0)}
    bounds = dict(force_min=np.float32(-4), force_max=np.float32(4), torque_limit=np.float32(5))
    before = arm_start()
    sim = arm_case(law(name, inputs, response=before['response'], edges=edges, ratio=ratio, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], edges, ratio, inputs[f'{name}_target_phase'],
        inputs[f'{name}_target_velocity'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP,
        enabled=inputs[f'{name}_enabled'], qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    assert_array_equal(state[f'{name}_edge_force'], result.edge_force)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
