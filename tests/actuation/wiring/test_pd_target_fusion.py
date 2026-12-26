import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def test_pd_target_fusion_drives_toward_fused_targets_in_step():
    name = 'pd_target_fusion'
    rng = np.random.default_rng(47)
    before = arm_start()
    body = int(HANDS[0])
    sources = (NENV, 3)
    root = rng.uniform(-1, 1, (*sources, 3, 3)).astype(np.float32)
    confidence = root @ root.swapaxes(-1, -2)
    confidence = (confidence + confidence.swapaxes(-1, -2)) / 2
    inputs = {f'{name}_target_xpos': (before['xpos'][:, body, None] + rng.uniform(-.05, .05, (*sources, 3))
                                      ).astype(np.float32),
              f'{name}_target_vel': rng.uniform(-.2, .2, (*sources, 3)).astype(np.float32),
              f'{name}_confidence': confidence,
              f'{name}_kp': rng.uniform(10, 80, sources).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, sources).astype(np.float32),
              f'{name}_enabled': np.broadcast_to(np.array([True, False, True]), sources).copy()}
    bounds = dict(force_min=np.float32(-8), force_max=np.float32(8))
    sim = arm_case(law(name, inputs, response=before['response'], body=body, sources=3, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, body], before['jac'][:, 0, :, :3], before['qvel'], before['response'],
        inputs[f'{name}_target_xpos'], inputs[f'{name}_target_vel'], inputs[f'{name}_kp'], inputs[f'{name}_kd'],
        TIMESTEP, confidence, enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_feedback'], result.feedback)
    assert_array_equal(state[f'{name}_end_error'], result.end_error)
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
