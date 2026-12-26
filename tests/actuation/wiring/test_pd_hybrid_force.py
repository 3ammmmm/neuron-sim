import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_pose_implicit_pd import HANDS, arm_case, arm_start


def frames(angle):
    """Task frames turned by ``angle`` about the world z axis."""
    c, s = np.cos(angle), np.sin(angle)
    zero, one = np.zeros_like(angle), np.ones_like(angle)
    return np.stack((np.stack((c, -s, zero), -1), np.stack((s, c, zero), -1), np.stack((zero, zero, one), -1)),
                    -2).astype(np.float32)


def test_pd_hybrid_force_tracks_and_prescribes_task_axes_in_step():
    name = 'pd_hybrid_force'
    rng = np.random.default_rng(37)
    before = arm_start()
    axes = (NENV, 2, 3)
    position = np.broadcast_to(np.array([[True, True, False], [True, False, False]]), axes).copy()
    force = np.broadcast_to(np.array([[False, False, True], [False, True, False]]), axes).copy()
    inputs = {f'{name}_frame': frames(rng.uniform(-np.pi, np.pi, (NENV, 2))),
              f'{name}_target_xpos': (before['xpos'][:, HANDS] + rng.uniform(-.05, .05, axes)).astype(np.float32),
              f'{name}_target_vel': rng.uniform(-.2, .2, axes).astype(np.float32),
              f'{name}_target_force': rng.uniform(-1, 1, axes).astype(np.float32),
              f'{name}_position_mask': position, f'{name}_force_mask': force,
              f'{name}_kp': rng.uniform(10, 80, axes).astype(np.float32),
              f'{name}_kd': rng.uniform(1, 6, axes).astype(np.float32), f'{name}_enabled': np.ones((NENV, 2), bool)}
    bounds = dict(force_min=np.float32(-6), force_max=np.float32(6))
    sim = arm_case(law(name, inputs, response=before['response'], bodies=HANDS, **bounds))
    sim.step()
    result = ops.reference(name)(
        before['xpos'][:, HANDS], before['jac'][..., :3], before['qvel'], before['response'], inputs[f'{name}_frame'],
        inputs[f'{name}_target_xpos'], inputs[f'{name}_target_vel'], inputs[f'{name}_target_force'], position, force,
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, enabled=inputs[f'{name}_enabled'], **bounds)
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_task_force'], result.task_force)
    assert_array_equal(state[f'{name}_valid'], result.valid)
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    assert_array_equal(state[f'{name}_force'], result.qfrc_actuator)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.qfrc_actuator)
