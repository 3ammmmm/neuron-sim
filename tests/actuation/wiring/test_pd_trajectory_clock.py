import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import law, start


def test_pd_trajectory_clock_plays_keys_on_its_clock_in_step():
    name = 'pd_trajectory_clock'
    constants = dict(key_time=np.array([0, .5, 1], np.float32),
                     key_qpos=np.array([[0, 0], [.2, -.1], [.1, .3]], np.float32),
                     key_qvel=np.array([[0, 0], [.4, .2], [0, 0]], np.float32),
                     kp=np.array([30, 20], np.float32), kd=np.array([3, 2], np.float32),
                     slew=np.float32(50), force_min=np.float32(-5), force_max=np.float32(5))
    speed = np.array([1, 2, .5], np.float32)[:NENV]
    pause = np.array([False, False, True])[:NENV]
    inputs = {f'{name}_speed': speed[:, None], f'{name}_pause': pause[:, None]}
    before = start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    result = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], constants['key_time'], constants['key_qpos'],
        constants['key_qvel'], constants['kp'], constants['kd'], TIMESTEP, pause=pause, speed=speed,
        slew=constants['slew'], force_min=constants['force_min'], force_max=constants['force_max'],
        qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'])
    state = sim.solver('actuation').read()
    for field in ('time', 'target_time', 'rate', 'paused'):
        assert_array_equal(state[f'{name}_{field}'][:, 0], getattr(result.state, field))
    assert state[f'{name}_started'].all()
    assert_array_equal(state[f'{name}_target_qpos'], result.target_qpos)
    assert_array_equal(state[f'{name}_target_qvel'], result.target_qvel)
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + result.actuator_force)
