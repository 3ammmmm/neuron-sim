import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import law, start


def test_trajectory_implicit_pd_tracks_keys_at_simulation_time_in_step():
    name = 'trajectory_implicit_pd'
    constants = dict(key_time=np.array([0, .5, 1], np.float32),
                     key_qpos=np.array([[0, 0], [.2, -.1], [.1, .3]], np.float32),
                     key_qvel=np.array([[0, 0], [.4, .2], [0, 0]], np.float32),
                     kp=np.array([30, 20], np.float32), kd=np.array([3, 2], np.float32),
                     force_min=np.float32(-5), force_max=np.float32(5))
    time = np.array([.1, .6, 1.2], np.float32)[:NENV]
    before = start(time=time)
    sim = case(law(name, {}, **constants))
    sim.write(time=time)
    sim.step()
    target_qpos, target_qvel, target_qacc, _, force, _ = ops.reference(name)(
        before['M'], before['qpos'], before['qvel'], before['time'], constants['key_time'], constants['key_qpos'],
        constants['key_qvel'], constants['kp'], constants['kd'], TIMESTEP, force_min=constants['force_min'],
        force_max=constants['force_max'], qfrc_applied=before['qfrc_applied'] + before['qfrc_actuator'])
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_target_qpos'], target_qpos)
    assert_array_equal(state[f'{name}_target_qvel'], target_qvel)
    assert_array_equal(state[f'{name}_target_qacc'], target_qacc)
    assert_array_equal(state[f'{name}_force'], force)
    assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], before['qfrc_actuator'] + force)
