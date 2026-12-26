"""pose_measurement_update as a query: a pose estimate fused with a pose reading taken one step earlier."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_observation_stats import ATTITUDE, POSITION, TIMESTEP, frame, same, stepped


def test_pose_measurement_update_uses_the_simulation_time():
    sim = stepped()
    readings = frame(sim)
    meas_time = sim.read('time')['time'][:, None]
    meas_pos, meas_quat = readings[:, None, POSITION], readings[:, None, ATTITUDE]
    sim.step()
    nenv = len(readings)
    pos = np.zeros((nenv, 3), np.float32)
    quat = np.tile(np.array([1, 0, 0, 0], np.float32), (nenv, 1))
    covariance = np.tile(np.eye(6, dtype=np.float32) * 0.1, (nenv, 1, 1))
    noise = np.tile(np.eye(6, dtype=np.float32) * 0.01, (nenv, 1, 1))
    velocity = np.zeros((nenv, 1, 3), np.float32)
    arguments = dict(pos=pos, quat=quat, covariance=covariance, meas_pos=meas_pos, meas_quat=meas_quat,
                     linvel=velocity, angvel=velocity, meas_time=meas_time, noise=noise, max_age=4 * TIMESTEP)
    result = sim.query('pose_measurement_update', **arguments)
    same(result, ops.reference('pose_measurement_update')(time=sim.read('time')['time'], **arguments))
    assert result.used.all() and not result.failed.any()
