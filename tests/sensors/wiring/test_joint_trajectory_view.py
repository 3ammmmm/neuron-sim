"""joint_trajectory_view as a query: Hermite states between an earlier state and the state of a stepped batch."""

import numpy as np

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped


def test_joint_trajectory_view_query():
    sim = stepped()
    model = sim._model.cast(np.float64)
    start = sim.read('qpos', 'qvel', 'time')
    sim.step(2)
    end = sim.read('qpos', 'qvel', 'time')
    time = start['time'] + model.opt.timestep
    result = sim.query('joint_trajectory_view', qpos0=start['qpos'], qvel0=start['qvel'], t0=start['time'],
                       time=time)
    expected = ops.reference('joint_trajectory_view')(model, start['qpos'], start['qvel'], end['qpos'],
                                                      end['qvel'], start['time'], end['time'], time)
    matches(result, expected)
    assert not np.array_equal(result[0], start['qpos']) and not np.array_equal(result[0], end['qpos'])
